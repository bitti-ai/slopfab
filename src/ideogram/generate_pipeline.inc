#include "runtime.cuh"
#include "slopfab/generate.h"
#include "slopfab/snapback.h"
#include "slopfab/sampler/noise.h"
#include "slopfab/safetensors_write.h"
#include "slopfab/tensor_convert.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <stdexcept>

namespace slopfab::SLOPFAB_IDEOGRAM_NS {
namespace {
struct Cancelled {};

using Clock = std::chrono::steady_clock;

double elapsed(Clock::time_point start) {
  return std::chrono::duration<double>(Clock::now() - start).count();
}

void parent(const std::string& path) {
  const auto dir = std::filesystem::path(path).parent_path();
  if (!dir.empty())
    std::filesystem::create_directories(dir);
}

Tensor load_context(const std::string& path) {
  SafeTensors st;
  st.open(path);
  const auto& t = st.at("prompt_embedding");
  if (t.shape.size() != 2 || t.shape[0] < 1 || t.shape[0] > ideogram::max_text_tokens ||
      t.shape[1] != ideogram::text_width)
    throw std::invalid_argument(
        "Ideogram prompt_embedding requires [1..4096,53248], channel-major layer interleave");
  const auto data = to_f32(t);
  for (auto v : data)
    if (!std::isfinite(v))
      throw std::invalid_argument("Non-finite Ideogram prompt embedding");
  return from_host(data, int(t.shape[0]), ideogram::text_width);
}
}

RunResult run(const GenerateRequest& request, const GeneratePlan& plan, const RunOptions& options) {
  RunResult result;
  auto notify = [&](RunStage stage, int step = -1, int steps = 0) {
    if (options.on_progress && !options.on_progress(stage, step, steps, options.hook_userdata))
      throw Cancelled{};
  };
  try {
    validate_generation_options(request, plan, options);
    if (!options.on_samples && std::filesystem::path(request.out_path).extension() != ".ppm")
      throw std::invalid_argument(
          "Ideogram file output requires .ppm; the C API returns RGB pixels");
    notify(RunStage::kStarting);
    SafeTensors vae;
    vae.open(request.video_vae_path);
    ideogram::validate_vae(vae);
    if (options.prompt_embedding_path.empty()) {
      SafeTensors text;
      text.open(request.text_encoder_path);
      ideogram::text_prefix(text);
    }
#ifdef SLOPFAB_IMAGE_VULKAN
    Runtime scope(request.transformer_path);
#endif
    const int h = plan.canvas_height / 16, w = plan.canvas_width / 16, n = h * w;
    int output_w = plan.canvas_width, output_h = plan.canvas_height;
    std::vector<RGBImage> images;
    if (request.image_edit.image)
      images.push_back(*request.image_edit.image);
    else
      for (const auto& path : request.reference_image_paths)
        images.push_back(load_reference_image(path));
    if (!request.canvas_width && !images.empty()) {
      output_w = images.front().width;
      output_h = images.front().height;
    }
    const auto sizes = ideogram::reference_sizes(images);
    notify(RunStage::kConditioning);
    auto start = Clock::now();
    std::vector<ImageLatent> refs;
    for (size_t i = 0; i < images.size(); ++i) {
      notify(RunStage::kConditioning);
      auto image = resize_reference_lanczos(images[i], sizes[i].first, sizes[i].second);
      auto flux = SLOPFAB_MOSS_NS::encode_flux_image(request.video_vae_path, image.pixels,
                                                     image.height, image.width);
      auto latent = ideogram::convert_latents(flux, vae, false);
      refs.push_back({image.height / 32, image.width / 32,
                      ideogram::pack_reference(latent, image.height / 16, image.width / 16)});
    }
    std::vector<float> latent(size_t(n) * 128);
    sampler::fill_normal(request.seed, sampler::NoiseStream::kVideoLatents, latent.data(),
                         latent.size());
    if (request.image_edit.image && request.image_edit.strength < 1) {
      const auto image = pad_edit_image(request.image_edit, plan.canvas_width, plan.canvas_height);
      auto original = ideogram::convert_latents(
          SLOPFAB_MOSS_NS::encode_flux_image(request.video_vae_path, image.pixels, image.height,
                                             image.width),
          vae, false);
      const float sigma = plan.video_sigmas.front();
      for (size_t i = 0; i < latent.size(); ++i)
        latent[i] = sigma * latent[i] + (1 - sigma) * original[i];
    }
    {
      auto context =
          options.prompt_embedding_path.empty()
              ? encode_prompt(request.text_encoder_path, request.tokenizer_path, request.prompt,
                              !refs.empty(),
                              [&] {
                                notify(RunStage::kConditioning);
                              })
              : load_context(options.prompt_embedding_path);
      result.conditioner_executed = options.prompt_embedding_path.empty();
      result.seconds_conditioning = elapsed(start);
      notify(RunStage::kTransformerLoad);
      start = Clock::now();
#ifdef SLOPFAB_IMAGE_VULKAN
      const bool streaming = true;
#else
      size_t free = 0, total = 0;
      SLOPFAB_CUDA_CHECK(cudaMemGetInfo(&free, &total));
      size_t tokens = size_t(n) + context.rows;
      for (const auto& ref : refs)
        tokens += size_t(ref.height) * ref.width;
      // Conservative live/pool allowance for QKV, attention and chunked FFN,
      // plus small tensors, cuBLAS workspace and allocator/driver headroom.
      // A fixed 6 GiB reserve needlessly streamed small canvases on 24 GiB
      // devices and underestimated large canvases with multiple references.
      const size_t activation_budget = tokens * 4608 * sizeof(uint16_t) * 12 + (size_t(2) << 30);
      const bool streaming =
          free < std::filesystem::file_size(request.transformer_path) + activation_budget;
      // All transformer operations use this thread's default CUDA stream.
      // Recycle dead activations instead of synchronizing on every cudaFree.
      // The scope ends before VAE decoding so its retained buffers are released.
      SLOPFAB_MOSS_NS::TemporaryBufferScope buffers;
#endif
      Runtime transformer(request.transformer_path);
      ideogram::validate_transformer(transformer.checkpoint);
#ifndef SLOPFAB_IMAGE_VULKAN
      if (!streaming)
        transformer.prefetch_layers("layers.", 34, "Ideogram");
#endif
      const auto conditioning = prepare_conditioning(transformer, context, h, w, refs);
      context = Tensor();
      const int steps = plan.num_inference_steps;
      notify(RunStage::kDenoising, -1, steps);
      for (int step = 0; step < steps; ++step) {
        auto prediction = to_host(predict(transformer, from_host(latent, n, 128), conditioning,
                                          plan.video_timesteps[step], streaming, [&] {
                                            notify(RunStage::kDenoising, step - 1, steps);
                                          }));
        // Upstream predicts image-minus-noise: integrate increasing model time.
        const float dt = plan.video_sigmas[step] - plan.video_sigmas[step + 1];
        for (size_t i = 0; i < latent.size(); ++i) {
          latent[i] += dt * prediction[i];
          if (!std::isfinite(latent[i]))
            throw std::runtime_error("Non-finite Ideogram latent");
        }
        ++result.steps_computed;
        notify(RunStage::kDenoising, step, steps);
      }
      result.seconds_denoise = elapsed(start);
    }
    if (!options.dump_latents_path.empty()) {
      parent(options.dump_latents_path);
      write_safetensors(options.dump_latents_path, {{"image_latents", {h, w, 128}, latent}});
    }
    notify(RunStage::kVideoDecode);
    start = Clock::now();
    auto decoded = SLOPFAB_MOSS_NS::decode_image(
        request.video_vae_path, ideogram::convert_latents(latent, vae, true), h, w);
    PixelBuffer pixels(decoded.begin(), decoded.end());
    int width = plan.canvas_width, height = plan.canvas_height;
    if (!request.image_edit.image && (output_w != width || output_h != height)) {
      PixelBuffer cropped(size_t(output_w) * output_h * 3);
      for (int c = 0; c < 3; ++c)
        for (int y = 0; y < output_h; ++y)
          std::copy_n(pixels.begin() + (size_t(c) * height + y) * width, output_w,
                      cropped.begin() + (size_t(c) * output_h + y) * output_w);
      pixels = std::move(cropped);
      width = output_w;
      height = output_h;
    }
    finish_image_edit(request, pixels, width, height, true, images.empty() ? nullptr : &images.front());
    result.seconds_video_decode = elapsed(start);
    notify(RunStage::kDelivering);
    start = Clock::now();
    RunSamples samples;
    samples.frames = 1;
    samples.height = height;
    samples.width = width;
    samples.video = &pixels;
    bool taken = options.on_samples && options.on_samples(samples, options.hook_userdata);
    if (!taken) {
      if (std::filesystem::path(request.out_path).extension() != ".ppm")
        throw std::invalid_argument("Ideogram file output requires .ppm");
      parent(request.out_path);
      std::ofstream file(request.out_path, std::ios::binary);
      file << "P6\n" << width << ' ' << height << "\n255\n";
      size_t plane = size_t(width) * height;
      std::vector<uint8_t> bytes(plane * 3);
      for (size_t i = 0; i < plane; ++i)
        for (int c = 0; c < 3; ++c)
          bytes[i * 3 + c] = uint8_t(std::lround(pixels[c * plane + i] * 255));
      file.write(reinterpret_cast<const char*>(bytes.data()), std::streamsize(bytes.size()));
      file.close();
      if (!file)
        throw std::runtime_error("cannot write Ideogram image");
      result.outputs.push_back(request.out_path);
    }
    result.seconds_output = elapsed(start);
    notify(RunStage::kFinished);
    result.ok = true;
  } catch (const Cancelled&) {
    result.cancelled = true;
    result.message = "Ideogram generation cancelled";
  } catch (const std::exception& e) {
    result.message = e.what();
  }
  return result;
}
}
