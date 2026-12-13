#include "../src/ideogram/runtime.cuh"
#include "slopfab/safetensors_write.h"
#include "slopfab/tensor_convert.h"
#include "slopfab/snapback.h"
#include "slopfab/text/tokenizer.h"
#include "slopfab/sampler/noise.h"
#include <cmath>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <chrono>
#include <cstdlib>
#ifndef SLOPFAB_IMAGE_VULKAN
#include "slopfab/cuda/profile.h"
#include "slopfab/cuda/gemm.cuh"
#endif

int main(int argc, char** argv) {
  const auto process_started = std::chrono::steady_clock::now();
  try {
    if (argc != 5 && !(argc == 6 && std::string(argv[1]) == "project"))
      throw std::invalid_argument("ideogramprobe text|text-edit|text-trace|text-block|transformer|sample|noise|vae-encode|vae-decode|snapback|project MODEL_OR_REFERENCE [PROJECTION] INPUT OUTPUT");
    using namespace slopfab;
    using namespace SLOPFAB_IDEOGRAM_NS;
    const std::string mode = argv[1];
    if (mode == "noise") {
      SafeTensors input;
      input.open(argv[3]);
      const auto& latent = input.at("latent");
      std::vector<float> values(latent.numel());
      sampler::fill_normal(std::stoull(argv[2]), sampler::NoiseStream::kVideoLatents,
                           values.data(), values.size());
      write_safetensors(argv[4], {{"latent", latent.shape, values}});
      return 0;
    }
    if (mode == "snapback") {
      const auto reference = load_reference_image(argv[2]);
      auto output = load_reference_image(argv[3]);
      const size_t plane = size_t(output.width) * output.height;
      PixelBuffer pixels(plane * 3);
      for (size_t i = 0; i < plane; ++i)
        for (int c = 0; c < 3; ++c)
          pixels[c * plane + i] = output.pixels[3 * i + c] / 255.f;
      snapback_image(pixels, output.width, output.height, reference);
      for (size_t i = 0; i < plane; ++i)
        for (int c = 0; c < 3; ++c)
          output.pixels[3 * i + c] = uint8_t(std::lround(pixels[c * plane + i] * 255.f));
      std::ofstream file(argv[4], std::ios::binary);
      file << "P6\n" << output.width << ' ' << output.height << "\n255\n";
      file.write(reinterpret_cast<const char*>(output.pixels.data()), std::streamsize(output.pixels.size()));
      file.close();
      if (!file)
        throw std::runtime_error("cannot write snapback output");
      return 0;
    }
#ifdef SLOPFAB_IMAGE_VULKAN
    Runtime scope(argv[2]);
#endif
    if (mode == "project") {
      if (argc != 6)
        throw std::invalid_argument("ideogramprobe project MODEL PROJECTION INPUT OUTPUT");
      Runtime rt(argv[2]);
      configure_precision(rt);
      SafeTensors input;
      input.open(argv[4]);
      const auto& x = input.at("input");
      if (x.shape.size() != 2)
        throw std::invalid_argument("projection input must be a matrix");
      auto y = rt.project(from_host(to_f32(x), int(x.shape[0]), int(x.shape[1])), argv[3]);
      write_safetensors(argv[5], {{"output", {y.rows, y.cols}, to_host(y)}});
      return 0;
    }
    if (mode == "vae-encode" || mode == "vae-decode") {
      SafeTensors vae;
      vae.open(argv[2]);
      ideogram::validate_vae(vae);
      if (mode == "vae-encode") {
        const auto image = load_reference_image(argv[3]);
        auto values = ideogram::convert_latents(
            SLOPFAB_MOSS_NS::encode_flux_image(argv[2], image.pixels, image.height, image.width),
            vae, false);
        write_safetensors(argv[4], {{"latent", {image.height / 16, image.width / 16, 128}, values}});
      } else {
        SafeTensors input;
        input.open(argv[3]);
        const auto& latent = input.at("latent");
        if (latent.shape.size() != 3 || latent.shape[2] != 128)
          throw std::invalid_argument("VAE probe requires [height,width,128] latent");
        const int h = int(latent.shape[0]), w = int(latent.shape[1]);
        auto values = SLOPFAB_MOSS_NS::decode_image(
            argv[2], ideogram::convert_latents(to_f32(latent), vae, true), h, w);
        write_safetensors(argv[4], {{"pixels", {3, h * 16, w * 16}, values}});
      }
      return 0;
    }
    Tensor out;
    std::vector<TensorWrite> captures;
    const TextTrace trace = [&](int layer, const std::string& stage, const Tensor& value) {
      if (mode == "text-block" || layer == 0 || (layer >= 3 && layer <= 6) || layer == 35)
        captures.push_back({"layer_" + std::to_string(layer) + "." + stage,
                            {value.rows, value.cols}, to_host(value)});
    };
    if (mode == "text-block") {
      Runtime rt(argv[2]);
      configure_precision(rt);
      SafeTensors input;
      input.open(argv[3]);
      const auto& hidden = input.at("hidden");
      const int layer = int(to_f32(input.at("layer")).at(0));
      if (hidden.shape.size() != 2 || hidden.shape[1] != 4096 || layer < 0 || layer >= 36)
        throw std::invalid_argument("text-block needs hidden[tokens,4096] and layer in [0,35]");
      auto x = from_host(to_f32(hidden), int(hidden.shape[0]), 4096);
      auto rope = text_rotary(x.rows);
      out = text_block(rt, std::move(x), rope, ideogram::text_prefix(rt.checkpoint), layer, trace);
      write_safetensors(argv[4], captures);
      return 0;
    }
    if (mode == "text" || mode == "text-edit" || mode == "text-trace") {
      std::ifstream input(argv[3], std::ios::binary);
      if (!input)
        throw std::invalid_argument("cannot open prompt");
      std::string prompt((std::istreambuf_iterator<char>(input)), {});
      const bool edit = mode != "text";
      out = encode_prompt(argv[2], "", prompt, edit, [] {}, mode == "text-trace" ? trace : TextTrace{});
      text::Tokenizer tokenizer;
      tokenizer.load_embedded();
      const auto ids = tokenizer.encode(ideogram::format_prompt(prompt, edit));
      std::vector<float> tokens;
      for (auto id : ids)
        tokens.push_back(float(id));
      captures.push_back({"prompt_embedding", {out.rows, out.cols}, to_host(out)});
      captures.push_back({"token_ids", {int64_t(tokens.size())}, tokens});
      write_safetensors(argv[4], captures);
      return 0;
    } else if (mode == "transformer" || mode == "sample") {
      Runtime rt(argv[2]);
      ideogram::validate_transformer(rt.checkpoint);
      SafeTensors input;
      input.open(argv[3]);
      const auto& latent = input.at("latent");
      const auto& context = input.at("prompt_embedding");
      if (latent.shape.size() != 3 || context.shape.size() != 2)
        throw std::invalid_argument("probe fixture dimensions");
      const int h = int(latent.shape[0]), w = int(latent.shape[1]);
      std::vector<ImageLatent> refs;
      for (const char* key : {"reference", "reference_2"}) {
        const auto* ref = input.find(key);
        if (!ref)
          continue;
        if (ref->shape.size() != 3 || ref->shape[2] != 512)
          throw std::invalid_argument("probe reference dimensions");
        refs.push_back({int(ref->shape[0]), int(ref->shape[1]), to_f32(*ref)});
      }
      auto conditioning = prepare_conditioning(
          rt, from_host(to_f32(context), int(context.shape[0]), int(context.shape[1])), h, w, refs);
      if (mode == "sample") {
        const auto times = to_f32(input.at("times"));
        auto values = to_f32(latent);
        if (times.size() < 2)
          throw std::invalid_argument("sample requires at least two model times");
        std::vector<TensorWrite> trajectory;
#ifndef SLOPFAB_IMAGE_VULKAN
        SLOPFAB_MOSS_NS::TemporaryBufferScope buffers;
        auto& profiler = cuda::StepProfiler::instance();
        const char* reduced = std::getenv("SLOPFAB_PROFILE_BF16_REDUCTIONS");
        if (profiler.enabled() && reduced && std::string(reduced) == "1") {
          SLOPFAB_CUBLAS_CHECK(cuda::cublas_set_math_mode(rt.blas, CUBLAS_DEFAULT_MATH));
          std::cout << "diagnostic override: BF16 partial reductions allowed" << std::endl;
        }
        if (profiler.enabled()) {
          SLOPFAB_CUDA_CHECK(cudaDeviceSynchronize());
          std::cout << "setup seconds " << std::chrono::duration<double>(
              std::chrono::steady_clock::now() - process_started).count() << std::endl;
        }
#endif
        for (size_t step = 0; step + 1 < times.size(); ++step) {
          const auto step_started = std::chrono::steady_clock::now();
#ifndef SLOPFAB_IMAGE_VULKAN
          // Exclude the first, lazily weight-loading step from steady-state totals.
          if (step) profiler.begin_step(nullptr);
#endif
          auto device_prediction = predict(rt, from_host(values, h * w, 128), conditioning,
              times[step], false, [] {});
          const auto issued = std::chrono::steady_clock::now();
          const auto prediction = to_host(device_prediction);
          const auto completed = std::chrono::steady_clock::now();
#ifndef SLOPFAB_IMAGE_VULKAN
          if (profiler.enabled()) {
            std::cout << "step " << step + 1 << " prediction seconds "
                      << std::chrono::duration<double>(completed - step_started).count() << std::endl;
            if (step) {
              profiler.end_step();
              profiler.add_step_wall(std::chrono::duration<double, std::milli>(completed-step_started).count(),
                  std::chrono::duration<double, std::milli>(issued-step_started).count(),
                  std::chrono::duration<double, std::milli>(completed-issued).count());
            }
          }
#endif
          for (size_t i = 0; i < values.size(); ++i)
            values[i] += (times[step + 1] - times[step]) * prediction[i];
          trajectory.push_back({"step_" + std::to_string(step), {h, w, 128}, values});
          std::cout << "sample step " << step + 1 << '/' << times.size() - 1 << std::endl;
        }
        trajectory.push_back({"latent", {h, w, 128}, values});
        write_safetensors(argv[4], trajectory);
#ifndef SLOPFAB_IMAGE_VULKAN
        profiler.report(stdout);
#endif
        return 0;
      }
      const float time = to_f32(input.at("time")).at(0);
      out = predict(rt, from_host(to_f32(latent), h * w, 128), conditioning, time, true, [] {
      });
    } else
      throw std::invalid_argument("unknown probe mode");
    write_safetensors(
        argv[4],
        {{mode != "transformer" ? "prompt_embedding" : "output", {out.rows, out.cols}, to_host(out)}});
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
