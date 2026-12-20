#include "generation/audio_only.h"
#include "slopfab/text/prompt_embedding.h"
#include "slopfab/generate.h"
#include "imagesr/model.h"
#include "slopfab/remake.h"
#include "slopfab/h3_image.h"
#include "generation/preview.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <vector>

#include "slopfab/audio/wav.h"
#include "slopfab/image.h"
#if SLOPFAB_WITH_CUDA
#include "slopfab/cuda/profile.h"
#include "generation/h3_weights.h"
#endif
#if SLOPFAB_WITH_CUDA
#include "slopfab/cuda/deterministic_attention.cuh"
#endif
#include "slopfab/dit/denoise.h"
#include "slopfab/dit/checkpoint.h"
#include "slopfab/dit/pi_h3.h"
#include "slopfab/dit/packing.h"
#include "slopfab/dit/ref2va.h"
#include "slopfab/dit/transformer.h"
#include "slopfab/text/encoder.h"
#include "slopfab/text/tokenizer.h"
#include "slopfab/sampler/scheduler.h"
#include "slopfab/safetensors.h"
#include "slopfab/safetensors_write.h"
#include "slopfab/sampler/noise.h"
#include "slopfab/tensor_convert.h"
#include "slopfab/vae/audio_decoder.h"
#include "slopfab/vae/vit_decoder.h"
#include "slopfab/vae/keyframe_encoder.h"
#include "slopfab/vae/audio_encoder.h"
#include "slopfab/reference_conditioning.h"
#include "slopfab/video/mux.h"
#include "slopfab/video/y4m.h"
#if SLOPFAB_WITH_VULKAN
#include "slopfab/vulkan/audio_decoder.h"
#include "slopfab/vulkan/dit_denoise.h"
#include "core/memory_budget.h"
#include "vulkan/dit_bf16.h"
#include "slopfab/vulkan/keyframe_encoder.h"
#include "slopfab/vulkan/reference_encoder.h"
#include "slopfab/vulkan/text_encoder.h"
#include "slopfab/vulkan/vae_decoder.h"
#endif

#include "generation/session_state.h"
#include "generation/helpers.h"
#include "generation/prefetch.h"
#include "generation/decode.h"
#include "generation/prompt.h"

namespace slopfab {
namespace music {
RunResult run_ace(const GenerateRequest&, const GeneratePlan&, const RunOptions&);
RunResult run_yue(const GenerateRequest&, const GeneratePlan&, const RunOptions&);
RunResult run_minimax(const GenerateRequest&, const GeneratePlan&, const RunOptions&);
}
namespace music_vulkan {
RunResult run_ace(const GenerateRequest&, const GeneratePlan&, const RunOptions&);
RunResult run_yue(const GenerateRequest&, const GeneratePlan&, const RunOptions&);
RunResult run_minimax(const GenerateRequest&, const GeneratePlan&, const RunOptions&);
}
namespace krea_vulkan {
RunResult run(const GenerateRequest&, const GeneratePlan&, const RunOptions&);
}
namespace krea {
RunResult run(const GenerateRequest&, const GeneratePlan&, const RunOptions&);
}
namespace ideogram_cuda {
RunResult run(const GenerateRequest&, const GeneratePlan&, const RunOptions&);
}
namespace ideogram_vulkan {
RunResult run(const GenerateRequest&, const GeneratePlan&, const RunOptions&);
}
namespace fibo {
RunResult run(const GenerateRequest&, const GeneratePlan&, const RunOptions&);
}
namespace moss {
RunResult run(const GenerateRequest&, const GeneratePlan&, const RunOptions&);
}
namespace moss_vulkan {
RunResult run(const GenerateRequest&, const GeneratePlan&, const RunOptions&);
}
namespace fibo_vulkan {
RunResult run(const GenerateRequest&, const GeneratePlan&, const RunOptions&);
}
using namespace generation;

// Downsample in latent space, before 2x2 patch packing. Each channel and
// frame is a separate plane, so temporal positions and stereo timing survive.
static std::vector<float> audio_video_context(const std::vector<float>& rows,
                                              dit::SequenceLayout& live, int factor) {
  const int h = live.latent_height, w = live.latent_width;
  if (rows.size() != size_t(live.num_video_rows) * 96)
    throw std::logic_error("unexpected H3 video context size");
  std::vector<float> volume(rows.size());
  dit::unpatchify_video(rows.data(), live, volume.data());
  live.latent_height /= factor;
  live.latent_width /= factor;
  live.num_video_rows = live.num_latent_frames * live.rows_per_frame();
  std::vector<float> pooled(size_t(live.num_video_rows) * 96);
  size_t dst = 0;
  for (size_t plane = 0; plane < volume.size(); plane += size_t(h) * w) {
    for (int y = 0; y < h; y += factor) {
      for (int x = 0; x < w; x += factor) {
        float sum = 0;
        for (int dy = 0; dy < factor; ++dy)
          for (int dx = 0; dx < factor; ++dx)
            sum += volume[plane + size_t(y + dy) * w + x + dx];
        pooled[dst++] = sum / (factor * factor);
      }
    }
  }
  std::vector<float> context(pooled.size());
  dit::patchify_video(pooled.data(), live, context.data());
  return context;
}

RunResult generation::run_generate_impl(const GenerateRequest& request, const GeneratePlan& plan,
                                        const RunOptions& options, ReusedGenerationModels& reuse) {
  if (is_music_family(plan.model.family)) {
    reuse.clear();
#if SLOPFAB_WITH_CUDA
    if (options.inference_backend == DeviceBackend::kCuda) {
      if (plan.model.family == "ace_music_v1_flash")
        return music::run_ace(request, plan, options);
      return plan.model.family == "yue2" ? music::run_yue(request, plan, options)
                                         : music::run_minimax(request, plan, options);
    }
#endif
#if SLOPFAB_WITH_VULKAN
    if (options.inference_backend == DeviceBackend::kVulkan) {
      if (plan.model.family == "ace_music_v1_flash")
        return music_vulkan::run_ace(request, plan, options);
      return plan.model.family == "yue2" ? music_vulkan::run_yue(request, plan, options)
                                         : music_vulkan::run_minimax(request, plan, options);
    }
#endif
    RunResult unsupported;
    unsupported.message = "The selected music backend is not enabled in this build";
    return unsupported;
  }
  if (plan.model.family == "ideogram4.6") {
    reuse.clear();
#if SLOPFAB_WITH_VULKAN
    if (options.inference_backend == DeviceBackend::kVulkan)
      return ideogram_vulkan::run(request, plan, options);
#endif
#if SLOPFAB_WITH_CUDA
    if (options.inference_backend == DeviceBackend::kCuda)
      return ideogram_cuda::run(request, plan, options);
#endif
    RunResult unsupported;
    unsupported.message = "The selected Ideogram backend is not enabled in this build";
    return unsupported;
  }
  if (plan.model.family == "krea2") {
    reuse.clear();
#if SLOPFAB_WITH_VULKAN
    if (options.inference_backend == DeviceBackend::kVulkan)
      return krea_vulkan::run(request, plan, options);
#endif
#if SLOPFAB_WITH_CUDA
    if (options.inference_backend == DeviceBackend::kCuda)
      return krea::run(request, plan, options);
#endif
    RunResult unsupported;
    unsupported.message = "The selected Krea 2 backend is not enabled in this build";
    return unsupported;
  }
  if (plan.model.family == "moss" || plan.model.family == "fibo2") {
    reuse.clear();
#if SLOPFAB_WITH_VULKAN
    if (options.inference_backend == DeviceBackend::kVulkan)
      return plan.model.family == "fibo2" ? fibo_vulkan::run(request, plan, options) : moss_vulkan::run(request, plan, options);
#endif
#if SLOPFAB_WITH_CUDA
    if (options.inference_backend == DeviceBackend::kCuda)
      return plan.model.family == "fibo2" ? fibo::run(request, plan, options) : moss::run(request, plan, options);
#endif
    RunResult unsupported;
    unsupported.message = "The selected image backend is not enabled in this build";
    return unsupported;
  }
  struct ReuseReleaseGuard {
    ReusedGenerationModels& reuse;
    bool release = false;

    ~ReuseReleaseGuard() {
      if (release)
        reuse.clear();
    }
  } release_guard{reuse, options.release_reused_models};

  RunResult result;
  SamplingEffect sampling_effect = options.sampling_effect;
  try {
    validate_generation_options(request, plan, options);
    if (!request.audio_refine_transformer_path.empty() &&
        !std::filesystem::is_regular_file(std::filesystem::u8path(request.audio_refine_transformer_path)))
      throw std::invalid_argument("missing audio refinement transformer: " +
                                  request.audio_refine_transformer_path);
    if (options.lcs_data && options.lcs.active()) {
      if (options.lcs_data->vae_sha256 != lcs_vae_fingerprint(request.video_vae_path))
        throw std::invalid_argument("LCS calibration belongs to a different VAE checkpoint");
      auto native = make_lcs_effect(options.lcs_data, lcs_sampling_settings(options.lcs), options.lcs_mask);
      if (native)
        sampling_effect = [native = std::move(native),
                           host = options.sampling_effect](const SamplingStep& step) {
          return native(step) && (!host || host(step));
        };
    }
    if (plan.split_evaluation) {
      SafeTensors checkpoint;
      checkpoint.open(request.split.upscaler_path);
      validate_latent_upscale_checkpoint(checkpoint);
    }
    if (!options.latent_upscale_model_path.empty()) {
      SafeTensors checkpoint;
      checkpoint.open(options.latent_upscale_model_path);
      validate_latent_upscale_checkpoint(checkpoint);
    }
    if (!options.upscale_model_path.empty()) {
      SafeTensors upscale_checkpoint;
      upscale_checkpoint.open(options.upscale_model_path);
      validate_upscale_checkpoint(upscale_checkpoint, options.upscale_method);
      if (options.upscale_method == UpscaleMethod::kImageSr) {
        SafeTensors vae;
        vae.open(upscale_vae_path(options.upscale_method, options.upscale));
        imagesr::validate_vae(vae);
      }
      if (options.upscale_method == UpscaleMethod::kSeedVr2) {
        SafeTensors vae;
        vae.open(upscale_vae_path(options.upscale_method, options.upscale));
        if (vae.at("encoder.conv_in.weight").shape != std::vector<int64_t>{128,3,3,3,3})
          throw std::invalid_argument("SeedVR2: incompatible VAE checkpoint");
      }
    }
  } catch (const std::exception& e) {
    result.message = e.what();
    return result;
  }
  dit::SequenceLayout layout = plan.layout;
  LoraAdapters loras;
  validate_refmods(request.refmods);
#if !SLOPFAB_WITH_VULKAN
  if (options.inference_backend == DeviceBackend::kVulkan) {
    result.message = "Vulkan inference requested, but this build disabled Vulkan";
    return result;
  }
#endif
#if SLOPFAB_WITH_CUDA
  // Validate the explicitly selected exact CUDA artifact before touching any
  // prompt/checkpoint. Synthetic-latent runs never execute a transformer and
  // therefore do not require this tuple.
  if (options.inference_backend == DeviceBackend::kCuda &&
      options.source == LatentSource::kDenoise && options.attention_mode == AttentionMode::kExact &&
      !cuda::deterministic_h3_attention_available()) {
    result.message = "exact attention is unavailable on this CUDA device/runtime tuple";
    return result;
  }
#else
  if (options.inference_backend == DeviceBackend::kCuda) {
    result.message = "CUDA inference requested, but this build disabled CUDA";
    return result;
  }
#endif

  // Host hooks (generate.h). `notify` is the run's only cancellation point:
  // it says where the run is and returns false when the host wants it
  // stopped, and every call site below turns that into an early return with
  // `cancelled` set. With no hooks installed this is one never-taken branch
  // per stage, and the run is the run it was.
  auto notify = [&options](RunStage stage, int step, int steps) {
    if (options.on_progress == nullptr)
      return true;
    return options.on_progress(stage, step, steps, options.hook_userdata);
  };
  auto stop = [&result](const char* where) {
    result.ok = false;
    result.cancelled = true;
    result.message = std::string("cancelled during ") + where;
    return result;
  };
  if (!notify(RunStage::kStarting, -1, 0))
    return stop("startup");

  if (!request.loras.empty()) {
    if (options.source != LatentSource::kDenoise) {
      result.message = "LoRAs require denoising";
      return result;
    }
    try {
      SafeTensors base;
      base.open(request.transformer_path);
      loras.load(request.loras, base);
    } catch (const std::exception& e) {
      result.message = e.what();
      return result;
    }
  }

  const auto& split = request.split;
  const auto& draft_path = split.transformer_path.empty() ? request.transformer_path
                                                          : split.transformer_path;
  const auto& draft_specs = split.transformer_path.empty() && split.loras.empty()
                                ? request.loras : split.loras;
#if SLOPFAB_WITH_CUDA
  auto cached = std::move(reuse.transformer);
  int cuda_device = 0;
  std::string draft_key, final_key;
  const bool cacheable = options.inference_backend == DeviceBackend::kCuda &&
                         options.source == LatentSource::kDenoise && !h3_capture_enabled();
  if (options.inference_backend == DeviceBackend::kCuda && options.source == LatentSource::kDenoise)
    SLOPFAB_CUDA_CHECK(cudaGetDevice(&cuda_device));
  if (cacheable && (plan.split_evaluation || options.reuse_models)) {
    final_key = h3_weight_key(request.transformer_path, request.loras, plan, options, cuda_device);
    if (plan.split_evaluation)
      draft_key = h3_weight_key(draft_path, draft_specs, plan, options, cuda_device);
  }
  if (cached && (!options.reuse_models || !cacheable ||
                 cached->key != (plan.split_evaluation ? draft_key : final_key)))
    cached.reset();
  if (cached)
    cached->model->make_room(size_t(3) << 30); // Conditioning and reference encoders.
#endif

  // Declared out here, not inside the denoise block, because it is started
  // under the loop and joined at the VAE load that follows the block. Its
  // destructor joins, so every exit path from this function — the early
  // `return result` cases below, and any exception out of the loop — leaves no
  // running thread behind.
  CheckpointPrefetch vae_prefetch;
  PiH3DecodeInput pi_pixels;
  pi_pixels.adapter = loras.pi_h3();
  const bool audio_only = h3_audio_only(request);
  const std::string video_prefetch_path = plan.pi_h3_steps || audio_only ? "" : request.video_decode_path();

  text::Tokenizer owned_conditioning_tokenizer;
  text::Tokenizer* conditioning_tokenizer_instance = nullptr;
  auto conditioning_tokenizer = [&]() -> text::Tokenizer& {
    if (conditioning_tokenizer_instance)
      return *conditioning_tokenizer_instance;
    if (!options.reuse_models) {
      if (request.tokenizer_path.empty())
        owned_conditioning_tokenizer.load_embedded();
      else
        owned_conditioning_tokenizer.load(request.tokenizer_path);
      owned_conditioning_tokenizer.enable_h3_special_tokens();
      conditioning_tokenizer_instance = &owned_conditioning_tokenizer;
      return *conditioning_tokenizer_instance;
    }
    const std::string key = tokenizer_cache_key(request);
    if (!reuse.tokenizer_valid || reuse.tokenizer_key != key) {
      reuse.tokenizer_valid = false;
      reuse.tokenizer_key.clear();
      reuse.tokenizer = text::Tokenizer();
      if (request.tokenizer_path.empty())
        reuse.tokenizer.load_embedded();
      else
        reuse.tokenizer.load(request.tokenizer_path);
      reuse.tokenizer.enable_h3_special_tokens();
      reuse.tokenizer_key = key;
      reuse.tokenizer_valid = true;
    } else if (options.verbose) {
      std::printf("tokenizer   reused (%zu tokens in vocabulary)\n", reuse.tokenizer.vocab_size());
    }
    conditioning_tokenizer_instance = &reuse.tokenizer;
    return *conditioning_tokenizer_instance;
  };

  text::PromptEmbedding fixed_prompt;
  if (options.source == LatentSource::kDenoise && !options.prompt_embedding_path.empty())
    fixed_prompt =
        text::read_prompt_embedding(options.prompt_embedding_path,
                                     request.has_native_references() || request.has_frame_anchors());

  if (plan.conditioning.fixed_prompt_tokens > 0 &&
      fixed_prompt.num_tokens != plan.conditioning.fixed_prompt_tokens)
    throw std::runtime_error(
        "fixed prompt embedding token count does not match conditioning settings");

  // Decode all references before opening a multi-gigabyte checkpoint. Besides
  // giving file errors promptly, this validates the Ref2VA aspect contract at
  // the dimensions actually presented by the decoder.
  //
  // `resolve_reference_image_size` targets a 2048-pixel short edge, so this
  // Lanczos resize runs on up to 8192x2048x3 in double precision on one
  // thread. Every generation of a counted run fed it byte-identical input, so
  // it is cached under the reference key and the storage below is either the
  // cache's or this call's, never a copy of one into the other.
  //
  // The reference hashes are taken once and shared by both keys, and only when
  // reuse is on at all: a cold `--count 1` run consults neither key, and would
  // otherwise pay to hash every reference twice for nothing.
  const std::string arithmetic_key = options.inference_backend == DeviceBackend::kVulkan
      ? (options.vulkan_portable_arithmetic ? ":vulkan-portable" : ":vulkan-qualified-exact")
      : ":cuda";
  const bool masked_image_edit = plan.model.family == "h3_image" && request.image_edit.image &&
                                  !request.image_edit.invert_mask;
  // H3 image edits prepend an in-memory source to the ordinary file references.
  // Keep its geometry and do not mistake the next file image for a frame anchor.
  const size_t image_reference_count = request.reference_image_paths.size() + size_t(masked_image_edit);
  // In-memory edit sources are not represented in the file-reference cache key.
  // Timeline images have separate canvas fitting and are encoded with their
  // ordinary references in the same encoder session.
  const bool cache_references = options.reuse_models && !masked_image_edit && request.remake_pins.empty();
  const auto image_paths = request.conditioning_image_paths();
  const std::vector<std::string> reference_identities =
      options.reuse_models ? reference_image_identities(request) : std::vector<std::string>();
  const std::string reference_key =
      options.reuse_models ? reference_cache_key(request, reference_identities) + arithmetic_key : std::string();
  std::vector<RGBImage> owned_reference_images;
  std::vector<RGBImage> remake_keyframes;
  std::vector<RGBImage>& reference_images =
      cache_references ? reuse.reference_images : owned_reference_images;
  const bool reference_cache_hit =
      cache_references && reuse.reference_valid && reuse.reference_key == reference_key &&
      reuse.reference_images.size() == image_paths.size();
  if (!reference_cache_hit) {
    if (!image_paths.empty() && !notify(RunStage::kReferences, -1, 0)) {
      return stop("reference decode");
    }
    if (cache_references) {
      reuse.reference_valid = false;
      reuse.reference_key.clear();
      reuse.clean_reference_rows.clear();
      reuse.reference_geometry.clear();
    }
    reference_images.clear();
    reference_images.reserve(image_paths.size());
    try {
      if (masked_image_edit) {
        const auto& source = *request.image_edit.image;
        int h = 0, w = 0;
        h3_image_reference_size(source.width, source.height, &h, &w);
        reference_images.push_back(resize_reference_lanczos(source, w, h));
      }
      for (const std::string& path : image_paths) {
        RGBImage image = load_reference_image(path);
        if (static_cast<int64_t>(image.width) > 4LL * image.height ||
            static_cast<int64_t>(image.height) > 4LL * image.width) {
          result.message = "reference image '" + path + "' must be within 1:4 and 4:1, got " +
                           std::to_string(image.width) + "x" + std::to_string(image.height);
          return result;
        }
        if (options.verbose) {
          std::printf("reference   %s (%dx%d)\n", path.c_str(), image.width, image.height);
        }
        int resized_h = 0, resized_w = 0;
        if (!request.remake_pins.empty())
          remake_keyframes.push_back(prepare_remake_keyframe(image, plan.canvas_width,
              plan.canvas_height, remake_keyframes.empty()));
        const bool frame_anchor = reference_images.size() >= image_reference_count;
        if (frame_anchor) {
          resized_w = plan.canvas_width;
          resized_h = plan.canvas_height;
        } else if (plan.model.family == "h3_image") {
          h3_image_reference_size(image.width, image.height, &resized_h, &resized_w);
        } else {
          dit::resolve_reference_image_size(image.width, image.height, &resized_h, &resized_w,
                                          plan.conditioning.references_at_target_canvas
                                              ? std::min(plan.canvas_width, plan.canvas_height)
                                              : plan.conditioning.image_short_edge);
        }
        image = resize_reference_lanczos(image, resized_w, resized_h);
        reference_images.push_back(std::move(image));
      }
    } catch (const std::exception& e) {
      result.message = e.what();
      return result;
    }
  } else if (options.verbose && !reference_images.empty()) {
    std::printf("references  reusing %zu decoded images\n", reference_images.size());
  }

  // The keyframe VAE intentionally keeps the 2048-short-edge geometry. Qwen
  // has a separate 16,384-patch exact capacity, so derive its bounded
  // presentation and the complete decoder token stream before opening either
  // neural checkpoint or allocating a keyframe arena. This also makes an
  // impossible multi-reference/prompt aggregate a cheap transactional error.
  std::vector<text::QwenImageGrid> reference_conditioning_grids;
  std::vector<int32_t> reference_conditioning_ids;
  std::vector<PreparedReference> prepared_media;
  const bool mixed_reference_video =
      options.inference_backend == DeviceBackend::kCuda && !env_flag("SLOPFAB_REFERENCE_FP32");
  const auto media_authority = options.inference_backend == DeviceBackend::kCuda
                                   ? (mixed_reference_video ? ReferenceEncoderAuthority::kCudaFp16
                                                            : ReferenceEncoderAuthority::kCudaFp32)
                                   : ReferenceEncoderAuthority::kVulkanFp32;
  const std::string media_key = cache_references && !request.reference_media.empty()
                                    ? media_encoding_cache_key(request, media_authority) + arithmetic_key
                                    : std::string();
  const auto* cached_media = cache_references ? reuse.media_cache.find(media_key) : nullptr;
  for (const auto& media : request.reference_media) {
    if (!notify(RunStage::kReferences, -1, 0))
      return stop("reference preprocessing");
    const auto t0 = Clock::now();
    const auto reference_options =
        request.video_transition
            ? transition_reference_options(plan.canvas_width, plan.canvas_height,
                                           prepared_media.empty() ? -1 : 1)
            : plan.conditioning.reference_options(plan.canvas_width, plan.canvas_height);
    prepared_media.push_back(prepare_reference_condition(*media, double(plan.sampling_frames) / 24,
                                                         !cached_media, reference_options));
    if (plan.conditioning.pin_target_audio && request.regenerate.mode.empty()) {
      auto& prepared = prepared_media.back();
      prepared.plan.audio_samples =
          static_cast<int>(std::floor(double(plan.sampling_frames + 1) / 24 * 32000 + .5));
      if (!cached_media)
        prepared.audio = prepare_target_audio(media->soundtrack() ? *media->soundtrack() :
                                               ReferenceAudio{{}, 2, 32000, 0}, plan.sampling_frames);
    }
    if (options.verbose) {
      const auto& p = prepared_media.back().plan;
      std::printf("references  preprocess %zu: %dx%d, %d VAE frames, %d audio samples in %.3f s\n",
                  prepared_media.size(), p.width, p.height, p.encoding_frames, p.audio_samples,
                  seconds_since(t0));
    }
  }
  std::vector<text::QwenPixelValues> media_qwen_pairs;
  // Outpainting needs semantic understanding of the source scene, but an
  // ordinary DiT reference would independently resize/reframe it. Qwen gets
  // the original crop; the DiT gets a positioned crop of the pinned latents.
  std::vector<RGBImage> outpaint_prompt_images;
  std::vector<RGBImage> image_model_prompt_images;
  if (plan.model.family == "h3_image") {
    // Qwen and the VAE resize independently from the original. Reusing the
    // rounded VAE canvas can change the aspect ratio and Qwen token grid.
    if (masked_image_edit) {
      const auto& source = *request.image_edit.image;
      int h = 0, w = 0;
      h3_image_reference_size(source.width, source.height, &h, &w, true);
      image_model_prompt_images.push_back(resize_reference_lanczos(source, w, h));
    }
    for (const auto& path : image_paths) {
      auto image = load_reference_image(path);
      int h = 0, w = 0;
      h3_image_reference_size(image.width, image.height, &h, &w, true);
      image_model_prompt_images.push_back(resize_reference_lanczos(image, w, h));
    }
  }
  if (request.image_edit.invert_mask) {
    outpaint_prompt_images.push_back(outpaint_source_image(request.image_edit));
    const auto& pictures = plan.model.family == "h3_image" ? image_model_prompt_images : reference_images;
    outpaint_prompt_images.insert(outpaint_prompt_images.end(), pictures.begin(), pictures.end());
  }
  PromptInputs prompt_inputs{fixed_prompt,
                             reference_identities,
                             request.image_edit.invert_mask ? outpaint_prompt_images :
                                 plan.model.family == "h3_image" ? image_model_prompt_images : reference_images,
                             reference_conditioning_grids,
                             reference_conditioning_ids,
                             media_qwen_pairs,
                             conditioning_tokenizer};
  if (!prepare_multimodal_prompt(request, options, prepared_media, prompt_inputs, result))
    return result;

  // --- latents ---------------------------------------------------------------

  std::vector<float> video_rows; // [V, 96]
  std::vector<float> audio_rows; // [Sa, 32]

  // Supplied initial latents, if any. Read before anything expensive happens so
  // a wrong shape fails in a second rather than after 25 GB of conditioner.
  std::vector<float> init_video;
  std::vector<float> init_audio;
  if (!request.regenerate.mode.empty()) {
    init_audio = regenerate_silence(request.regenerate.silence_path);
    if (init_audio.size() != size_t(layout.num_audio_rows) * 32)
      throw std::invalid_argument("Regenerate target audio geometry does not match the 124-frame silence latent");
  }
  std::shared_ptr<InpaintConstraint> inpaint;
  std::shared_ptr<ContinuationConstraint> continuation_constraint;
  if (request.bridge)
    continuation_constraint = std::make_shared<ContinuationConstraint>(
        make_bridge_constraint(*request.bridge, plan.bridge));
  if (request.end_anchor_latents)
    continuation_constraint = std::make_shared<ContinuationConstraint>(
        make_latent_end_anchor_constraint(*request.end_anchor_latents, request.continuation.get(),
                                          plan.latent_end_anchor));
  else if (request.continuation && request.keystone.source)
    continuation_constraint = std::make_shared<ContinuationConstraint>(
        make_keystone_constraint(*request.continuation, plan.continuation, request.keystone));
  else if (request.continuation_lock_overlap || request.continuation_source_noise > 0 ||
           (request.continuation && request.context_noise.strength > 0))
    continuation_constraint = std::make_shared<ContinuationConstraint>(
        make_continuation_constraint(*request.continuation, plan.continuation));
  if (continuation_constraint && request.context_noise.strength > 0)
    continuation_constraint->set_context_noise(request.context_noise, plan.layout.rows_per_frame());
  if (!options.init_latents_path.empty()) {
    SafeTensors file;
    file.open(options.init_latents_path);
    init_video = to_f32(file.at("video_rows"));
    init_audio = to_f32(file.at("audio_rows"));
    const size_t want_video = static_cast<size_t>(layout.num_video_rows) * 96;
    const size_t want_audio = static_cast<size_t>(layout.num_audio_rows) * 32;
    if (init_video.size() != want_video || init_audio.size() != want_audio) {
      result.message = "--init-latents " + options.init_latents_path + " holds " +
                       std::to_string(init_video.size()) + " video and " +
                       std::to_string(init_audio.size()) + " audio floats; this geometry wants " +
                       std::to_string(want_video) + " and " + std::to_string(want_audio);
      return result;
    }
    if (options.verbose) {
      std::printf("latents     %s replaces the seeded draw (%d video rows, %d audio rows)\n",
                  options.init_latents_path.c_str(), layout.num_video_rows, layout.num_audio_rows);
    }
  }

  if (options.source == LatentSource::kDenoise) {
    if (request.transformer_path.empty() ||
        (options.prompt_embedding_path.empty() && request.text_encoder_path.empty())) {
      result.message = "generate needs --transformer and either --text-encoder or "
                       "--prompt-embedding (or pass "
                       "--synthetic-latents to skip conditioning and denoising)";
      return result;
    }
    // Ref2VA and the pruned T2VA/FL2VA transformer share most tensor names but
    // have incompatible timestep/AdaLN graphs. Check the cheap header contract
    // before loading the 15+ GiB conditioner so a wrong --transformer fails in
    // milliseconds rather than after an otherwise successful text encode.
    if (request.has_references() && request.remake_mode.empty()) {
      try {
        SafeTensors transformer_header;
        transformer_header.open(request.transformer_path);
        dit::require_ref2va_transformer(transformer_header, 1);

      } catch (const std::exception& e) {
        result.message = e.what();
        return result;
      }
    }

    const auto encode_image = [&](auto& encoder, const RGBImage& image,
                                  const std::vector<float>& mean, const std::vector<float>& stddev) {
      if (plan.model.family != "h3_image")
        return encoder.encode_reference_image(image, mean, stddev);
      const auto pixels = vae::prepare_keyframe_pixels(image);
      const auto moments = encoder.encode_moments(pixels.data(), image.height, image.width);
      const int h = image.height / 16, w = image.width / 16;
      const auto normal = vae::torch_cpu_normal_seed42(size_t(24) * h * w);
      const auto latents = vae::sample_keyframe_latents(moments.data(), normal.data(), h, w,
                                                      mean, stddev, false);
      return vae::patchify_keyframe_latents(latents.data(), h, w);
    };
    if (request.image_edit.image) {
      if (!notify(RunStage::kReferences, -1, 0))
        return stop("image edit encoding");
      const RGBImage image =
          pad_edit_image(request.image_edit, plan.canvas_width, plan.canvas_height);
      SafeTensors vae_file;
      vae_file.open(request.video_vae_path);
      const auto mean = read_stat(vae_file, "latents_mean", 24);
      const auto stddev = read_stat(vae_file, "latents_std", 24);
      inpaint = std::make_shared<InpaintConstraint>();
      if (options.inference_backend == DeviceBackend::kCuda) {
#if SLOPFAB_WITH_CUDA
        vae::KeyframeEncoder encoder(vae_file);
        inpaint->original = encode_image(encoder, image, mean, stddev);
#else
        throw std::logic_error("CUDA inference compiled out after validation");
#endif
      } else {
#if SLOPFAB_WITH_VULKAN
        vulkan::Device device = create_vulkan_inference_device(options.vulkan_portable_arithmetic);
        auto encoder = vulkan::KeyframeEncoder::create(device);
        encoder.load(vae_file);
        inpaint->original = encode_image(encoder, image, mean, stddev);
#endif
      }
      inpaint->mask = edit_mask_rows(request.image_edit, plan.canvas_width, plan.canvas_height);
      inpaint->langevin_steps = request.image_edit.invert_mask ? request.image_edit.langevin_steps : 0;
      const auto noise =
          sampler::video_noise(request.seed, 1, layout.latent_height, layout.latent_width);
      inpaint->noise.resize(noise.size());
      dit::patchify_video(noise.data(), layout, inpaint->noise.data());
      inpaint->validate(static_cast<size_t>(layout.num_video_rows) * 96);
    }

    // --- fixed image anchors ------------------------------------------------
    std::vector<float> condition_video_rows;
    std::vector<float> condition_audio_rows;
    std::vector<float> start_anchor_rows, end_anchor_rows;
    std::vector<float> remake_keyframe_rows;
    std::vector<dit::ReferenceGeometry> reference_geometry;
    if (!reference_images.empty()) {
      if (request.video_vae_path.empty()) {
        result.message = "image references and frame anchors require --video-vae for H3 image encoding";
        return result;
      }
      const Clock::time_point t0 = Clock::now();

      // The clean anchors: the six-level Conv3D keyframe encode at the resized
      // resolution, which reads nothing seed-dependent and so is cached whole.
      std::vector<std::vector<float>> owned_clean_rows;
      std::vector<dit::ReferenceGeometry> owned_geometry;
      std::vector<std::vector<float>>& clean_rows =
          cache_references ? reuse.clean_reference_rows : owned_clean_rows;
      std::vector<dit::ReferenceGeometry>& geometry =
          cache_references ? reuse.reference_geometry : owned_geometry;

      const bool encode_cache_hit =
          reference_cache_hit && cache_references && clean_rows.size() == reference_images.size();
      if (!encode_cache_hit) {
        if (cache_references)
          reuse.reference_valid = false;
        clean_rows.clear();
        geometry.clear();
        SafeTensors vae_file;
        vae_file.open(request.video_vae_path);
        const std::vector<float> mean = read_stat(vae_file, "latents_mean", 24);
        const std::vector<float> stddev = read_stat(vae_file, "latents_std", 24);
        const auto encode_keyframes = [&](auto& encoder) {
          for (size_t i = 0; i < remake_keyframes.size(); ++i) {
            const auto& image = remake_keyframes[i];
            auto rows = encode_image(encoder, image, mean, stddev);
            const uint64_t seed = request.seed ^ (0x9e3779b97f4a7c15ULL *
                (request.reference_media.size() + reference_images.size() + i + 1));
            const auto noise = sampler::video_noise(seed, 1, image.height / 16, image.width / 16);
            const auto packed = vae::patchify_keyframe_latents(noise.data(), image.height / 16, image.width / 16);
            sampler::FlowScheduler::scale_noise(rows.data(), packed.data(), 0.999f, rows.size(), rows.data());
            remake_keyframe_rows.insert(remake_keyframe_rows.end(), rows.begin(), rows.end());
          }
        };
        if (options.inference_backend == DeviceBackend::kCuda) {
#if SLOPFAB_WITH_CUDA
          vae::KeyframeEncoder image_encoder(vae_file);
          for (const RGBImage& image : reference_images) {
            clean_rows.push_back(encode_image(image_encoder, image, mean, stddev));
            geometry.push_back(
                {dit::ReferenceKind::kImage, 1, image.height / 16, image.width / 16, 0});
          }
          encode_keyframes(image_encoder);
#else
          throw std::logic_error("CUDA inference compiled out after validation");
#endif
        } else {
#if SLOPFAB_WITH_VULKAN
          vulkan::Device keyframe_device = create_vulkan_inference_device(options.vulkan_portable_arithmetic);
          vulkan::KeyframeEncoder image_encoder = vulkan::KeyframeEncoder::create(keyframe_device);
          image_encoder.load(vae_file);
          for (const RGBImage& image : reference_images) {
            clean_rows.push_back(encode_image(image_encoder, image, mean, stddev));
            geometry.push_back(
                {dit::ReferenceKind::kImage, 1, image.height / 16, image.width / 16, 0});
          }
          encode_keyframes(image_encoder);
          if (options.verbose) {
            const auto& stats = image_encoder.stats();
            std::printf(
                "keyframes   Vulkan exact peak/reserved %.2f/%.2f GiB, %llu descriptors\n",
                static_cast<double>(stats.allocator_peak_used_bytes) / (1024.0 * 1024.0 * 1024.0),
                static_cast<double>(stats.allocator_reserved_bytes) / (1024.0 * 1024.0 * 1024.0),
                static_cast<unsigned long long>(stats.descriptor_set_allocations));
          }
          image_encoder.unload();
#else
          throw std::logic_error("Vulkan keyframe encoder compiled out after validation");
#endif
        }
        if (cache_references) {
          reuse.reference_key = reference_key;
          reuse.reference_valid = true;
        }
      }

      // Released Ref2VA anchors are almost clean, but not quite: the fixed
      // timestep is 0.999 and the request generator contributes the other
      // 0.001. That last 0.001 is the only seed-dependent thing here, so it is
      // reapplied every generation onto a fresh copy of the cached rows. Keep
      // each ordered reference on its own deterministic stream.
      reference_geometry = geometry;
      reference_geometry.resize(image_reference_count);
      for (size_t reference_index = 0; reference_index < reference_images.size();
           ++reference_index) {
        const RGBImage& image = reference_images[reference_index];
        std::vector<float> rows = clean_rows[reference_index];
        const int latent_h = image.height / 16;
        const int latent_w = image.width / 16;
        const uint64_t reference_seed =
            request.seed ^ (0x9e3779b97f4a7c15ULL *
                            (reference_index + 1 +
                             (plan.conditioning.video_first ? request.reference_media.size() : 0)));
        // Image PDD references restart the same CPU RNG in patch-row order.
        std::vector<float> noise_rows;
        if (plan.model.family == "h3_image") {
          noise_rows = vae::torch_cpu_normal(rows.size(), request.seed);
        } else {
          const auto noise_latents = sampler::video_noise(reference_seed, 1, latent_h, latent_w);
          noise_rows = vae::patchify_keyframe_latents(noise_latents.data(), latent_h, latent_w);
        }
        sampler::FlowScheduler::scale_noise(rows.data(), noise_rows.data(), 0.999f, rows.size(),
                                            rows.data());
        if (!request.start_anchor_path.empty() && reference_index == image_reference_count) {
          start_anchor_rows = std::move(rows);
        } else if (!request.end_anchor_path.empty() && reference_index + 1 == reference_images.size()) {
          end_anchor_rows = std::move(rows);
        } else {
          condition_video_rows.insert(condition_video_rows.end(), rows.begin(), rows.end());
        }
      }
      if (options.verbose)
        std::printf("references  %zu images -> %zu fixed video rows in %.2f s%s\n",
                    reference_images.size(), (condition_video_rows.size() + start_anchor_rows.size() + end_anchor_rows.size()) / 96, seconds_since(t0),
                    encode_cache_hit ? " (cached encode)" : "");
    }

    if (!prepared_media.empty()) {
      std::vector<EncodedReferenceCondition> encoded_media(prepared_media.size());
      for (size_t i = 0; i < prepared_media.size(); ++i)
        encoded_media[i].geometry = prepared_media[i].plan.geometry;
      bool has_video = false, has_audio = false;
      for (const auto& media : prepared_media) {
        has_video |= !media.frames.empty();
        has_audio |= media.plan.audio_samples > 0;
      }
      if (has_video && request.video_vae_path.empty())
        throw std::runtime_error("reference video requires --video-vae");
      if (has_audio && request.audio_vae_path.empty())
        throw std::runtime_error("reference audio requires --audio-vae");
      if (has_video && !cached_media) {
        const auto load_start = Clock::now();
        SafeTensors checkpoint;
        checkpoint.open(request.video_vae_path);
#if SLOPFAB_WITH_CUDA
        std::unique_ptr<vae::KeyframeEncoder> cuda_encoder;
#endif
#if SLOPFAB_WITH_VULKAN
        vulkan::Device device;
        std::unique_ptr<vulkan::ReferenceEncoder> vk_encoder;
        if (options.inference_backend == DeviceBackend::kVulkan) {
          device = create_vulkan_inference_device(options.vulkan_portable_arithmetic);
          vk_encoder = std::make_unique<vulkan::ReferenceEncoder>(device, checkpoint, false);
        } else
#endif
#if SLOPFAB_WITH_CUDA
          cuda_encoder = std::make_unique<vae::KeyframeEncoder>(checkpoint);
#else
          throw std::logic_error("CUDA reference encoder compiled out after validation");
#endif
        auto mean = read_stat(checkpoint, "latents_mean", 24),
             stddev = read_stat(checkpoint, "latents_std", 24);
        if (options.verbose)
          std::printf("references  video VAE load in %.3f s (%s activations)\n",
                      seconds_since(load_start), mixed_reference_video ? "fp16" : "fp32");
        for (size_t i = 0; i < prepared_media.size(); ++i) {
          const auto& media = prepared_media[i];
          if (media.frames.empty())
            continue;
          if (!notify(RunStage::kReferences, -1, 0))
            return stop("reference video encode");
          const auto encode_start = Clock::now();
          std::vector<float> rows;
#if SLOPFAB_WITH_VULKAN
          if (vk_encoder)
            rows = vk_encoder->encode_reference_video(media.frames, media.plan.encoding_frames,
                                                      mean, stddev);
          else
#endif
#if SLOPFAB_WITH_CUDA
            rows = cuda_encoder->encode_reference_video(media.frames, media.plan.encoding_frames,
                                                        mean, stddev, mixed_reference_video);
#else
            throw std::logic_error("CUDA reference encoder compiled out after validation");
#endif
          if (options.verbose)
            std::printf("references  video %zu: %dx%d, %d frames -> %zu rows in %.3f s\n", i + 1,
                        media.plan.width, media.plan.height, media.plan.encoding_frames,
                        rows.size() / 96, seconds_since(encode_start));
          encoded_media[i].video_rows = std::move(rows);
        }
#if SLOPFAB_WITH_VULKAN
        if (vk_encoder && options.verbose)
          vk_encoder->report_memory();
#endif
      }
      if (has_audio && !cached_media) {
        const auto load_start = Clock::now();
        SafeTensors checkpoint;
        checkpoint.open(request.audio_vae_path);
#if SLOPFAB_WITH_CUDA
        std::unique_ptr<vae::AudioEncoder> cuda_encoder;
#endif
#if SLOPFAB_WITH_VULKAN
        vulkan::Device device;
        std::unique_ptr<vulkan::ReferenceEncoder> vk_encoder;
        if (options.inference_backend == DeviceBackend::kVulkan) {
          device = create_vulkan_inference_device(options.vulkan_portable_arithmetic);
          vk_encoder = std::make_unique<vulkan::ReferenceEncoder>(device, checkpoint, true);
        } else
#endif
#if SLOPFAB_WITH_CUDA
          cuda_encoder = std::make_unique<vae::AudioEncoder>(checkpoint);
#else
          throw std::logic_error("CUDA reference encoder compiled out after validation");
#endif
        if (options.verbose)
          std::printf("references  audio VAE load in %.3f s\n", seconds_since(load_start));
        for (size_t i = 0; i < prepared_media.size(); ++i) {
          const auto& media = prepared_media[i];
          if (media.audio.empty())
            continue;
          if (!notify(RunStage::kReferences, -1, 0))
            return stop("reference audio encode");
          const auto encode_start = Clock::now();
          std::vector<float> rows;
#if SLOPFAB_WITH_VULKAN
          if (vk_encoder)
            rows = vk_encoder->encode_reference(media.audio.data(), media.plan.audio_samples);
          else
#endif
#if SLOPFAB_WITH_CUDA
            rows = cuda_encoder->encode_reference(media.audio.data(), media.plan.audio_samples);
#else
            throw std::logic_error("CUDA reference encoder compiled out after validation");
#endif
          if (options.verbose)
            std::printf("references  audio: %d samples -> %zu rows in %.3f s\n",
                        media.plan.audio_samples, rows.size() / 32, seconds_since(encode_start));
          encoded_media[i].audio_rows = std::move(rows);
        }
#if SLOPFAB_WITH_VULKAN
        if (vk_encoder && options.verbose)
          vk_encoder->report_memory();
#endif
      }
      const auto& clean_media = cached_media ? *cached_media : encoded_media;
      for (size_t i = 0; i < clean_media.size(); ++i) {
        append_encoded_reference_condition(
            clean_media[i], request.seed,
            (plan.conditioning.video_first ? 0 : reference_images.size()) + i, condition_video_rows,
            condition_audio_rows, plan.conditioning.include_reference_audio);
        reference_geometry.push_back(clean_media[i].geometry);
      }
      if (plan.conditioning.pin_target_audio && request.regenerate.mode.empty())
        init_audio = target_audio_rows(clean_media.front().audio_rows, layout.num_audio_latents);
      if (!request.regenerate.mode.empty() && request.regenerate.mode != "hf8") {
        const auto& draft = clean_media.front();
        const auto& p = prepared_media.front().plan;
        dit::SequenceLayout source;
        source.num_latent_frames = layout.num_latent_frames;
        source.latent_height = p.height / 16;
        source.latent_width = p.width / 16;
        source.num_video_rows = source.num_latent_frames * source.rows_per_frame();
        if (draft.video_rows.size() != size_t(source.num_video_rows) * 96)
          throw std::invalid_argument("Regenerate draft must encode to the target's 37 latent frames");
        std::vector<float> volume(draft.video_rows.size());
        dit::unpatchify_video(draft.video_rows.data(), source, volume.data());
        LatentUpscaleOptions upscale;
        upscale.temporal_chunking = false;
        upscale.target_width = plan.canvas_width;
        upscale.target_height = plan.canvas_height;
        volume = upscale_latents(volume, source.num_latent_frames, source.latent_height,
                                 source.latent_width, request.regenerate.upsampler_path,
                                 options.inference_backend, upscale, [&](int step, int total) {
                                   return notify(RunStage::kReferences, step, total);
                                 });
        const auto noise = sampler::video_noise(request.seed, layout.num_latent_frames,
                                                layout.latent_height, layout.latent_width);
        const float sigma = plan.video_sigmas.front();
        for (size_t i = 0; i < volume.size(); ++i)
          volume[i] = (1 - sigma) * volume[i] + sigma * noise[i];
        init_video.resize(volume.size());
        dit::patchify_video(volume.data(), layout, init_video.data());
      }
      if (cached_media && options.verbose)
        std::printf("references  reusing %zu encoded media references (host cache)\n",
                    clean_media.size());
      if (!cached_media && cache_references)
        reuse.media_cache.store(media_key, std::move(encoded_media));
    }

    if (plan.conditioning.video_first)
      order_animate_references(reference_geometry, condition_video_rows);

    if (request.has_refmods()) {
      if (!notify(RunStage::kReferences, -1, 0))
        return stop("refmod conditioning");
      append_refmod_conditions(request.refmods, request.seed, reference_geometry,
                               condition_video_rows, condition_audio_rows);
    }

    if (request.end_anchor_latents) {
      append_latent_end_anchor_guides(*request.end_anchor_latents, request.continuation.get(),
                                      plan.latent_end_anchor, request.seed, reference_geometry,
                                      condition_video_rows, condition_audio_rows);
    } else if (request.continuation) {
      append_continuation_guide(*request.continuation, plan.continuation, request.seed,
                                reference_geometry, condition_video_rows, condition_audio_rows,
                                request.keystone);
    }
    if (request.bridge)
      append_bridge_guides(*request.bridge, plan.bridge, request.seed, reference_geometry,
                           condition_video_rows, condition_audio_rows);
    if (request.video_transition)
      align_transition_guides(reference_geometry, layout.num_latent_frames);

    // Temporal guides follow all ordinary references. Keep the anchors last
    // even when media/refmods or continuation have appended their own rows.
    if (!request.remake_pins.empty()) {
      const auto pins = remake_keyframe_geometry(request.remake_pins, layout);
      reference_geometry.insert(reference_geometry.end(), pins.begin(), pins.end());
      condition_video_rows.insert(condition_video_rows.end(), remake_keyframe_rows.begin(), remake_keyframe_rows.end());
    }
    if (!request.start_anchor_path.empty()) {
      reference_geometry.push_back(start_anchor_geometry(layout));
      condition_video_rows.insert(condition_video_rows.end(), start_anchor_rows.begin(), start_anchor_rows.end());
    }
    if (!request.end_anchor_path.empty()) {
      reference_geometry.push_back(end_anchor_geometry(layout));
      condition_video_rows.insert(condition_video_rows.end(), end_anchor_rows.begin(), end_anchor_rows.end());
    }

    if (request.image_edit.invert_mask)
      append_outpaint_keyframe(request.image_edit, plan.canvas_width, plan.canvas_height,
                              inpaint->original, reference_geometry, condition_video_rows);

    if (!notify(RunStage::kConditioning, -1, 0))
      return stop("conditioning");
    text::PromptEmbedding prompt;
    if (!encode_h3_prompt(request, options, reuse, prompt_inputs, prompt, result))
      return result;

    // --- denoise ------------------------------------------------------------
    //
    // The sequence changes at the split even when the weights are identical.
    const int total_steps = plan.num_model_evaluations();
    const int refine_steps = options.audio_refine_steps;
    const int all_steps = total_steps + refine_steps;
    const std::vector<LoraSpec> no_adapters;
    for (int pass = plan.split_evaluation ? 0 : 1; pass <= (refine_steps ? 2 : 1); ++pass) {
      const bool refine = pass == 2;
      const bool pool_context = refine && options.audio_refine_downsample > 1;
      dit::SequenceLayout live = pass == 0 ? plan.draft_layout : layout;
      const auto* pixel_adapter = refine ? nullptr : pi_pixels.adapter.get();
      const int offset = refine ? total_steps : 0;
      const bool draft = pass == 0;
      const sampler::DenoiseRange range = draft ? sampler::DenoiseRange{0, plan.split_evaluation}
                                                : sampler::DenoiseRange{refine ? 0 : plan.split_evaluation, 0};
      const int stage_steps = refine ? refine_steps : draft ? range.end : total_steps - range.begin;
      const auto& transformer_path = refine ? request.audio_refiner_path()
                                            : draft ? draft_path : request.transformer_path;
      const auto& stage_specs = refine ? no_adapters : draft ? draft_specs : request.loras;
      LoraAdapters draft_loras;
      auto& stage_loras = (draft || refine) ? draft_loras : loras;
      if (draft && !stage_specs.empty()) {
        SafeTensors base;
        base.open(transformer_path);
        stage_loras.load(stage_specs, base);
        if (stage_loras.pi_h3() || stage_loras.hyperflow())
          throw std::invalid_argument("split LoRAs require ordinary H3 adapters");
      }
      // Keep every original sigma and evaluation index. Neither supported
      // split sampler carries solver history across updates.
      sampler::FlowScheduler video_sched(plan.video_sigma_shift);
      sampler::FlowScheduler audio_sched(plan.audio_sigma_shift);
      if (refine) {
        // Video stays clean at t=1. Its scheduler supplies only joint step indices.
        const float strength = options.audio_refine_strength;
        init_video = pool_context ? audio_video_context(video_rows, live, options.audio_refine_downsample)
                                  : std::move(video_rows);
        if (strength == 1.f) {
          // A fresh soundtrack uses the base H3 schedule and seed, independent
          // of the adapter's first-pass audio and its distilled sampling grid.
          video_sched.set_timesteps(refine_steps);
          audio_sched.set_timesteps(refine_steps);
          init_audio = sampler::audio_noise(request.seed, layout.num_audio_latents);
        } else {
          std::vector<float> grid(refine_steps + 1);
          for (int i = 0; i < refine_steps; ++i)
            grid[i] = strength * (refine_steps - i) / refine_steps;
          audio_sched.set_sigmas(grid);
          video_sched.set_sigmas(grid);
          init_audio = sampler::audio_noise(request.seed ^ 0x7d43d7f9b5ca16e3ULL, layout.num_audio_latents);
          if (init_audio.size() != audio_rows.size())
            throw std::logic_error("audio refinement latent size mismatch");
          for (size_t i = 0; i < init_audio.size(); ++i)
            init_audio[i] = (1.f - strength) * audio_rows[i] + strength * init_audio[i];
        }
        if (options.verbose)
          std::printf("refining    audio at sigma %.3f with %d H3 steps, %s\n",
                      strength, refine_steps, transformer_path.c_str());
      } else {
        video_sched.set_sigmas(plan.video_sigmas);
        audio_sched.set_sigmas(plan.audio_sigmas);
        video_sched.set_sampler(resolve_sampling_sampler(plan, options.sampler));
        audio_sched.set_sampler(resolve_sampling_sampler(plan, options.sampler));
      }
      if (!refine && plan.split_evaluation && options.verbose)
        std::printf("split       %s, %d calls, %s\n", draft ? "draft" : "refinement",
                    stage_steps, transformer_path.c_str());

      // The layout only now knows its text length, so the packed sequence and its
      // rotary coordinates are built here rather than in `resolve_plan`.
      dit::PackedIndices idx;
      std::vector<double> pos;
      if (reference_geometry.empty()) {
        live.num_text = prompt.num_tokens;
        idx = dit::build_indices(live);
        pos = dit::build_position_ids(live, plan.geometry);
      } else {
        dit::Ref2VAPackedSequence packed = dit::build_ref2va_packed_sequence(
            prompt.modality_tags, reference_geometry, live.num_latent_frames, live.latent_height,
            live.latent_width, live.num_audio_latents);
        live = std::move(packed.layout);
        idx = std::move(packed.indices);
        pos = std::move(packed.position_ids);
      }

      if (request.continuation_source_noise > 0) {
        const auto noise = sampler::video_noise(request.seed, live.num_latent_frames,
                                                live.latent_height, live.latent_width);
        init_video.resize(size_t(live.num_video_rows) * 96);
        dit::patchify_video(noise.data(), live, init_video.data());
        const int prefix = request.end_anchor_latents ? plan.latent_end_anchor.prefix_video_latents
                                                      : plan.continuation.overlap_video_latents;
        const int suffix = request.end_anchor_latents ? plan.latent_end_anchor.suffix_video_latents : 0;
        initialize_continuation_middle(*request.continuation, prefix, suffix,
                                       plan.video_sigmas.front(), init_video);
      }
      auto accept_rows = [&](auto& out) {
        if (!refine) {
          video_rows = std::move(out.video_rows);
          audio_rows = std::move(out.audio_rows);
          return;
        }
        if (!pool_context)
          video_rows = std::move(init_video);
        if (options.audio_refine_strength == 1.f) {
          // Replace both channels, including the original stereo difference.
          audio_rows = std::move(out.audio_rows);
          return;
        }
        // H3 stores contiguous left and right latent planes. Preserve their
        // difference: unrestrained refinement tends to collapse stereo ambience.
        if (out.audio_rows.size() != audio_rows.size() || audio_rows.size() % 2)
          throw std::logic_error("audio refinement changed the latent layout");
        const size_t plane = audio_rows.size() / 2;
        for (size_t i = 0; i < plane; ++i) {
          const float delta = ((out.audio_rows[i] - audio_rows[i]) +
                               (out.audio_rows[i + plane] - audio_rows[i + plane])) * .5f;
          audio_rows[i] += delta;
          audio_rows[i + plane] += delta;
        }
      };
      bool reuse_weights = false;
#if SLOPFAB_WITH_CUDA
      reuse_weights = bool(cached);
#endif
      if (!reuse_weights && !notify(RunStage::kTransformerLoad, -1, 0))
        return stop("transformer load");
      std::shared_ptr<dit::VedaRequest> veda;
      if (options.attention_mode == AttentionMode::kVeda) {
        veda = dit::prepare_veda(options.veda, live);
        if (options.verbose) {
          const bool exact =
              veda->plan.grid ==
              dit::VedaShape{live.num_latent_frames, live.latent_height / 2, live.latent_width / 2};
          std::printf("VEDA       %s tile plan %s; generated sparsity %s; references dense\n",
                      exact ? "trained" : "nearest trained", veda->plan.name.c_str(),
                      options.veda.generated_sparsity.c_str());
        }
      }
      Clock::time_point loop_start;
      const auto begin_denoise = [&] {
        // CUDA streams VAE blocks on first use. Whole-file prefetch would
        // compete with streamed denoising weights on the same drive.
        if (!draft && (refine || !refine_steps) && options.inference_backend == DeviceBackend::kVulkan) {
          std::vector<std::string> paths{video_prefetch_path};
          if (!request.still_image) paths.push_back(request.audio_vae_path);
          vae_prefetch.start(std::move(paths), options.verbose);
        }
        loop_start = Clock::now();
        return range.begin != 0 || refine || notify(RunStage::kDenoising, -1, all_steps);
      };
      const auto report_step = [&](int step, int) {
        if (options.verbose) {
          const double per_step = seconds_since(loop_start) / (step + 1 - range.begin);
          const int remaining = range.begin + stage_steps - step - 1;
          std::printf("\rstep %d/%d  %.1f s/step  %seta %.0f s      ", offset + step + 1, all_steps,
                      per_step, refine ? "audio " : draft ? "draft " : "", per_step * remaining);
          std::fflush(stdout);
        }
        return notify(RunStage::kDenoising, offset + step, all_steps);
      };
      if (options.inference_backend == DeviceBackend::kCuda) {
#if SLOPFAB_WITH_CUDA
        const auto t0 = Clock::now();
        double load_seconds = 0, prepare_seconds = 0;
        const bool keep_weights = cacheable &&
            (draft ? draft_key == final_key : !refine_steps && options.reuse_models && !options.release_reused_models);
        const auto& key = draft ? draft_key : final_key;
        auto owner = std::move(cached);
        dit::TransformerLoadOptions load_options;
        load_options.layout = &live;
        load_options.block_cache = !refine && request.block_cache_span > 0;
        if (options.reference_cache && !refine)
          load_options.reference_cache_steps = total_steps;
        dit::TransformerConfig transformer_config;
        if (plan.model.family == "ph3_image") {
          transformer_config.adaln_rank = 16;
          transformer_config.adaln_table_rows = 4097;
        }
        auto prepare = [&](dit::Transformer& model) {
          // Before prepare_sequence: that is where the per-query-tile key ranges are
          // built, and they depend on the band.
          model.set_attention_band(options.attention_band);
          model.set_sol_schedule(options.sol_schedule);
          if (options.attention_band > 0 && options.verbose) {
            std::printf("attention  frame band +/-%d latent frames (lossy, changes the sample)\n",
                        options.attention_band);
          }
          if (options.verbose) {
            std::printf("attention  backend %s\n", plan.model.compressed_attention
                                                       ? "vsa-h3 (dense text refiner)"
                                                       : attention_mode_name(options.attention_mode));
          }
          // Also before prepare_sequence, and for the same kind of reason: that is
          // where the two residual-stream-sized buffers are allocated, so a cache
          // configured afterwards would run against unallocated memory.
          {
            dit::BlockCacheConfig bc;
            bc.span = refine ? 0 : request.block_cache_span;
            bc.start = request.block_cache_start;
            bc.interval = request.block_cache_interval;
            bc.warmup = request.block_cache_warmup;
            model.set_block_cache(bc, plan.num_model_evaluations());
            if (bc.enabled() && options.verbose) {
              const dit::BlockSpan span = model.block_cache_span();
              std::printf("block cache blocks [%d,%d) of %d reused every %d-th step, warmup %d "
                          "(lossy, changes the sample)\n",
                          span.begin, span.end, model.num_blocks(), bc.interval,
                          std::max(dit::kMinBlockWarmup, bc.warmup));
            }
          }
          model.prepare_text(prompt.data.data(), prompt.num_tokens);
          {
            cuda::StageMemorySpan memory("transformer.sequence");
            model.prepare_sequence(live, idx, pos);
          }
        };
        for (;;) {
          const auto start = Clock::now();
          if (!reuse_weights) {
            owner = std::make_shared<CudaH3Weights>(cuda_device, key);
            owner->model = std::make_unique<dit::Transformer>();
            if (keep_weights || pixel_adapter)
              owner->checkpoint.open(transformer_path);
          }
          auto& model = *owner->model;
          auto& file = owner->checkpoint;
          model.set_attention_mode(options.attention_mode);
          if (veda)
            model.set_veda(veda);
          load_options.overlay_base = pixel_adapter ? &file : nullptr;
          if (pixel_adapter) {
            dit::AdaLNTable table;
            table.load(file);
            pi_pixels.code = table.lookup(plan.video_timesteps.back());
          }
          try {
            bool ready = true;
            if (reuse_weights) {
              ready = model.resume(file, load_options);
            } else if (pixel_adapter) {
              auto overlay = dit::pi_h3_overlay(file, *pixel_adapter);
              model.load(overlay, transformer_config, &stage_loras, load_options);
            } else if (keep_weights) {
              model.load(file, transformer_config, &stage_loras, load_options);
            } else {
              model.load_file(transformer_path, transformer_config, &stage_loras, load_options);
            }
            if (ready) {
              load_seconds = seconds_since(start);
              if (!reuse_weights)
                result.seconds_transformer_load += load_seconds;
              if (options.verbose)
                std::printf("transformer %.2f GiB reserved, %d packed rows, %s in %.2f s\n",
                            double(model.weight_bytes()) / (1ull << 30), live.total_rows(),
                            reuse_weights ? "reused" : "prepared", load_seconds);
              const auto prep = Clock::now();
              prepare(model);
              prepare_seconds = seconds_since(prep);
              result.seconds_prepare += prepare_seconds;
              break;
            }
          } catch (const cuda::Error& e) {
            if (!reuse_weights || e.status() != cudaErrorMemoryAllocation)
              throw;
            (void)cudaGetLastError();
          }
          // VRAM may have changed since planning. Drop the old allocations and
          // let the normal loader retry with a smaller resident prefix.
          owner.reset();
          reuse_weights = false;
          if (!notify(RunStage::kTransformerLoad, -1, 0))
            return stop("transformer load");
        }
        stage_loras = LoraAdapters();
        auto& model = *owner->model;
        const auto previous_uploads = model.layer_uploads();

        dit::DenoiseInputs in;
        in.range = range;
        in.hyperflow = plan.hyperflow;
        PreviewDecoder preview(options,live,plan.sampling_frames/24.0);
        if (!refine && options.on_preview && !options.preview_vae_path.empty())
          in.preview = [&](int step, const std::vector<float>& clean) { preview(step,clean); };
        in.pin_target_video = refine;
        if (!refine) in.sampling_effect = sampling_effect;
        in.scale_initial_noise = !refine && plan.pi_h3_steps != 0;
        in.inpaint = inpaint.get();
        in.continuation = continuation_constraint.get();
        in.keyframe_rows = int(request.remake_pins.size()) * live.rows_per_frame();
        in.keyframe_until = request.remake_keyframe_until;
        in.layout = &live;
        in.position_ids = &pos;
        in.indices = &idx;
        in.video_timesteps = &video_sched.timesteps();
        in.audio_timesteps = &audio_sched.timesteps();
        in.video_scheduler = &video_sched;
        in.audio_scheduler = &audio_sched;
        in.seed = request.seed;
        if (!condition_video_rows.empty())
          in.condition_video_rows = &condition_video_rows;
        if (!condition_audio_rows.empty())
          in.condition_audio_rows = &condition_audio_rows;
        if (refine || range.begin || !options.init_latents_path.empty()) {
          in.init_video_rows = &init_video;
          in.init_audio_rows = &init_audio;
        }
        if (request.continuation_source_noise > 0 || (!request.regenerate.mode.empty() && !init_video.empty()))
          in.init_video_rows = &init_video;
        if (plan.conditioning.pin_target_audio) {
          in.init_audio_rows = &init_audio;
          in.pin_target_audio = true;
        }
        if (!refine) in.cache.threshold = request.cache_threshold;
        if (!refine) in.motion_cache = request.motion_cache;
        in.cache.warmup = request.cache_warmup;
        if (!refine) in.cache.skip_every = request.skip_every;

        // Say something before the first step rather than after it. At the
        // default geometry a step is ~19 s, so a silent half-minute is otherwise the
        // user's first impression and it reads as a hang.
        if (options.verbose) {
          std::printf("denoising   %d steps over %d rows; the first step sets the pace\n",
                      stage_steps, live.total_rows());
          // Said only when it is not the default, so a run that looks like every
          // other run is one, and neither an ab2 run nor a cached one is ever
          // mistaken for a baseline.
          if (video_sched.sampler() == sampler::SamplerKind::kAb2) {
            std::printf("sampler     ab2 (Adams-Bashforth 2; step 1 is Euler)\n");
          }
          if (in.cache.enabled()) {
            if (in.cache.skip_every > 0) {
              std::printf("step cache  fixed interval: every %d-th step evaluated, warmup %d\n",
                          in.cache.skip_every, std::max(dit::kMinWarmup, in.cache.warmup));
            } else {
              std::printf("step cache  threshold %.4g (accumulated relative-L1 of c(t)), warmup %d\n",
                          static_cast<double>(in.cache.threshold),
                          std::max(dit::kMinWarmup, in.cache.warmup));
            }
          }
          std::fflush(stdout);
        }
        if (!begin_denoise())
          return stop("denoising");
        auto out = dit::denoise(model, in, report_step);
        if (options.verbose)
          std::printf("\n");
        if (out.cancelled)
          return stop("denoising");
        const double loop_seconds = seconds_since(loop_start);
        result.seconds_denoise_loop += loop_seconds;
        result.steps_computed += out.steps_computed;
        result.steps_skipped += out.steps_skipped;
        cuda::StepProfiler::instance().report(stdout);
        // Always printed when anything was reused, verbose or not: a run whose
        // skip count is invisible cannot be compared against another one.
        if (out.steps_skipped != 0 || (request.motion_cache.active() && options.verbose)) {
          std::printf("%s  %d of %d evaluations skipped (%d computed), %.1f%%\n",
                      request.motion_cache.active() ? "MotionCache" : "step cache", out.steps_skipped,
                      out.steps_computed + out.steps_skipped, out.steps_computed,
                      100.0 * out.steps_skipped /
                          static_cast<double>(std::max(1, out.steps_computed + out.steps_skipped)));
        }
        // Same rule as above: printed whenever anything was reused, so the two
        // caches are equally visible in a log that is being compared against
        // another log. The span is repeated here because the reuse count means
        // nothing without knowing how many blocks each reuse covered.
        if (model.block_cache_reused() != 0) {
          const dit::BlockSpan span = model.block_cache_span();
          const int spans = model.block_cache_computed() + model.block_cache_reused();
          std::printf("block cache %d of %d spans reused (%d blocks each of %d), %.1f%%\n",
                      model.block_cache_reused(), spans, span.size(), model.num_blocks(),
                      100.0 * model.block_cache_reused() / static_cast<double>(std::max(1, spans)));
        }

        accept_rows(out);
        if (pixel_adapter && !audio_only) pi_pixels.hidden = model.video_hidden_states();
        if (options.verbose || std::getenv("SLOPFAB_PROFILE"))
          std::fprintf(stderr, "H3 weights %s, %zu block uploads, %zu streamed, %zu MiB pinned\n",
                       reuse_weights ? "reused" : "loaded", model.layer_uploads() - previous_uploads,
                       model.offloaded_blocks(), model.offloaded_host_bytes() >> 20);
        if (keep_weights) {
          model.release_sequence();
          // The upscaler uses three FP32 feature volumes in bounded windows.
          // Leave space for its weights and scratch, or for tiled VAE decode.
          const size_t frames = layout.num_latent_frames;
          const size_t window = frames > 32 ? std::min(frames + 10, size_t(52)) : frames;
          const size_t features = 3 * window * layout.latent_height * layout.latent_width * 512 * sizeof(float);
          model.make_room(draft ? (size_t(2) << 30) + features : size_t(5) << 30);
          cached = std::move(owner);
        } else {
          owner.reset();
        }

        // Latent statistics, because a wrong level downstream is ambiguous
        // between "the decoder's gain is off" and "the latents never got
        // denoised". Both VAEs were trained on normalised latents, so a
        // converged sample should land near mean 0, std 1 here; anything far
        // from that says the problem is upstream of the decoder.
        if (options.verbose) {
          auto stats = [](const std::vector<float>& v, const char* name) {
            if (v.empty())
              return;
            double sum = 0.0;
            for (float x : v)
              sum += x;
            const double mean = sum / static_cast<double>(v.size());
            double var = 0.0;
            for (float x : v)
              var += (x - mean) * (x - mean);
            var /= static_cast<double>(v.size());
            std::printf("latents     %-5s mean %+.4f  std %.4f  (expect ~0, ~1)\n", name, mean,
                        std::sqrt(var));
          };
          stats(video_rows, "video");
          stats(audio_rows, "audio");
        }
        result.seconds_denoise += seconds_since(t0);
        if (options.verbose) {
          std::printf("denoised    %d steps in %.1f s (%.2f s/step); +%.1f s load, +%.1f s prepare\n",
                      stage_steps, loop_seconds,
                      loop_seconds / std::max(1, stage_steps),
                      load_seconds, prepare_seconds);
        }
#else
        throw std::logic_error("CUDA inference compiled out after validation");
#endif
      } else {
#if SLOPFAB_WITH_VULKAN
        const Clock::time_point t0 = Clock::now();
        SafeTensors dit_file;
        dit_file.open(transformer_path);
        SafeTensors dit_overlay;
        if (pixel_adapter) {
          dit_overlay = dit::pi_h3_overlay(dit_file, *pixel_adapter);
          dit::AdaLNTable table; table.load(dit_file);
          pi_pixels.code = table.lookup(plan.video_timesteps.back());
        }
        vulkan::Device device = create_vulkan_inference_device(
            options.vulkan_portable_arithmetic, true, options.attention_mode == AttentionMode::kSage2,
            options.attention_mode);
        vulkan::TensorContextOptions context_options;
        context_options.max_batch_operators =
            veda ? 8192 : stage_specs.empty() && !plan.model.compressed_attention ? 2048 : 4096;
        context_options.sage_extra_workspace_bytes = options.vulkan_sage_extra_workspace_bytes;
        vulkan::TensorContext context(device, context_options);
        context.require_h3_attention(options.attention_mode);
        vulkan::ExactH3DenoiseConfig config;
        config.pin_target_video = refine;
        if (!refine) config.sampling_effect = sampling_effect;
        config.range = range;
        config.seed = request.seed;
        config.inpaint = inpaint;
        config.continuation = continuation_constraint;
        config.keyframe_rows = int(request.remake_pins.size()) * live.rows_per_frame();
        config.keyframe_until = request.remake_keyframe_until;
        if (!refine) config.motion_cache = request.motion_cache;
        config.transformer.main.layers = 50;
        if (plan.model.family == "ph3_image")
          config.transformer.main.block.adaln_rank = 16;
        config.transformer.pdd_steps = plan.model.pdd_steps;
        config.transformer.main.block.attention_mode = options.attention_mode;
        config.transformer.main.block.veda = veda;
        config.transformer.main.block.sequence = static_cast<uint32_t>(live.total_rows());
        const auto& checkpoint = pixel_adapter ? dit_overlay : dit_file;
        if (dit::detect_transformer_quantization(checkpoint) ==
            dit::TransformerQuantization::kBFloat16) {
          auto& main = config.transformer.main;
          uint64_t block_bytes = 0;
          for (const char* key : {"attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2"})
            block_bytes += checkpoint.at(std::string("blocks.0.") + key + ".weight").nbytes;
          uint64_t available = device.available_device_local_bytes();
          if (const auto cap = memory::vram_limit())
            available = std::min<uint64_t>(available, cap);
          uint64_t layer_limit = UINT64_MAX;
          if (const char* value = std::getenv("SLOPFAB_LAYER_VRAM_MIB"))
            layer_limit = std::strcmp(value, "0") == 0 ? 0 :
                memory::parse_limit("SLOPFAB_LAYER_VRAM_MIB", value);
          main.resident_bf16_layers = vulkan::bf16_resident_layers(
              available, layer_limit, block_bytes, main.block.sequence, main.layers);
          if (pixel_adapter) {
            main.bf16_mapping = dit_file.retain_mapping();
            main.bf16_mapping_bytes = dit_file.file_size();
          }
          if (options.verbose)
            std::printf("Vulkan BF16 %u resident blocks, %u streamed\n",
                        main.resident_bf16_layers, main.layers - main.resident_bf16_layers);
        }
        const bool conditioned = live.num_condition_video != 0 || live.num_condition_audio != 0;
        config.transformer.main.block.timesteps = conditioned ? 4u : 2u;
        config.transformer.main.block.loras = &stage_loras;
        if (plan.model.compressed_attention)
          config.transformer.main.block.vsa_tiles =
              std::make_shared<dit::VsaTiles>(dit::build_vsa_tiles(live,
                  plan.model.pdd_steps > 1 ? 128 : 64, plan.model.pdd_steps > 1 ? 10 : 5));
        config.transformer.text_rows = static_cast<uint32_t>(live.num_text);
        config.transformer.video_rows =
            static_cast<uint32_t>(live.num_condition_video + live.num_video_rows);
        config.transformer.audio_rows =
            static_cast<uint32_t>(live.num_condition_audio + live.num_audio_rows);
        if (conditioned) {
          config.transformer.video_output_rows = static_cast<uint32_t>(live.num_video_rows);
          config.transformer.audio_output_rows = static_cast<uint32_t>(live.num_audio_rows);
          config.transformer.video_output_start = static_cast<uint32_t>(live.video_start());
          config.transformer.audio_output_start = static_cast<uint32_t>(live.audio_start());
        }
        config.pin_target_audio = plan.conditioning.pin_target_audio;
        config.layout = live;
        config.indices = idx;
        config.position_ids = pos;
        config.attention_band = options.attention_band;
        vulkan::ExactH3Denoiser model = vulkan::ExactH3Denoiser::create(context, config);
        model.load(checkpoint);
        stage_loras = LoraAdapters();
        const double load_seconds = seconds_since(t0);
        result.seconds_transformer_load += load_seconds;

        std::vector<float> initial_video;
        std::vector<float> initial_audio;
        if (refine || range.begin || !options.init_latents_path.empty()) {
          initial_video = init_video;
          initial_audio = init_audio;
        } else {
          const std::vector<float> noise = sampler::video_noise(
              request.seed, live.num_latent_frames, live.latent_height, live.latent_width);
          initial_video.resize(static_cast<size_t>(live.num_video_rows) * 96);
          dit::patchify_video(noise.data(), live, initial_video.data());
          if (live.num_audio_latents > 0) {
            initial_audio = sampler::audio_noise(request.seed, live.num_audio_latents);
          }
        }
        if (plan.conditioning.pin_target_audio)
          initial_audio = init_audio;
        if (request.continuation_source_noise > 0 || (!request.regenerate.mode.empty() && !init_video.empty()))
          initial_video = init_video;
        if (plan.model.pdd_steps > 1 || plan.pi_h3_steps) {
          if (init_video.empty())
            for (auto& v : initial_video) v *= plan.video_sigmas.front();
          if (init_audio.empty())
            for (auto& v : initial_audio) v *= plan.audio_sigmas.front();
        }
        if (conditioned) {
          if (condition_video_rows.size() != static_cast<size_t>(live.num_condition_video) * 96u ||
              condition_audio_rows.size() != static_cast<size_t>(live.num_condition_audio) * 32u) {
            throw std::runtime_error(
                "Vulkan Ref2VA: condition row payload does not match packed layout");
          }
          initial_video.insert(initial_video.begin(), condition_video_rows.begin(),
                               condition_video_rows.end());
          initial_audio.insert(initial_audio.begin(), condition_audio_rows.begin(),
                               condition_audio_rows.end());
        }
        const Clock::time_point t_prep = Clock::now();
        model.prepare(prompt.data.data(), prompt.data.size(), initial_video.data(),
                      initial_video.size(), initial_audio.data(), initial_audio.size());
        const double prepare_seconds = seconds_since(t_prep);
        result.seconds_prepare += prepare_seconds;
        if (options.verbose) {
          std::printf(
              "transformer Vulkan %.2f GiB persistent, %.2f GiB peak, %d packed rows, loaded in %.2f s\n",
              static_cast<double>(model.persistent_bytes()) / (1024.0 * 1024.0 * 1024.0),
              static_cast<double>(model.peak_device_bytes()) / (1024.0 * 1024.0 * 1024.0),
              live.total_rows(), load_seconds);
        }

        if (!begin_denoise())
          return stop("denoising");
        PreviewDecoder preview(options,live,plan.sampling_frames/24.0);
        std::function<void(int,const std::vector<float>&)> preview_hook;
        if (!refine && options.on_preview && !options.preview_vae_path.empty())
          preview_hook = [&](int step, const std::vector<float>& clean) { preview(step,clean); };
        auto out = model.run(video_sched, audio_sched, report_step, {}, nullptr, preview_hook);
        if (options.verbose)
          std::printf("\n");
        if (out.cancelled)
          return stop("denoising");
        const double loop_seconds = seconds_since(loop_start);
        result.seconds_denoise_loop += loop_seconds;
        result.steps_computed += static_cast<int>(out.steps_computed);
        result.steps_skipped += static_cast<int>(out.steps_skipped);
        accept_rows(out);
        if (pixel_adapter && !audio_only) pi_pixels.hidden = model.video_hidden_states();
        model.unload();
        result.seconds_denoise += seconds_since(t0);
        if (options.verbose) {
          std::printf(
              "denoised    %d Vulkan %s steps in %.1f s (%.2f s/step); +%.1f s load, +%.1f s prepare\n",
              stage_steps,
              plan.model.compressed_attention ? "vsa-h3"
                                              : attention_mode_name(options.attention_mode),
              loop_seconds, loop_seconds / std::max(1, stage_steps),
              load_seconds, prepare_seconds);
          if (request.motion_cache.active())
            std::printf("MotionCache: reused %d/%d model calls (%d computed)\n", result.steps_skipped,
                        result.steps_skipped + result.steps_computed, result.steps_computed);
        }
#else
        throw std::logic_error("Vulkan inference compiled out after validation");
#endif
      }

      if (draft) {
        const auto start = Clock::now();
        const float sigma = plan.video_sigmas[split.step];
        if (options.verbose)
          std::printf("split       %dx%d -> %dx%d at video sigma %.7g, carrying audio\n",
                      live.latent_width * 16, live.latent_height * 16, plan.canvas_width,
                      plan.canvas_height, sigma);
        LatentUpscaleOptions resize;
        resize.target_width = plan.canvas_width;
        resize.target_height = plan.canvas_height;
        std::vector<float> clean(video_rows.size());
        dit::unpatchify_video(video_rows.data(), live, clean.data());
        try {
          clean = upscale_latents(clean, live.num_latent_frames, live.latent_height,
                                  live.latent_width, split.upscaler_path, options.inference_backend,
                                  resize, [&](int done, int total) {
                                    return notify(RunStage::kUpscaling, done, total);
                                  });
        } catch (const UpscaleCancelled&) {
          return stop("split latent upscaling");
        }
        init_video = split_video_rows(std::move(clean), layout, request.seed, split.step, sigma);
        init_audio = std::move(audio_rows);
        result.seconds_denoise += seconds_since(start);
      }
    }
  } else if (!options.init_latents_path.empty()) {
    // Decode a latent that already exists. The whole back half — unpatchify,
    // both VAEs, the colour transform, the muxer — is the same code the
    // denoising path uses, which is the reason this is a flag on `generate`
    // rather than a second decoder that could drift from it.
    video_rows = std::move(init_video);
    audio_rows = std::move(init_audio);
  } else {
    // Seeded noise in exactly the shapes the denoiser would have produced, so
    // nothing downstream can tell the difference.
    const Clock::time_point t0 = Clock::now();
    const std::vector<float> video_latents = sampler::video_noise(
        request.seed, layout.num_latent_frames, layout.latent_height, layout.latent_width);
    video_rows.resize(static_cast<size_t>(layout.num_video_rows) * 96);
    dit::patchify_video(video_latents.data(), layout, video_rows.data());
    if (layout.num_audio_latents > 0) {
      audio_rows = sampler::audio_noise(request.seed, layout.num_audio_latents);
    }
    result.seconds_denoise = seconds_since(t0);
  }

  if (plan.conditioning.pin_target_audio) {
    if (audio_rows.size() != init_audio.size() ||
        std::memcmp(audio_rows.data(), init_audio.data(), audio_rows.size() * sizeof(float)) != 0)
      throw std::logic_error("pinned target audio changed during denoising");
    if (options.verbose)
      std::printf("audio       pinned target rows unchanged through denoising\n");
  }

  // The denoiser's output, before either VAE. Written from both branches on
  // purpose: `--synthetic-latents` then dumps seeded noise, which is the
  // control that says the dump itself is deterministic.
  if (!options.dump_latents_path.empty()) {
    write_safetensors(options.dump_latents_path,
                      {{"video_rows", {layout.num_video_rows, 96}, video_rows},
                       {"audio_rows", {layout.num_audio_rows, 32}, audio_rows}});
    if (options.verbose) {
      std::printf("wrote       %s (denoiser output, fp32)\n", options.dump_latents_path.c_str());
    }
  }

  // Preserve normalized sampler output, join in latent space, then decode the
  // cumulative stream so the VAE sees context on both sides of the join.
  auto completed = std::make_shared<LatentClip>();
  // The image transformer samples four internal audio rows; delivery has no audio.
  if (plan.model.family == "ph3_image") audio_rows.clear();
  if (request.end_anchor_latents) {
    *completed = join_latent_end_anchor(*request.end_anchor_latents, request.continuation.get(),
                                       plan.latent_end_anchor, video_rows, audio_rows);
    video_rows.clear();
    audio_rows.clear();
  } else if (request.bridge) {
    *completed = join_bridge(*request.bridge, plan.bridge, video_rows, audio_rows);
    video_rows.clear();
    audio_rows.clear();
  } else if (request.continuation) {
    *completed =
        join_continuation(*request.continuation, plan.continuation, video_rows, audio_rows);
    video_rows.clear();
    audio_rows.clear();
  } else {
    completed->width = plan.canvas_width;
    completed->height = plan.canvas_height;
    completed->frames = plan.aligned_frames;
    completed->video_rows = std::move(video_rows);
    completed->audio_rows = std::move(audio_rows);
  }
  completed->geometry = plan.geometry;
  completed->sampled = options.source == LatentSource::kDenoise;
  completed->transformer = request.transformer_path;
  completed->video_vae = request.video_vae_path;
  completed->audio_vae = request.audio_vae_path;
  completed->validate();
  layout = completed->layout();
  if (options.lcs.tone_after_denoise) {
    SamplingStep tone;
    tone.frames = layout.num_latent_frames;
    tone.height = layout.latent_height;
    tone.width = layout.latent_width;
    tone.row_width = 96;
    tone.count = completed->video_rows.size();
    tone.denoised = completed->video_rows.data();
    apply_lcs_output_tone(options.lcs_data, options.lcs, options.lcs_mask, tone,
                          request.continuation ? request.continuation->layout().num_latent_frames : 0);
  }
  if (options.lcs.color_stability != 0 || options.lcs.edge_stability != 0) {
    SamplingStep clean;
    clean.frames = layout.num_latent_frames;
    clean.height = layout.latent_height;
    clean.width = layout.latent_width;
    clean.row_width = 96;
    clean.count = completed->video_rows.size();
    clean.denoised = completed->video_rows.data();
    const int preserved = request.continuation ?
        request.continuation->layout().num_latent_frames - plan.continuation.overlap_video_latents +
            plan.continuation.held_video_latents : 0;
    apply_lcs_output_stability(options.lcs_data, options.lcs, options.lcs_mask, clean, preserved);
  }
  if (!options.save_latents_path.empty()) {
    completed->save(options.save_latents_path);
    result.outputs.push_back(options.save_latents_path);
    if (options.verbose)
      std::printf("saved       %s (%d frames, normalized fp32 AV latents)\n",
                  options.save_latents_path.c_str(), completed->frames);
  }
  if (options.on_latents)
    options.on_latents(completed, options.hook_userdata);

  vae_prefetch.join();
  auto delivered = decode_and_deliver(request, options, completed, std::move(result),
                                      pi_pixels.adapter ? &pi_pixels : nullptr);
#if SLOPFAB_WITH_CUDA
  if (delivered.ok && !delivered.cancelled)
    reuse.transformer = std::move(cached);
#endif
  return delivered;
}

} // namespace slopfab
