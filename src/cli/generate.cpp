#include "../generation/audio_only.h"
#include "upscale_options.h"
#include "projects.h"
#include "slopfab/model_profile.h"
#include "slopfab/ph3_image.h"
// slopfab - MiniMax H3 video generation in C++/CUDA.

#include <algorithm>
#include <cctype>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <exception>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

// Included directly rather than picked up from slopfab/generate.h, which is
// behind the CUDA guard below: the flag parsing that names an attention mode
// is not, so a build with SLOPFAB_ENABLE_CUDA=OFF could not see this type at
// all. It is a core header and costs a CPU-only build nothing.
#include "slopfab/attention_mode.h"
#include "slopfab/dtype.h"
#include "slopfab/json.h"
#include "slopfab/dit/checkpoint.h"
#include "slopfab/dit/step_cache.h"
#include "slopfab/pipeline.h"
#include "slopfab/generate.h"
#include "slopfab/safetensors.h"
#include "slopfab/safetensors_write.h"
#include "slopfab/sampler/scheduler.h"
#include "slopfab/tensor_convert.h"
#include "slopfab/text/tokenizer.h"
#include "reference_decode.h"

#include "slopfab/video/y4m.h"
#include "slopfab/video/y4m_compare.h"

#if SLOPFAB_WITH_VULKAN
#include "slopfab/vulkan/runtime.h"
#include "slopfab/vulkan/yuv_converter.h"
#endif

#if defined(_WIN32)
#define NOMINMAX
#include <windows.h>
#endif

#if SLOPFAB_WITH_CUDA
#include <chrono>

#include "slopfab/cuda/device.h"
#include "slopfab/cuda/cublas_dispatch.h"
#include "slopfab/cuda/deterministic_attention.cuh"
#include "slopfab/cuda/profile.h"
#include "slopfab/dit/transformer.h"
#include "slopfab/generate.h"
#include "slopfab/vae/vit_decoder.h"
#endif

#include "commands.h"
#include "agent.h"

namespace slopfab::cli {
int cmd_generate(int argc, char** argv, const char* executable) {
  if (wants_help(argc, argv))
    return print_command_help(*find_command("generate"));

  slopfab::GenerateRequest req;
  std::vector<std::pair<std::string, bool>> reference_files;
  std::string driving_audio;
  req.num_frames = 124;
  // Step defaults are resolved from the model/task recipe.
  req.seed = 0;
#if defined(__linux__)
  bool vulkan_portable_arithmetic = true;
#else
  bool vulkan_portable_arithmetic = false;
#endif
  bool dry_run = false;
  bool synthetic = false;
  std::optional<slopfab::sampler::SamplerKind> sampler_kind;
  std::optional<int> audio_steps;
  float audio_restore = 0.f;
  int audio_refine_steps = 0;
  std::optional<int> audio_refine_downsample;
  std::optional<float> audio_refine_strength;
  std::string dump_latents;
  std::string composition_path;
  std::optional<double> retake_at;
  std::string save_latents;
  std::string continue_from;
  std::string keystone_from;
  bool saw_keystone_settings = false;
  std::string end_anchor_from;
  bool saw_end_anchor_context = false;
  std::string bridge_from, bridge_to;
  slopfab::LatentBridge bridge;
  bool saw_bridge_settings = false;
  bool saw_overlap = false;
  std::string prompt_file, abc_file;
  bool saw_prompt = false;
  size_t refmod_slot_begin = 0;
  bool saw_refmod = false;
  int attn_band = 0;
  bool reference_cache = false;
  slopfab::AttentionMode attention_mode = slopfab::AttentionMode::kSage2;
  bool saw_attention = false;
  bool saw_frames = false;
  bool saw_image_guidance = false;
  uint64_t vulkan_sage_workspace_mib = 64;
  slopfab::SolSchedule sol_schedule;
  slopfab::dit::VedaOptions veda;
  std::string init_latents;
  std::string prompt_embedding;
  std::string lcs_path, lcs_settings;
  int bench_load = 0;
  bool saw_aspect = false;
  bool saw_resolution = false;
  bool saw_out = false;
  std::string edit_image;
  std::string edit_mask;
  bool saw_edit_box = false;
  bool saw_edit_option = false;
  bool saw_outpaint = false, saw_outpaint_option = false, saw_langevin = false;
  int outpaint_left = 0, outpaint_top = 0, outpaint_right = 0, outpaint_bottom = 0;
  bool saw_seed = false, randomize_seed = false;
  int count = 1;
#if !SLOPFAB_WITH_CUDA && SLOPFAB_WITH_VULKAN
  std::string inference_backend = "vulkan";
#else
  std::string inference_backend = "cuda";
#endif
  std::string output_accelerator = "cpu";
  UpscaleArguments upscaling;
  std::string latent_upscale_model;
  LatentUpscaleOptions latent_upscale;

  auto integer = [](const char* text) {
    size_t end = 0;
    std::string value(text);
    int n = std::stoi(value, &end);
    if (end != value.size())
      throw std::invalid_argument("invalid integer: " + value);
    return n;
  };
  for (int i = 0; i < argc; ++i) {
    const std::string_view arg = argv[i];
    auto next = [&](const char* what) -> const char* {
      if (i + 1 >= argc) {
        throw std::runtime_error(std::string("generate: ") + what + " needs a value");
      }
      return argv[++i];
    };
    if (arg == "--audio-restore") {
      const std::string value = next("--audio-restore");
      size_t used = 0;
      audio_restore = std::stof(value, &used);
      if (used != value.size() || !(audio_restore >= 0 && audio_restore <= 1))
        throw std::invalid_argument("--audio-restore expects a mix in [0,1]");
      continue;
    }
    if (arg == "--audio-refine-transformer") {
      req.audio_refine_transformer_path = next("--audio-refine-transformer");
      if (req.audio_refine_transformer_path.empty())
        throw std::invalid_argument("--audio-refine-transformer requires a checkpoint path");
      continue;
    }
    if (arg == "--audio-refine-steps") {
      const std::string value = next("--audio-refine-steps");
      size_t used = 0;
      audio_refine_steps = std::stoi(value, &used);
      if (used != value.size() || audio_refine_steps < 1 || audio_refine_steps > 64)
        throw std::invalid_argument("--audio-refine-steps expects an integer in [1,64]");
      continue;
    }
    if (arg == "--audio-refine-downsample") {
      const std::string value = next("--audio-refine-downsample");
      size_t used = 0;
      audio_refine_downsample = std::stoi(value, &used);
      if (used != value.size() || *audio_refine_downsample < 1)
        throw std::invalid_argument("--audio-refine-downsample expects a positive integer");
      continue;
    }
    if (arg == "--audio-refine-strength") {
      const std::string value = next("--audio-refine-strength");
      size_t used = 0;
      audio_refine_strength = std::stof(value, &used);
      if (used != value.size())
        throw std::invalid_argument("invalid --audio-refine-strength");
      continue;
    }
    if (arg == "--latent-upscale") {
      if (latent_upscale_model.empty())
        latent_upscale_model = kDefaultLatentUpscaleModel;
    } else if (arg == "--latent-upscale-model") {
      latent_upscale_model = next("--latent-upscale-model");
      if (latent_upscale_model.empty())
        throw std::invalid_argument("latent upscale needs a model path");
    } else if (arg == "--latent-upscale-scale") {
      const std::string value = next("--latent-upscale-scale");
      size_t used = 0;
      latent_upscale.scale = std::stof(value, &used);
      if (used != value.size())
        throw std::invalid_argument("invalid latent upscale scale");
      if (latent_upscale_model.empty())
        latent_upscale_model = kDefaultLatentUpscaleModel;
    } else if (arg == "--latent-upscale-no-chunking") {
      latent_upscale.temporal_chunking = false;
      if (latent_upscale_model.empty())
        latent_upscale_model = kDefaultLatentUpscaleModel;
    } else if (arg == "--outpaint") {
      std::string margins = next("--outpaint");
      std::replace(margins.begin(), margins.end(), ',', ' ');
      std::istringstream in(margins);
      if (!(in >> outpaint_left >> outpaint_top >> outpaint_right >> outpaint_bottom) ||
          !(in >> std::ws).eof())
        throw std::invalid_argument("--outpaint expects left,top,right,bottom pixel margins");
      saw_outpaint = true;
    } else if (arg == "--outpaint-blend") {
      req.image_edit.blend_overlap = integer(next("--outpaint-blend"));
      saw_outpaint_option = true;
    } else if (arg == "--outpaint-langevin-steps") {
      req.image_edit.langevin_steps = integer(next("--outpaint-langevin-steps"));
      saw_outpaint_option = saw_langevin = true;
    } else if (arg == "--edit-image") {
      edit_image = next("--edit-image");
    } else if (arg == "--edit-mask") {
      edit_mask = next("--edit-mask");
      if (edit_mask.empty())
        throw std::invalid_argument("--edit-mask requires a grayscale image file");
    } else if (arg == "--edit-box") {
      std::string box = next("--edit-box");
      std::replace(box.begin(), box.end(), ',', ' ');
      std::istringstream in(box);
      auto& e = req.image_edit;
      if (!(in >> e.x >> e.y >> e.width >> e.height) || !(in >> std::ws).eof())
        throw std::invalid_argument("--edit-box expects x,y,width,height integers");
      saw_edit_box = true;
    } else if (arg == "--snapback" || arg == "--no-snapback") {
      req.image_snapback = arg == "--snapback";
    } else if (arg == "--edit-strength") {
      const std::string value = next("--edit-strength");
      size_t used = 0;
      req.image_edit.strength = std::stof(value, &used);
      if (used != value.size())
        throw std::invalid_argument("--edit-strength expects a number in (0,1]");
      saw_edit_option = true;
    } else if (arg == "--edit-feather") {
      const std::string value = next("--edit-feather");
      size_t used = 0;
      req.image_edit.feather = std::stoi(value, &used);
      if (used != value.size())
        throw std::invalid_argument("--edit-feather expects a nonnegative integer");
      saw_edit_option = true;
    } else if (arg == "--model") {
      resolve_model_alias(req, next("--model"));
    } else if (arg == "--composition") {
      if (req.music_composition)
        throw std::invalid_argument("provide only one --composition");
      composition_path = next("--composition");
      req.music_composition = slopfab::load_music_composition(composition_path);
    } else if (arg == "--at") {
      if (retake_at)
        throw std::invalid_argument("provide only one --at");
      const std::string value = next("--at");
      size_t used = 0;
      retake_at = std::stod(value, &used);
      if (used != value.size())
        throw std::invalid_argument("--at expects seconds");
    } else if (arg == "--music-settings") {
      req.music = slopfab::parse_music_settings(next("--music-settings"));
    } else if (arg == "--lyrics") {
      req.music.lyrics = next("--lyrics");
    } else if (arg == "--music-duration") {
      const std::string value = next("--music-duration");
      size_t used = 0;
      req.music.duration = std::stod(value, &used);
      if (used != value.size())
        throw std::invalid_argument("--music-duration expects seconds");
    } else if (arg == "--abc-file") {
      abc_file = next("--abc-file");
    } else if (arg == "--music-planning") {
      req.music.planning = next("--music-planning");
    } else if (arg == "--negative-prompt") {
      saw_image_guidance = true;
      req.negative_prompt = next("--negative-prompt");
    } else if (arg == "--guidance") {
      saw_image_guidance = true;
      const std::string value = next("--guidance");
      size_t used = 0;
      req.guidance_scale = std::stof(value, &used);
      req.guidance_scale_set = true;
      if (used != value.size())
        throw std::invalid_argument("--guidance expects a finite nonnegative number");
    } else if (arg == "--uncond-skip-layers") {
      saw_image_guidance = true;
      req.uncond_skip_layers.clear();
      const std::string value = next("--uncond-skip-layers");
      if (value.empty() || value.back() == ',')
        throw std::invalid_argument("--uncond-skip-layers expects layer indices or none");
      if (value != "none") {
        std::istringstream list(value);
        std::string entry;
        while (std::getline(list, entry, ',')) {
          size_t used = 0;
          const int layer = std::stoi(entry, &used);
          if (used != entry.size())
            throw std::invalid_argument("--uncond-skip-layers expects layer indices or none");
          req.uncond_skip_layers.push_back(layer);
        }
      }
    } else if (arg == "--prompt") {
      req.prompt = next("--prompt");
      saw_prompt = true;
    } else if (arg == "--prompt-file") {
      prompt_file = next("--prompt-file");
    } else if (arg == "--out") {
      req.out_path = next("--out");
      saw_out = true;
    } else if (arg == "--frames") {
      saw_frames = true;
      req.num_frames = integer(next("--frames"));
    } else if (arg == "--steps") {
      req.num_inference_steps = integer(next("--steps"));
    } else if (arg == "--split-step") {
      req.split.step = integer(next("--split-step"));
      if (req.split.step < 1)
        throw std::invalid_argument("--split-step expects a positive video update count");
    } else if (arg == "--split-transformer") {
      req.split.transformer_path = next("--split-transformer");
      if (req.split.transformer_path.empty())
        throw std::invalid_argument("--split-transformer requires a checkpoint path");
    } else if (arg == "--split-upscaler") {
      req.split.upscaler_path = next("--split-upscaler");
    } else if (arg == "--split-lora") {
      req.split.loras.push_back({next("--split-lora"), 1.f});
    } else if (arg == "--audio-steps") {
      const std::string value = next("--audio-steps");
      size_t used = 0;
      const int parsed = std::stoi(value, &used);
      if (used != value.size() || parsed < 1 || parsed > 1000000)
        throw std::invalid_argument("--audio-steps expects an integer in [1,1000000]");
      audio_steps = parsed;
    } else if (arg == "--seed") {
      const std::string value = next("--seed");
      randomize_seed = value == "-1";
      if (randomize_seed)
        saw_seed = false;
      else {
        if (value.empty() || value.find_first_not_of("0123456789") != std::string::npos)
          throw std::invalid_argument("--seed requires an unsigned decimal integer or -1");
        size_t used = 0;
        req.seed = std::stoull(value, &used);
        saw_seed = true;
      }
    } else if (arg == "--count") {
      count = integer(next("--count"));
    } else if (arg == "--sampler") {
      const std::string v = next("--sampler");
      if (v == "euler") {
        sampler_kind = slopfab::sampler::SamplerKind::kEuler;
      } else if (v == "ab2") {
        sampler_kind = slopfab::sampler::SamplerKind::kAb2;
      } else if (v == "renoise") {
        sampler_kind = slopfab::sampler::SamplerKind::kRenoise;
      } else if (v == "er_sde") {
        sampler_kind = slopfab::sampler::SamplerKind::kErSde;
      } else {
        cli_fail(2, "slopfab: --sampler wants euler, ab2, renoise or er_sde, got '%s'\n",
                 v.c_str());
      }
    } else if (arg == "--aspect") {
      const std::string v = next("--aspect");
      const size_t colon = v.find(':');
      if (colon == std::string::npos) {
        cli_fail(2, "slopfab: --aspect wants W:H, e.g. 16:9\n");
      }
      req.aspect_w = integer(v.substr(0, colon).c_str());
      req.aspect_h = integer(v.substr(colon + 1).c_str());
      req.canvas_width = 0;
      req.canvas_height = 0;
      saw_aspect = true;
    } else if (arg == "--resolution" || arg == "--split-resolution") {
      const bool draft = arg == "--split-resolution";
      const std::string v = next(argv[i]);
      const size_t x = v.find_first_of("xX");
      if (x == std::string::npos)
        throw std::invalid_argument(std::string(arg) + " wants WxH, e.g. 1344x768");
      int& width = draft ? req.split.width : req.canvas_width;
      int& height = draft ? req.split.height : req.canvas_height;
      width = integer(v.substr(0, x).c_str());
      height = integer(v.substr(x + 1).c_str());
      if (width <= 0 || height <= 0)
        throw std::invalid_argument(std::string(arg) + " wants two positive numbers, got " + v);
      if (!draft) saw_resolution = true;
    } else if (arg == "--transformer") {
      req.transformer_path = next("--transformer");
    } else if (arg == "--text-encoder") {
      req.text_encoder_path = next("--text-encoder");
    } else if (arg == "--clip-projection") {
      req.clip_projection_path = next("--clip-projection");
    } else if (arg == "--tokenizer") {
      req.tokenizer_path = next("--tokenizer");
    } else if (arg == "--vae") {
      req.video_vae_path = next("--vae");
    } else if (arg == "--video-decoder") {
      req.video_decoder_path = next("--video-decoder");
    } else if (arg == "--audio-vae") {
      req.audio_vae_path = next("--audio-vae");
    } else if (arg == "--refmod") {
      auto bundle = slopfab::RefModBundle::load(next("--refmod"));
      refmod_slot_begin = req.refmods.size();
      saw_refmod = true;
      for (auto& mod : bundle.members)
        req.refmods.push_back({std::move(mod), 1.0f, 1});
    } else if (arg == "--refmod-strength" || arg == "--refmod-copies") {
      if (!saw_refmod)
        throw std::runtime_error(std::string(arg) + " must follow --refmod");
      const std::string value =
          next(arg == "--refmod-strength" ? "--refmod-strength" : "--refmod-copies");
      size_t consumed = 0;
      if (arg == "--refmod-strength") {
        const float strength = std::stof(value, &consumed);
        for (size_t index = refmod_slot_begin; index < req.refmods.size(); ++index)
          req.refmods[index].strength = strength;
      } else {
        const int copies = std::stoi(value, &consumed);
        for (size_t index = refmod_slot_begin; index < req.refmods.size(); ++index)
          req.refmods[index].copies = copies;
      }
      if (consumed != value.size())
        throw std::runtime_error("invalid refmod numeric value: " + value);
      slopfab::validate_refmods(req.refmods);
    } else if (arg == "--reference-image") {
      req.reference_image_paths.emplace_back(next("--reference-image"));
    } else if (arg == "--first-frame" || arg == "--start-anchor") {
      req.start_anchor_path = next("--first-frame");
      if (req.start_anchor_path.empty())
        throw std::invalid_argument(std::string(arg) + " requires an image path");
    } else if (arg == "--end-anchor" || arg == "--last-frame") {
      req.end_anchor_path = next("--last-frame");
      if (req.end_anchor_path.empty())
        throw std::invalid_argument(std::string(arg) + " requires an image path");
    } else if (arg == "--reference-video" || arg == "--reference-audio") {
      const bool is_video = arg == "--reference-video";
      reference_files.emplace_back(next(is_video ? "--reference-video" : "--reference-audio"),
                                   is_video);
    } else if (arg == "--driving-audio") {
      if (!driving_audio.empty())
        throw std::invalid_argument("--driving-audio may only be supplied once");
      driving_audio = next("--driving-audio");
      if (driving_audio.empty() || driving_audio.rfind("--", 0) == 0)
        throw std::invalid_argument("--driving-audio requires a WAV path");
    } else if (arg == "--raw") {
      req.raw_output = true;
    } else if (arg == "--vulkan-arithmetic") {
      const std::string value = next("--vulkan-arithmetic");
      if (value != "portable" && value != "exact")
        throw std::invalid_argument("--vulkan-arithmetic requires portable or exact");
      vulkan_portable_arithmetic = value == "portable";
    } else if (arg == "--inference-backend") {
      inference_backend = next("--inference-backend");
      if (inference_backend != "cuda" && inference_backend != "vulkan") {
        cli_fail(2, "slopfab: --inference-backend wants cuda or vulkan, got '%s'\n",
                 inference_backend.c_str());
      }
    } else if (arg == "--output-accelerator") {
      output_accelerator = next("--output-accelerator");
      if (output_accelerator != "cpu" && output_accelerator != "vulkan") {
        cli_fail(2, "slopfab: --output-accelerator wants cpu or vulkan, got '%s'\n",
                 output_accelerator.c_str());
      }
    } else if (arg == "--motion-cache") {
      req.motion_cache.enabled = true;
    } else if (arg == "--motion-cache-verbose") {
      req.motion_cache.verbose = true;
    } else if (arg == "--motion-cache-threshold" || arg == "--motion-cache-strength" ||
               arg == "--motion-cache-start" || arg == "--motion-cache-end") {
      const char* value = next(arg.data());
      char* end = nullptr;
      const float parsed = std::strtof(value, &end);
      if (end == value || *end != '\0')
        throw std::runtime_error(std::string(arg) + " requires a number");
      if (arg == "--motion-cache-threshold")
        req.motion_cache.reuse_threshold = parsed;
      else if (arg == "--motion-cache-strength")
        req.motion_cache.motion_strength = parsed;
      else if (arg == "--motion-cache-start")
        req.motion_cache.start_percent = parsed;
      else
        req.motion_cache.end_percent = parsed;
    } else if (arg == "--motion-cache-warmup" || arg == "--motion-cache-max-skips" ||
               arg == "--motion-cache-subsample") {
      const char* value = next(arg.data());
      char* end = nullptr;
      const long parsed = std::strtol(value, &end, 10);
      if (end == value || *end != '\0' || parsed < 0 || parsed > 32)
        throw std::runtime_error(std::string(arg) + " requires a small positive integer");
      if (arg == "--motion-cache-warmup")
        req.motion_cache.warmup_steps = static_cast<int>(parsed);
      else if (arg == "--motion-cache-max-skips")
        req.motion_cache.max_consecutive_skips = static_cast<int>(parsed);
      else
        req.motion_cache.subsample_factor = static_cast<int>(parsed);
    } else if (arg == "--cache-threshold") {
      req.cache_threshold = static_cast<float>(std::strtod(next("--cache-threshold"), nullptr));
    } else if (arg == "--cache-warmup") {
      req.cache_warmup = integer(next("--cache-warmup"));
    } else if (arg == "--skip-every") {
      req.skip_every = integer(next("--skip-every"));
    } else if (arg == "--block-cache-span") {
      req.block_cache_span = integer(next("--block-cache-span"));
    } else if (arg == "--block-cache-start") {
      req.block_cache_start = integer(next("--block-cache-start"));
    } else if (arg == "--block-cache-interval") {
      req.block_cache_interval = integer(next("--block-cache-interval"));
    } else if (arg == "--block-cache-warmup") {
      req.block_cache_warmup = integer(next("--block-cache-warmup"));
    } else if (arg == "--dry-run") {
      dry_run = true;
    } else if (arg == "--synthetic-latents") {
      synthetic = true;
    } else if (upscaling.parse(argc, argv, i)) {
    } else if (arg == "--dump-latents") {
      dump_latents = next("--dump-latents");
    } else if (arg == "--save-latents") {
      save_latents = next("--save-latents");
      if (save_latents.empty())
        throw std::runtime_error("--save-latents needs a nonempty path");
    } else if (arg == "--continue-from") {
      continue_from = next("--continue-from");
      if (continue_from.empty())
        throw std::runtime_error("--continue-from needs a nonempty path");
    } else if (arg == "--keystone-from") {
      keystone_from = next("--keystone-from");
      if (keystone_from.empty())
        throw std::invalid_argument("--keystone-from requires an archive path");
    } else if (arg == "--context-noise") {
      const std::string value = next("--context-noise");
      size_t used = 0;
      req.context_noise.strength = std::stof(value, &used);
      if (used != value.size())
        throw std::invalid_argument("--context-noise requires a strength in [0,1]");
      req.context_noise.validate();
    } else if (arg == "--context-noise-fade") {
      const std::string value = next("--context-noise-fade");
      if (value != "linear" && value != "ease")
        throw std::invalid_argument("--context-noise-fade requires linear or ease");
      req.context_noise.ease = value == "ease";
    } else if (arg == "--context-noise-include-first") {
      req.context_noise.skip_first = false;
    } else if (arg == "--keystone-front-only") {
      req.keystone.capstone = false;
      saw_keystone_settings = true;
    } else if (arg == "--capstone-lock-after") {
      const std::string value = next("--capstone-lock-after");
      size_t used = 0;
      req.keystone.capstone_lock_after_steps = std::stoi(value, &used);
      if (used != value.size() || req.keystone.capstone_lock_after_steps < 0)
        throw std::invalid_argument(
            "--capstone-lock-after requires a nonnegative video update count");
      saw_keystone_settings = true;
    } else if (arg == "--end-anchor-latents") {
      end_anchor_from = next("--end-anchor-latents");
      if (end_anchor_from.empty())
        throw std::invalid_argument("--end-anchor-latents requires an archive path");
    } else if (arg == "--end-anchor-context") {
      const std::string value = next("--end-anchor-context");
      size_t consumed = 0;
      req.end_anchor_context_frames = std::stoi(value, &consumed);
      if (consumed != value.size())
        throw std::invalid_argument("invalid --end-anchor-context value");
      saw_end_anchor_context = true;
    } else if (arg == "--bridge-from" || arg == "--bridge-to") {
      const std::string value = next(arg.data());
      if (value.empty())
        throw std::invalid_argument("bridge source path must not be empty");
      (arg == "--bridge-from" ? bridge_from : bridge_to) = value;
    } else if (arg == "--bridge-left-margin" || arg == "--bridge-right-margin" ||
               arg == "--bridge-context") {
      const std::string value = next(arg.data());
      size_t consumed = 0;
      const int frames = std::stoi(value, &consumed);
      if (consumed != value.size())
        throw std::invalid_argument("invalid bridge frame count");
      if (arg == "--bridge-left-margin")
        bridge.left_margin_frames = frames;
      else if (arg == "--bridge-right-margin")
        bridge.right_margin_frames = frames;
      else
        bridge.context_frames = frames;
      saw_bridge_settings = true;
    } else if (arg == "--overlap-frames") {
      const std::string value = next("--overlap-frames");
      size_t consumed = 0;
      req.continuation_overlap_frames = std::stoi(value, &consumed);
      if (consumed != value.size())
        throw std::runtime_error("invalid --overlap-frames value");
      saw_overlap = true;
    } else if (arg == "--lock-overlap") {
      req.continuation_lock_overlap = true;
    } else if (arg == "--regenerate-overlap-frames") {
      const std::string value = next("--regenerate-overlap-frames");
      size_t used = 0;
      req.continuation_regenerate_frames = std::stoi(value, &used);
      if (used != value.size() || req.continuation_regenerate_frames < 0 ||
          req.continuation_regenerate_frames % 17)
        throw std::invalid_argument(
            "--regenerate-overlap-frames requires a nonnegative multiple of 17");
    } else if (arg == "--continuation-source-noise") {
      const std::string value = next("--continuation-source-noise");
      size_t used = 0;
      req.continuation_source_noise = std::stof(value, &used);
      if (used != value.size() || !std::isfinite(req.continuation_source_noise) ||
          req.continuation_source_noise <= 0 || req.continuation_source_noise > 1)
        throw std::invalid_argument("--continuation-source-noise requires a value in (0,1]");
    } else if (arg == "--reference-cache") {
      reference_cache = true;
    } else if (arg == "--attn-band") {
      attn_band = integer(next("--attn-band"));
    } else if (arg == "--attention") {
      saw_attention = true;
      const std::string v = next("--attention");
      if (!slopfab::parse_attention_mode(v, &attention_mode)) {
        cli_fail(2,
                 "slopfab: --attention wants none, flash2, sage2, sol, "
                 "sol-experimental, exact, or veda, got '%s'\n",
                 v.c_str());
      }
    } else if (arg == "--veda-predictor") {
      veda.predictor_path = next("--veda-predictor");
    } else if (arg == "--veda-sparsity") {
      veda.generated_sparsity = next("--veda-sparsity");
    } else if (arg == "--vulkan-sage-workspace-mib") {
      const std::string value = next("--vulkan-sage-workspace-mib");
      if (value.empty() || value.size() > 5 ||
          value.find_first_not_of("0123456789") != std::string::npos ||
          (vulkan_sage_workspace_mib = std::strtoull(value.c_str(), nullptr, 10)) > 65536) {
        cli_fail(2, "slopfab: --vulkan-sage-workspace-mib wants an integer from 0 to 65536\n");
      }
    } else if (arg == "--sol-beta") {
      sol_schedule.beta = std::strtof(next("--sol-beta"), nullptr);
    } else if (arg == "--sol-error-k") {
      sol_schedule.error_k = std::strtof(next("--sol-error-k"), nullptr);
    } else if (arg == "--sol-error-v") {
      sol_schedule.error_v = std::strtof(next("--sol-error-v"), nullptr);
    } else if (arg == "--sol-step-start") {
      sol_schedule.step_begin = integer(next("--sol-step-start"));
    } else if (arg == "--sol-step-end") {
      sol_schedule.step_end = integer(next("--sol-step-end"));
    } else if (arg == "--sol-step-every") {
      sol_schedule.step_every = integer(next("--sol-step-every"));
    } else if (arg == "--sol-layer-start") {
      sol_schedule.layer_begin = integer(next("--sol-layer-start"));
    } else if (arg == "--sol-layer-end") {
      sol_schedule.layer_end = integer(next("--sol-layer-end"));
    } else if (arg == "--sol-layer-every") {
      sol_schedule.layer_every = integer(next("--sol-layer-every"));
    } else if (arg == "--init-latents") {
      init_latents = next("--init-latents");
    } else if (arg == "--lora") {
      req.loras.push_back({next("--lora"), 1.0f});
    } else if (arg == "--lora-strength" || arg == "--split-lora-strength") {
      auto& specs = arg == "--lora-strength" ? req.loras : req.split.loras;
      if (specs.empty())
        throw std::runtime_error(std::string(arg) + " must follow " +
                                 (arg == "--lora-strength" ? "--lora" : "--split-lora"));
      const std::string value = next(argv[i]);
      size_t used = 0;
      const float strength = std::stof(value, &used);
      if (used != value.size() || !std::isfinite(strength))
        throw std::runtime_error(std::string(arg) + " requires a finite number");
      specs.back().strength = strength;
    } else if (arg == "--conditioning-settings") {
      const std::string path = next("--conditioning-settings");
      const auto first = path.find_first_not_of(" \t\r\n");
      if (first != std::string::npos && path[first] == '{') {
        req.conditioning = slopfab::parse_conditioning_settings(path);
      } else {
        std::ifstream in(std::filesystem::u8path(path), std::ios::binary);
        if (!in)
          throw std::runtime_error("cannot read conditioning settings: " + path);
        std::ostringstream contents;
        contents << in.rdbuf();
        req.conditioning = slopfab::parse_conditioning_settings(contents.str());
      }
    } else if (arg == "--sampling-settings") {
      const std::string path = next("--sampling-settings");
      std::ifstream in(path, std::ios::binary);
      if (!in)
        throw std::runtime_error("cannot read sampling settings: " + path);
      std::ostringstream contents;
      contents << in.rdbuf();
      req.sampling = slopfab::parse_sampling_settings(contents.str());
    } else if (arg == "--schedule" || arg == "--scheduler") {
      const std::string value = next("--schedule");
      if (value == "default")
        req.schedule = slopfab::sampler::ScheduleKind::kDefault;
      else if (value == "taomate-3step")
        req.schedule = slopfab::sampler::ScheduleKind::kTaoMate3Step;
      else if (value == "dmad-4step")
        req.schedule = slopfab::sampler::ScheduleKind::kDmad4Step;
      else if (value == "beta")
        req.schedule = slopfab::sampler::ScheduleKind::kBeta;
      else
        throw std::runtime_error("--schedule wants default, beta, taomate-3step or dmad-4step");
    } else if (arg == "--mode") {
      req.regenerate.mode = next("--mode");
      (void)regenerate_steps(req.regenerate.mode);
    } else if (arg == "--regenerate-silence") {
      req.regenerate.silence_path = next("--regenerate-silence");
    } else if (arg == "--regenerate-upsampler") {
      req.regenerate.upsampler_path = next("--regenerate-upsampler");
    } else if (arg == "--remake") {
      req.remake_mode = next("--remake");
      if (req.remake_mode != "swap" && req.remake_mode != "edit")
        throw std::invalid_argument("--remake wants swap or edit");
    } else if (arg == "--pin") {
      const std::string value = next("--pin");
      size_t used = 0;
      const int frame = std::stoi(value, &used);
      if (used != value.size() || frame < 0)
        throw std::invalid_argument("--pin wants a nonnegative integer frame index");
      req.remake_pins.push_back(frame);
    } else if (arg == "--keyframe-until") {
      const std::string value = next("--keyframe-until");
      size_t used = 0;
      req.remake_keyframe_until = std::stof(value, &used);
      if (used != value.size() || !std::isfinite(req.remake_keyframe_until) ||
          req.remake_keyframe_until < 0 || req.remake_keyframe_until > 1)
        throw std::invalid_argument("--keyframe-until wants a number in [0,1]");
    } else if (arg == "--preserve-driving-audio") {
      req.preserve_driving_audio = true;
    } else if (arg == "--prompt-embedding") {
      prompt_embedding = next("--prompt-embedding");
    } else if (arg == "--lcs") {
      lcs_path = next("--lcs");
    } else if (arg == "--lcs-settings") {
      lcs_settings = next("--lcs-settings");
    } else if (arg == "--bench-load") {
      bench_load = integer(next("--bench-load"));
    } else {
      cli_fail(2, "slopfab: unrecognised option '%s'\n", argv[i]);
    }
  }

  if (inference_backend == "vulkan") {
    if (!slopfab::attention_mode_supported(slopfab::DeviceBackend::kVulkan, attention_mode)) {
      cli_fail(
          1,
          "slopfab: Vulkan inference requires --attention exact, flash2, sage2 or veda; mode '%s' "
          "will not be remapped and no CUDA fallback was used\n",
          slopfab::attention_mode_name(attention_mode));
    }
  }

  // Both write the same field, so accepting both would mean silently honouring
  // one of them and dropping the other.
  if (saw_prompt && !prompt_file.empty()) {
    cli_fail(2, "slopfab: --prompt and --prompt-file cannot be combined\n");
  }
  if (!prompt_file.empty()) {
    // Read here rather than at run time: the prompt shapes the plan, so
    // `--dry-run` has to see it, and a bad path should fail before any weights
    // are touched. The text is used verbatim apart from a UTF-8 BOM, CRLF line
    // endings and surrounding blank space -- all things an editor adds and no
    // prompt wants in its token stream.
    std::ifstream in(prompt_file, std::ios::binary);
    if (!in) {
      cli_fail(2, "slopfab: cannot read --prompt-file '%s'\n", prompt_file.c_str());
    }
    std::ostringstream contents;
    contents << in.rdbuf();
    std::string text = contents.str();
    if (text.rfind("\xEF\xBB\xBF", 0) == 0)
      text.erase(0, 3);
    text.erase(std::remove(text.begin(), text.end(), '\r'), text.end());
    const size_t first = text.find_first_not_of(" \t\n");
    if (first == std::string::npos) {
      cli_fail(2, "slopfab: --prompt-file '%s' has no prompt in it\n", prompt_file.c_str());
    }
    const size_t last = text.find_last_not_of(" \t\n");
    req.prompt = text.substr(first, last - first + 1);
  }

  if (retake_at)
    req.music.retake_at = retake_at;
  if (req.music_composition) {
    if (agent().requested_duration > 0)
      req.music.extend_to = agent().requested_duration;
    req.prompt = req.music_composition->prompt;
    req.music.lyrics = req.music_composition->lyrics;
    if (!saw_seed && !randomize_seed && !req.music.editing()) {
      req.seed = req.music_composition->seed;
      saw_seed = true;
    }
  }

  // `--synthetic-latents --init-latents <f>` is the decode-an-existing-latent
  // path and needs no prompt; the seeded-noise form still does not either.
  if (!req.music_composition && req.prompt.empty() && req.regenerate.mode.empty() && prompt_embedding.empty() && !dry_run && !synthetic) {
    cli_fail(2, "slopfab: generate needs --prompt \"...\" or --prompt-file <file>\n");
  }
  // Rejected rather than ranked. Silently letting one win would mean a run
  // whose canvas is not the one half the command line asked for, and the two
  // flags are close enough in intent that a user passing both has made a
  // mistake worth telling them about.
  if (saw_aspect && saw_resolution) {
    std::fprintf(stderr,
                 "slopfab: --aspect and --resolution set the same thing; pass one or the other\n");
    return 2;
  }
  if (count <= 0) {
    cli_fail(2, "slopfab: --count must be a positive integer\n");
  }
  if (saw_outpaint_option && !saw_outpaint)
    throw std::invalid_argument("outpaint settings require --outpaint");
  if (!edit_mask.empty() && (edit_image.empty() || saw_edit_box || req.image_edit.feather != 0))
    throw std::invalid_argument("--edit-mask requires --edit-image without edit-box or feather; use gray mask values for soft edges");
  if (saw_outpaint && (edit_image.empty() || !edit_mask.empty() || saw_edit_box || saw_edit_option || saw_aspect))
    throw std::invalid_argument("--outpaint requires --edit-image without edit-box, strength, feather or aspect");
  if (!saw_outpaint && !saw_edit_box && edit_mask.empty() && !edit_image.empty() &&
      slopfab::request_model_family(req) == "h3_image") {
    if (saw_edit_option)
      throw std::invalid_argument("MiniMax-H3-Image prompt edits omit strength and feather; use --edit-box or --edit-mask for masked editing");
    req.reference_image_paths.insert(req.reference_image_paths.begin(), edit_image);
    edit_image.clear();
  }
  if (!edit_image.empty()) {
    if (!saw_edit_box && !saw_outpaint && edit_mask.empty())
      throw std::invalid_argument("--edit-image requires --edit-box x,y,width,height or --edit-mask FILE");
    if (saw_aspect)
      throw std::invalid_argument("image editing inherits source dimensions; omit --aspect");
    const auto source = slopfab::load_reference_image(edit_image);
    if (saw_outpaint) {
      const int blend = req.image_edit.blend_overlap;
      const int langevin = req.image_edit.langevin_steps;
      req.image_edit = slopfab::make_outpaint_edit(source, outpaint_left, outpaint_top,
                                                 outpaint_right, outpaint_bottom);
      req.image_edit.blend_overlap = blend;
      req.image_edit.langevin_steps = !saw_langevin && slopfab::request_model_family(req) == "h3_image"
                                         ? 0 : langevin;
    } else {
      req.image_edit.image = std::make_shared<const slopfab::RGBImage>(source);
      if (!edit_mask.empty()) {
        const auto mask_image = slopfab::load_reference_image(edit_mask);
        if (mask_image.width != source.width || mask_image.height != source.height)
          throw std::invalid_argument("edit mask dimensions must match the source image");
        auto coverage = std::make_shared<std::vector<uint8_t>>(size_t(source.width) * source.height);
        for (size_t p = 0; p < coverage->size(); ++p) {
          const auto* rgb = mask_image.pixels.data() + p * 3;
          if (rgb[0] != rgb[1] || rgb[0] != rgb[2])
            throw std::invalid_argument("edit mask must be grayscale: black preserves, white edits");
          (*coverage)[p] = rgb[0];
        }
        req.image_edit.mask = coverage;
      }
    }
    req.image_edit.validate();
    req.still_image = true;
  } else if (saw_edit_box || saw_edit_option) {
    throw std::invalid_argument("edit settings require --edit-image");
  }
  if (!saw_out)
    req.out_path = timestamped_output_path();
  if (req.image_edit.image) {
    if (!saw_out)
      req.out_path = std::filesystem::path(req.out_path).replace_extension(".png").string();
    if (std::filesystem::path(req.out_path).extension() != ".ppm" &&
        std::filesystem::path(req.out_path).extension() != ".png")
      throw std::invalid_argument("image edits require --out with a .png or .ppm extension");
  }
  if (saw_overlap && continue_from.empty())
    throw std::runtime_error("--overlap-frames requires --continue-from");
  if (!continue_from.empty()) {
    if (synthetic || !init_latents.empty())
      throw std::runtime_error("continuation requires denoising from fresh noise");
    if (saw_aspect && !saw_resolution)
      throw std::runtime_error("continuation inherits its canvas; omit --aspect");
    req.continuation = slopfab::LatentClip::load(continue_from);
  }
  if (saw_end_anchor_context && end_anchor_from.empty())
    throw std::invalid_argument("--end-anchor-context requires --end-anchor-latents");
  if (saw_keystone_settings && keystone_from.empty())
    throw std::invalid_argument("keystone settings require --keystone-from");
  if (!keystone_from.empty())
    req.keystone.source = slopfab::LatentClip::load(keystone_from);
  if (!end_anchor_from.empty()) {
    if (saw_aspect)
      throw std::invalid_argument("latent ending anchor inherits its canvas; omit --aspect");
    req.end_anchor_latents = slopfab::LatentClip::load(end_anchor_from);
  }
  if (!bridge_from.empty() || !bridge_to.empty() || saw_bridge_settings) {
    if (bridge_from.empty() || bridge_to.empty())
      throw std::invalid_argument("latent bridge needs both --bridge-from and --bridge-to");
    if (saw_aspect)
      throw std::invalid_argument("latent bridge inherits its canvas; omit --aspect");
    bridge.left = slopfab::LatentClip::load(bridge_from);
    bridge.right = slopfab::LatentClip::load(bridge_to);
    req.bridge = std::move(bridge);
  }
  if (!driving_audio.empty() &&
      std::count_if(reference_files.begin(), reference_files.end(),
                    [](const auto& file) { return file.second; }) != 1)
    throw std::invalid_argument("--driving-audio requires exactly one --reference-video");
  for (const auto& entry : reference_files) {
    ReferenceMedia media;
    if (entry.second && !driving_audio.empty()) {
      DrivingAudioAttachment attachment;
      media = decode_driving_reference(entry.first, driving_audio, executable, attachment);
      auto absolute = [](const std::string& path) {
        return std::filesystem::absolute(std::filesystem::u8path(path)).lexically_normal().u8string();
      };
      agent().reference_attachments.emplace_back(Object{
          {"video_path", str(absolute(entry.first))}, {"audio_path", str(absolute(driving_audio))},
          {"source_start_seconds", num(0)},
          {"source_end_seconds", num(double(attachment.used_frames) / attachment.sample_rate)},
          {"clip_start_seconds", num(0)}, {"clip_duration_seconds", num(media.duration_seconds())},
          {"sample_rate", num(attachment.sample_rate)}, {"channels", num(attachment.channels)},
          {"source_frames", num(double(attachment.source_frames))},
          {"attached_frames", num(double(attachment.attached_frames))},
          {"trimmed_frames", num(double(attachment.trimmed_frames))},
          {"padded_frames", num(double(attachment.padded_frames))},
          {"duration_policy", str("trim_end_or_pad_silence")}});
    } else {
      media = decode_reference_file(entry.first, entry.second, executable);
    }
    req.reference_media.push_back(std::make_shared<const ReferenceMedia>(std::move(media)));
    slopfab::validate_reference_media(req.reference_image_paths.size(), req.reference_media);
  }
  if (!saw_out && !dump_latents.empty() && (!req.music_composition || req.music.editing()) &&
      slopfab::is_music_family(slopfab::request_model_family(req)))
    req.music_compose_only = true;
  discover_generate_checkpoints(req, executable);
  if (slopfab::is_music_family(slopfab::request_model_family(req))) {
    if (!saw_attention)
      attention_mode = slopfab::AttentionMode::kFlash2;
    if (saw_frames || saw_aspect || saw_resolution)
      throw std::invalid_argument("music uses --music-duration; omit video dimensions and frames");
    if (req.music_compose_only) {
      if (!agent().project.empty())
        throw std::invalid_argument("project music items require a WAV, provide --out or omit --project");
      req.out_path = dump_latents;
    } else if (!saw_out)
      req.out_path = std::filesystem::path(req.out_path).replace_extension(".wav").string();
    if (!req.music_compose_only && std::filesystem::path(req.out_path).extension() != ".wav")
      throw std::invalid_argument("music output requires --out FILE.wav");
  }
  if (slopfab::request_model_family(req) == "ideogram4.6" ||
      slopfab::request_model_family(req) == "moss" ||
      slopfab::request_model_family(req) == "fibo2" ||
      slopfab::request_model_family(req) == "krea2" ||
      slopfab::request_model_family(req) == "ph3_image" ||
      slopfab::request_model_family(req) == "h3_image") {
    if (saw_frames)
      throw std::invalid_argument("This model generates one image; omit --frames");
    if (!saw_attention)
      attention_mode = slopfab::AttentionMode::kFlash2;
    if (saw_aspect)
      throw std::invalid_argument("This model requires --resolution WxH instead of --aspect");
    if (!saw_out)
      req.out_path = std::filesystem::path(req.out_path).replace_extension(".png").string();
    if (std::filesystem::path(req.out_path).extension() != ".ppm" &&
        std::filesystem::path(req.out_path).extension() != ".png")
      throw std::invalid_argument("Image file output requires --out FILE.png or FILE.ppm");
  } else if (saw_image_guidance) {
    throw std::invalid_argument("image guidance options require --model moss");
  }
  const auto family = slopfab::request_model_family(req);
  const bool music = slopfab::is_music_family(family);
  if (!abc_file.empty()) {
    if ((family != "ace_music_v1_flash" && family != "yue2") || req.music_composition)
      throw std::invalid_argument("--abc-file requires ACE Music or YuE2 composition");
    if (!req.music.abc.empty())
      throw std::invalid_argument("choose --abc-file or music settings abc");
    req.music.abc = slopfab::read_music_abc(abc_file);
  }
  if (agent().task == "image")
    req.still_image = true;
  if ((agent().task == "video" && (req.still_image || music)) ||
      (agent().task == "music" && !music) || (agent().task == "image" && music))
    throw CliError("UNSUPPORTED_CAPABILITY", "model does not support the requested task", 4,
                   "task");
  const bool audio_only = generation::h3_audio_only(req);
  if (req.still_image) {
    if (!saw_out)
      req.out_path = std::filesystem::path(req.out_path).replace_extension(".png").string();
    const auto extension = std::filesystem::path(req.out_path).extension();
    if (extension != ".png" && extension != ".ppm")
      throw CliError("INVALID_REQUEST", "image output requires .png or .ppm", 2, "output.path");
  } else if (!music && !audio_only && std::filesystem::path(req.out_path).extension() != ".y4m") {
    throw CliError("INVALID_REQUEST",
                   "video output requires .y4m (or .wav for H3 audio only); use external ffmpeg to encode MP4", 2,
                   "output.path");
  }
  if (agent().requested_duration > 0) {
    if (music)
      req.music.duration = agent().requested_duration;
    else if (req.still_image)
      throw CliError("INVALID_REQUEST", "images do not have duration");
    else {
      auto geometry_plan = slopfab::resolve_plan(req);
      req.num_frames =
          static_cast<int>(std::ceil(agent().requested_duration * geometry_plan.geometry.fps));
    }
  }
  req.raw_output = true;
  if (!req.music_composition && (agent().enabled || agent().worker) && req.prompt.empty() && req.regenerate.mode.empty() && prompt_embedding.empty() &&
      !synthetic)
    throw CliError("INVALID_REQUEST", "provide prompt or options.prompt-embedding", 2, "prompt");
  prepare_project_generation(req, saw_out, count);
  const std::string base_out_path = req.out_path;
  if (req.music.editing()) {
    for (int i = 0; i < count; ++i) {
      for (const auto& path : {base_out_path, dump_latents}) {
        if (path.empty())
          continue;
        auto output = std::filesystem::u8path(counted_output_path(path, i, count));
        if (std::filesystem::exists(output) &&
            std::filesystem::equivalent(output, std::filesystem::u8path(composition_path)))
          throw std::invalid_argument("music edits require a separate output from the source composition");
      }
    }
  }
  const uint64_t base_seed = req.seed;
  if (saw_seed && uint64_t(count - 1) > UINT64_MAX - base_seed)
    throw CliError("INVALID_REQUEST", "batch seeds exceed the unsigned 64-bit range", 2, "seed");
  slopfab::RunOptions options;
  // CLI delivery writes PNG/PPM itself; expose that contract during validation.
  options.on_samples = Delivery::samples;
  upscaling.finish();
  options.upscale_model_path = upscaling.model;
  options.upscale_method = upscaling.method;
  options.upscale = upscaling.options;
  options.latent_upscale_model_path = latent_upscale_model;
  options.latent_upscale = latent_upscale;
  options.verbose = !agent().enabled;
  options.on_progress = progress;
  options.source =
      synthetic ? slopfab::LatentSource::kSyntheticNoise : slopfab::LatentSource::kDenoise;
  options.inference_backend = inference_backend == "vulkan" ? slopfab::DeviceBackend::kVulkan
                                                            : slopfab::DeviceBackend::kCuda;
  options.vulkan_portable_arithmetic = vulkan_portable_arithmetic;
  if (audio_refine_strength && !audio_refine_steps)
    throw std::invalid_argument("--audio-refine-strength requires --audio-refine-steps");
  if (audio_refine_downsample && !audio_refine_steps)
    throw std::invalid_argument("--audio-refine-downsample requires --audio-refine-steps");
  options.audio_refine_downsample = audio_refine_downsample.value_or(1);
  options.audio_restore = audio_restore;
  options.audio_refine_steps = audio_refine_steps;
  if (audio_refine_strength)
    options.audio_refine_strength = *audio_refine_strength;
  options.sampler = sampler_kind;
  if (audio_steps)
    req.sampling.audio_steps = audio_steps;
  if (sampler_kind)
    req.sampling.sampler =
        sampler_kind; // Explicit CLI selection wins regardless of argument order.
  options.dump_latents_path = dump_latents;
  options.save_latents_path = save_latents;
  options.attention_band = attn_band;
  options.reference_cache = reference_cache;
  options.attention_mode = attention_mode;
  options.vulkan_sage_extra_workspace_bytes = vulkan_sage_workspace_mib << 20;
  options.sol_schedule = sol_schedule;
  options.veda = veda;
  options.init_latents_path = init_latents;
  options.prompt_embedding_path = prompt_embedding;
  if (!lcs_settings.empty() && lcs_path.empty())
    throw std::invalid_argument("--lcs-settings requires --lcs calibration");
  if (!lcs_path.empty()) {
    options.lcs_data = slopfab::LcsData::load(lcs_path);
    options.lcs = slopfab::parse_lcs_settings(lcs_settings);
  }
  discover_generate_checkpoints(req, executable);
  slopfab::GeneratePlan plan = slopfab::resolve_plan(req);
  slopfab::validate_generation_options(req, plan, options);
  const auto describe_request = [&] {
    auto value = plan_json(req, plan);
    if (!audio_refine_steps && !audio_restore)
      return value;
    Object fields = value.as_object();
    if (audio_restore)
      fields["audio_restore"] = num(audio_restore);
    if (!audio_refine_steps)
      return Value(std::move(fields));
    fields["audio_refine_steps"] = num(audio_refine_steps);
    fields["audio_refine_transformer"] = str(req.audio_refiner_path());
    fields["audio_refine_strength"] = num(options.audio_refine_strength);
    fields["audio_refine_downsample"] = num(options.audio_refine_downsample);
    fields["total_model_evaluations"] = num(plan.num_model_evaluations() + audio_refine_steps);
    return Value(std::move(fields));
  };
  const auto print_upscale = [&] {
    int height = plan.canvas_height, width = plan.canvas_width;
    if (!latent_upscale_model.empty()) {
      const auto dims = latent_upscale_dimensions(height / 16, width / 16, latent_upscale);
      height = dims.first * 16;
      width = dims.second * 16;
      std::printf("latent upscaler %.3gx -> %dx%d (%s)\n", latent_upscale.scale, width, height,
                  latent_upscale_model.c_str());
    }
    if (!upscaling.model.empty()) {
      const auto dims =
          slopfab::upscale_dimensions(height, width, upscaling.method, upscaling.options);
      std::printf("upscaler    %s -> %dx%d (%s)\n", slopfab::upscale_method_name(upscaling.method),
                  dims.second, dims.first, upscaling.model.c_str());
    }
  };

  // After `resolve_plan`, so a canvas that is going to be rejected outright is
  // not first warned about — an invalid request should produce one message
  // about what is wrong with it, not a size advisory followed by a refusal.
  if (saw_resolution && slopfab::dit::canvas_exceeds_trained_area(
                            req.canvas_height, req.canvas_width, plan.geometry)) {
    // A warning, not a refusal: the caller named this canvas. But packed rows
    // grow with area and attention with their square, so an innocent-looking
    // doubling is roughly four times the attention cost.
    std::fprintf(stderr,
                 "slopfab: %dx%d is %.2fx the model profile's trained pixel budget; "
                 "attention cost grows with the square of that, and quality outside the "
                 "trained range is uncharacterised\n",
                 req.canvas_width, req.canvas_height,
                 static_cast<double>(req.canvas_width) * req.canvas_height /
                     plan.geometry.trained_max_pixels);
  }
  if (dry_run) {
    for (int generation = 0; generation < count; ++generation) {
      req.seed = saw_seed ? base_seed + static_cast<uint64_t>(generation) : random_seed();
      req.out_path = counted_output_path(base_out_path, generation, count);
      if (generation > 0)
        std::printf("\n");
      std::fputs(slopfab::describe_plan(req, plan).c_str(), stdout);
      print_upscale();
      if (audio_refine_steps) {
        std::printf("audio refinement   %d extra evaluations, strength %.3f, frozen video\n",
                    audio_refine_steps, options.audio_refine_strength);
        std::printf("audio transformer  %s\n", req.audio_refiner_path().c_str());
      }
      if (options.audio_refine_downsample > 1)
        std::printf("audio context      %dx%d, all frames\n",
                    plan.canvas_width / options.audio_refine_downsample,
                    plan.canvas_height / options.audio_refine_downsample);
      if (agent().check_ready)
        check_models_ready(req, prompt_embedding.empty());
      agent().results.push_back(describe_request());
    }
    if (agent().enabled || agent().worker)
      emit({{"type", str("result")},
            {"ok", Value(true)},
            {"validation", str(agent().check_ready ? "files_checked" : "structural")},
            {"execution_guaranteed", Value(false)},
            {"plans", Value(agent().results)}},
           true);
    return 0;
  }


#if SLOPFAB_WITH_CUDA
  // Dry-run above is deliberately device-free. Synthetic latents skip the
  // transformer, so only a real denoise run needs the pinned exact tuple.
  if (inference_backend == "cuda" && !synthetic &&
      attention_mode == slopfab::AttentionMode::kExact &&
      !slopfab::cuda::deterministic_h3_attention_available()) {
    cli_fail(1, "slopfab: --attention exact is unavailable on this CUDA device/runtime tuple\n");
  }
#endif

#if !SLOPFAB_WITH_CUDA && !SLOPFAB_WITH_VULKAN
  (void)executable;
  cli_fail(1, "slopfab: generation requires a CUDA or Vulkan build\n");
#else

  FileLock gpu(runtime_path() / "gpu.lock");
  if (!gpu.acquired())
    throw CliError("GPU_BUSY", "another CLI generation is running; retry or submit a job", 7, {},
                   true);

#if SLOPFAB_WITH_VULKAN
  std::unique_ptr<slopfab::vulkan::Yuv420Converter> output_converter;
  if (!audio_only && output_accelerator == "vulkan") {
    try {
      output_converter = std::make_unique<slopfab::vulkan::Yuv420Converter>();
      std::printf("output      Vulkan RGB-to-YUV on %s (independent output backend)\n",
                  output_converter->device_name());
    } catch (const std::exception& error) {
      cli_fail(1, "slopfab: Vulkan output accelerator unavailable: %s\n", error.what());
    }
  }
#else
  if (output_accelerator == "vulkan") {
    cli_fail(1, "slopfab: Vulkan output accelerator requested, but this build disabled Vulkan\n");
  }
#endif

  if (!saw_out && !req.music_compose_only)
    std::filesystem::create_directories(std::filesystem::path(req.out_path).parent_path());

  check_models_ready(req, prompt_embedding.empty());
  plan = slopfab::resolve_plan(req);
  slopfab::validate_generation_options(req, plan, options);

#if SLOPFAB_WITH_CUDA
  // Times the transformer load on its own, the same way `decode --bench-load`
  // times the VAE's and for the same reason: the first load in a process pays
  // for pulling the mapping in from storage and the later ones do not, and the
  // gap between them is the entire subject of cold-start work. Loading through
  // `generate` proper would first stream 25 GB of conditioner, which both costs
  // a minute and evicts the very file being measured.
  //
  // Nothing here evicts the cache, so the first number is only a *cold* number
  // if the caller made it one.
  if (bench_load > 0) {
    if (req.transformer_path.empty()) {
      cli_fail(2, "slopfab: --bench-load needs --transformer <f>\n");
    }
    slopfab::SafeTensors ckpt;
    ckpt.open(req.transformer_path);
    slopfab::LoraAdapters loras;
    loras.load(req.loras, ckpt);
    std::printf("\n%s\n%.3f GB on disk, %zu tensors\n", req.transformer_path.c_str(),
                ckpt.file_size() / 1e9, ckpt.tensor_count());
    for (int i = 0; i < bench_load; ++i) {
      slopfab::dit::Transformer probe;
      const auto s0 = std::chrono::steady_clock::now();
      probe.load(ckpt, {}, &loras);
      const double sec =
          std::chrono::duration<double>(std::chrono::steady_clock::now() - s0).count();
      std::printf("load %d: %s on device in %6.3f s  (%.2f GB/s off disk)\n", i + 1,
                  format_bytes(probe.weight_bytes()).c_str(), sec,
                  static_cast<double>(ckpt.file_size()) / sec / 1e9);
      std::fflush(stdout);
    }
    return 0;
  }
#else
  if (bench_load > 0) {
    cli_fail(1, "slopfab: --bench-load requires CUDA\n");
  }
#endif

#if SLOPFAB_WITH_VULKAN
  options.output_frame_converter = output_converter.get();
#endif

  static slopfab::GenerationSession session;
  std::vector<std::unique_ptr<Delivery>> deliveries;
  for (int i = 0; i < count; ++i) {
    auto delivery = std::make_unique<Delivery>(counted_output_path(base_out_path, i, count));
    if (!req.music_compose_only)
      delivery->reserve(delivery->output);
    if (!music && !req.still_image && !audio_only) {
      auto audio = std::filesystem::u8path(delivery->output);
      audio.replace_extension(".wav");
      delivery->reserve(audio.u8string());
    }
    for (const auto& extra : {save_latents, dump_latents})
      if (!extra.empty())
        delivery->reserve(
            std::filesystem::absolute(counted_output_path(extra, i, count)).u8string());
    deliveries.push_back(std::move(delivery));
  }
  for (int generation = 0; generation < count; ++generation) {
    req.seed = saw_seed ? base_seed + static_cast<uint64_t>(generation) : random_seed();
    req.out_path = counted_output_path(base_out_path, generation, count);
    options.reuse_models = agent().worker || count > 1;
    auto& delivery = *deliveries[generation];
    delivery.fps = {plan.geometry.fps, 1};
    delivery.converter = options.output_frame_converter;
    options.on_samples = Delivery::samples;
    options.hook_userdata = &delivery;
    options.dump_latents_path =
        dump_latents.empty() ? std::string() : counted_output_path(dump_latents, generation, count);
    options.save_latents_path =
        save_latents.empty() ? std::string() : counted_output_path(save_latents, generation, count);
    options.release_reused_models = !agent().worker && generation + 1 == count;
    if (generation > 0)
      std::printf("\n");
    std::fputs(slopfab::describe_plan(req, plan).c_str(), stdout);
    print_upscale();
    std::printf("\n");
    if (cancelled())
      throw_cancelled();
    if (agent().enabled || agent().worker)
      emit({{"type", str("started")}, {"index", num(generation)}, {"plan", describe_request()}});
    const slopfab::RunResult run = slopfab::run_generate(session, req, plan, options);
    Object result{{"index", num(generation)},
                  {"plan", describe_request()},
                  {"artifacts", Value(delivery.artifacts)},
                  {"ok", Value(run.ok)},
                  {"elapsed_seconds", num(std::chrono::duration<double>(
                                              std::chrono::steady_clock::now() - agent().started)
                                              .count())}};
    for (const auto& extra : {options.save_latents_path, options.dump_latents_path})
      if (!extra.empty() && std::filesystem::is_regular_file(extra)) {
        delivery.artifacts.push_back(
            Value(Object{{"path", str(std::filesystem::absolute(extra).u8string())},
                         {"media_type", str("application/x-safetensors")}}));
      }
    result["artifacts"] = Value(delivery.artifacts);
    agent().results.push_back(Value(result));
    if (!run.ok) {
      if (delivery.error)
        std::rethrow_exception(delivery.error);
      if (run.cancelled || cancelled())
        throw_cancelled();
      throw std::runtime_error(run.message);
    }
    if (!agent().project.empty()) {
      result["project_item"] = record_project_generation(req, Value(result));
      agent().results.back() = Value(result);
    }
    if (agent().enabled || agent().worker)
      emit({{"type", str("artifact")}, {"result", Value(result)}});
    std::printf("\ndone in %.2f s\n", ((music || audio_only) ? run.seconds_conditioning : 0) +
                                          run.seconds_denoise + run.seconds_video_decode +
                                          run.seconds_audio_decode + run.seconds_output);
  }
  emit({{"type", str("result")}, {"ok", Value(true)}, {"results", Value(agent().results)}}, true);
  return 0;
#endif // SLOPFAB_WITH_CUDA || SLOPFAB_WITH_VULKAN
}

}
