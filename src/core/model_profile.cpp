#include "slopfab/model_profile.h"
#include "slopfab/ideogram.h"
#include "slopfab/pipeline.h"
#include "slopfab/ph3_image.h"
#include "slopfab/h3_image.h"
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <stdexcept>

namespace slopfab {
const ModelProfile& model_profile(const std::string& family) {
  static const ModelProfile profiles[] = {
      {"ideogram4.6", "Ideogram 4.6", "ideogram_4.6", "qwen3-vl-8b-instruct", "flux2-vae.safetensors", true, 16, 53248},
      {"ace_music_v1_flash", "ACE Music v1 Flash", "ace_music_v1_flash", "", "", false, 1, 1024},
      {"yue2", "YuE2", "yue2_3b", "", "", false, 1, 2048},
      {"minimax_music3", "MiniMax Music3", "minimax_music3_dit", "minimax_music3_text_encoder", "minimax_music3_dav", false, 1, 32768},
      {"h3_image", "MiniMax-H3-Image", "minimax_h3_image_pruned_", "qwen3vl_32b", "minimax_h3_image_vae_", true, 32, 5120},
      {"ph3_image", "P-H3 Image", "p-h3-image_", "p-h3-image_text_encoder_", "p-h3-image_vae_", true, 32, 5120},
      {"h3", "MiniMax H3", "fl2va", "qwen3vl_32b", "video", false, 32, 5120},
      {"moss", "MOSS Image", "moss_image", "qwen3.5_9b", "flux2", true, 16, 4096},
      {"krea2", "Krea 2", "krea2", "qwen3vl_4b_int8", "qwen_image_vae", true, 16, 30720},
      {"fibo2", "Fibo 2.0 Edit Turbo", "fibo2_edit_turbo", "qwen3vl_4b_int8", "flux2-vae", true, 16, 46080}};
  for (const auto& profile : profiles)
    if (family == profile.family)
      return profile;
  throw std::invalid_argument("unsupported model family: " + family);
}

const ModelProfile& checkpoint_model_profile(const SafeTensors& checkpoint) {
  if (ideogram::is_transformer(checkpoint))
    return model_profile("ideogram4.6");
  if (is_h3_image_transformer(checkpoint))
    return model_profile("h3_image");
  if (is_ph3_image_transformer(checkpoint))
    return model_profile("ph3_image");
  if (checkpoint.find("cond_layer_logits") && checkpoint.find("diffusion_transformer.transformer.project_in.weight"))
    return model_profile("minimax_music3");
  if (checkpoint.find("text_encoders.ace_lm_tokenizer_json"))
    return model_profile("ace_music_v1_flash");
  if (checkpoint.find("text_encoders.yue2_tokenizer_json") &&
      checkpoint.find("model.diffusion_model.vae2llm.weight"))
    return model_profile("yue2");
  if (checkpoint.find("txtfusion.projector.weight") && checkpoint.find("first.weight"))
    return model_profile("krea2");
  if (checkpoint.find("perceiver.latent_queries") && checkpoint.find("noise_refiner.0.attention.qkv.weight"))
    return model_profile("fibo2");
  return model_profile(checkpoint.find("video_embedder.weight") &&
                               checkpoint.find("shared_block_modulation.weight")
                           ? "moss"
                           : "h3");
}

std::string request_model_family(const GenerateRequest& request) {
  if (!request.model_family.empty())
    model_profile(request.model_family);
  if (!request.transformer_path.empty() && std::filesystem::exists(request.transformer_path)) {
    SafeTensors checkpoint;
    checkpoint.open(request.transformer_path);
    const std::string detected = checkpoint_model_profile(checkpoint).family;
    if (!request.model_family.empty() && request.model_family != detected)
      throw std::invalid_argument("selected model family conflicts with transformer checkpoint");
    return detected;
  }
  if (request.model_family.empty() && request.music_composition)
    return request.music_composition->composer;
  return request.model_family.empty() ? "h3" : request.model_family;
}

std::vector<float> moss_sigma_schedule(int steps, float shift) {
  if (steps < 1 || steps > 10000 || !std::isfinite(shift) || shift <= 0)
    throw std::invalid_argument("MOSS requires 1..10000 steps and a positive finite shift");
  std::vector<float> sigmas;
  const float end = shift / (1000.f + shift - 1.f);
  // Shift, snap to the 1000-point training grid, remove consecutive duplicates.
  // Midpoint ties choose the lower training sigma, as in the upstream scheduler.
  for (int i = 0; i < steps; ++i) {
    const float t = steps == 1 ? 1.f : 1.f + (end - 1.f) * (float(i) / (steps - 1));
    const float shifted = shift * t / (1.f + (shift - 1.f) * t);
    const float scaled = shifted * 1000.f;
    const int lower = std::clamp(int(std::floor(scaled)), 1, 1000);
    const int upper = std::min(lower + 1, 1000);
    const float sigma = (scaled - lower <= upper - scaled ? lower : upper) / 1000.f;
    if (sigmas.empty() || sigma != sigmas.back())
      sigmas.push_back(sigma);
  }
  sigmas.push_back(0.f);
  return sigmas;
}

GeneratePlan resolve_moss_plan(const GenerateRequest& r) {
  if (r.has_references() || r.continuation || r.bridge || r.image_edit.image || r.animate ||
      r.video_transition || r.preserve_driving_audio || !r.loras.empty() ||
      r.cache_threshold != 0 || r.skip_every != 0 || r.block_cache_span != 0 ||
      r.motion_cache.active() ||
      (r.schedule != sampler::ScheduleKind::kDefault && r.schedule != sampler::ScheduleKind::kBeta))
    throw std::invalid_argument(
        "MOSS supports text-to-image without H3 references, adapters or caches");
  validate_sampling_settings(r.sampling);
  auto settings = sampling_schedule_defaults(r.schedule);
  overlay_sampling_settings(settings, r.sampling);
  validate_sampling_settings(settings);
  const auto& c = r.conditioning;
  if (c.require_prompt_embedding || c.fixed_prompt_tokens || c.image_short_edge ||
      c.media_short_edge || c.media_max_pixels || c.references_at_target_canvas ||
      c.canvas_from_reference_video || c.include_reference_audio || c.video_first ||
      c.pin_target_audio || c.max_frames || c.require_euler || c.allow_caches)
    throw std::invalid_argument("MOSS does not use H3 conditioning settings");
  if (r.sampling.audio_steps || r.sampling.audio_sigma_shift || r.sampling.base_sigmas)
    throw std::invalid_argument(
        "MOSS uses its image training-grid schedule; audio/custom grids are unsupported");
  if (!std::isfinite(r.guidance_scale) || r.guidance_scale < 0)
    throw std::invalid_argument("MOSS guidance must be finite and nonnegative");
  for (int layer : r.uncond_skip_layers)
    if (layer < 0 || layer >= 42)
      throw std::invalid_argument("MOSS skip layers must be in [0,42)");
  GeneratePlan p;
  p.model.family = "moss";
  if (!r.transformer_path.empty() && std::filesystem::exists(r.transformer_path)) {
    SafeTensors checkpoint;
    checkpoint.open(r.transformer_path);
    p.model = dit::resolve_model_descriptor(checkpoint);
    p.checkpoint_available = true;
  }
  if ((r.canvas_width == 0) != (r.canvas_height == 0))
    throw std::invalid_argument("MOSS requires both canvas dimensions or neither");
  p.canvas_width = r.canvas_width ? r.canvas_width : 1024;
  p.canvas_height = r.canvas_height ? r.canvas_height : 1024;
  if (p.canvas_width < 16 || p.canvas_height < 16 || p.canvas_width % 16 || p.canvas_height % 16 ||
      int64_t(p.canvas_width) * p.canvas_height > 4096LL * 4096)
    throw std::invalid_argument(
        "MOSS dimensions must be positive multiples of 16, at most 16 megapixels");
  p.aligned_frames = p.sampling_frames = 1;
  p.geometry.canvas_multiple = model_profile("moss").canvas_multiple;
  p.geometry.video_channels = 128;
  p.geometry.patch_height = p.geometry.patch_width = 1;
  p.geometry.trained_max_pixels = 2048 * 2048;
  p.layout.num_latent_frames = 1;
  p.layout.latent_height = p.canvas_height / 16;
  p.layout.latent_width = p.canvas_width / 16;
  p.layout.num_video_rows = p.layout.latent_height * p.layout.latent_width;
  p.video_sigma_shift = r.sampling.video_sigma_shift.value_or(5.f);
  p.num_inference_steps =
      r.num_inference_steps ? r.num_inference_steps : r.sampling.default_steps.value_or(50);
  p.video_sigmas = moss_sigma_schedule(p.num_inference_steps, p.video_sigma_shift);
  if (settings.scheduler == sampler::SigmaSchedule::kBeta)
    p.video_sigmas = sampler::beta_sigma_schedule(p.num_inference_steps, p.video_sigma_shift,
                                                  settings.beta_alpha.value_or(.6f),
                                                  settings.beta_beta.value_or(.6f));
  p.video_timesteps.assign(p.video_sigmas.begin(), p.video_sigmas.end() - 1);
  for (auto& t : p.video_timesteps)
    t *= 1000.f;
  p.sampler = r.sampling.sampler.value_or(sampler::SamplerKind::kEuler);
  if (p.sampler != sampler::SamplerKind::kEuler && p.sampler != sampler::SamplerKind::kErSde)
    throw std::invalid_argument("MOSS supports Euler or ER-SDE sampling");
  return p;
}
} // namespace slopfab
