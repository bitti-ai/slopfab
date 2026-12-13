#include "slopfab/ideogram.h"
#include "slopfab/pipeline.h"
#include "slopfab/tensor_convert.h"
#include "slopfab/int8_weight.h"
#include "slopfab/w4a8.h"
#include "latent_norm.h"
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <stdexcept>

namespace slopfab::ideogram {
namespace {
void shape(const SafeTensors& st, const std::string& key, std::vector<int64_t> expected) {
  const auto* t = st.find(key);
  if (!t || t->shape != expected ||
      (t->dtype != DType::kBF16 && t->dtype != DType::kF16 && t->dtype != DType::kF32))
    throw std::invalid_argument("Ideogram: incompatible or missing tensor " + key);
}

void linear(const SafeTensors& st, const std::string& key, std::vector<int64_t> expected,
            bool allow_packed = false) {
  const auto* t = st.find(key);
  if (t && t->dtype == DType::kI8) {
    if (allow_packed && is_packed_int8_weight(st, key)) {
      validate_packed_int8_weight(st, key, int(expected[0]), int(expected[1]));
      if (st.find(key.substr(0, key.size() - 7) + ".bias"))
        throw std::invalid_argument("Ideogram: packed projection with bias: " + key);
      return;
    }
    if (t->shape != expected)
      throw std::invalid_argument("Ideogram: incompatible tensor " + key);
    // Use the same metadata/scale contract as both execution backends.
    (void)read_int8_weight(st, key, "Ideogram");
  } else {
    shape(st, key, std::move(expected));
  }
}

}

bool is_transformer(const SafeTensors& st) {
  return st.find("embed_image_indicator.weight") && st.find("ref_latent_proj.weight");
}

void validate_transformer(const SafeTensors& st) {
  linear(st, "input_proj.weight", {4608, 128});
  shape(st, "input_proj.bias", {4608});
  shape(st, "llm_cond_norm.weight", {text_width});
  linear(st, "llm_cond_proj.weight", {4608, text_width});
  shape(st, "llm_cond_proj.bias", {4608});
  linear(st, "ref_latent_proj.weight", {4608, 512});
  shape(st, "ref_latent_proj.bias", {4608});
  shape(st, "reference_latent_indicator.weight", {2, 4608});
  shape(st, "embed_image_indicator.weight", {2, 4608});
  for (const char* key : {"mlp_in", "mlp_out"}) {
    linear(st, std::string("t_embedding.") + key + ".weight", {4608, 4608});
    shape(st, std::string("t_embedding.") + key + ".bias", {4608});
  }
  linear(st, "adaln_proj.weight", {512, 4608});
  shape(st, "adaln_proj.bias", {512});
  for (int i = 0; i < 34; ++i) {
    const auto p = "layers." + std::to_string(i) + ".";
    if (st.find(p + "attention.qkv.weight")) {
      linear(st, p + "attention.qkv.weight", {13824, 4608}, true);
      linear(st, p + "attention.o.weight", {4608, 4608}, true);
    } else {
      for (const char* key : {"to_q", "to_k", "to_v", "to_out.0"})
        linear(st, p + "attention." + key + ".weight", {4608, 4608}, true);
    }
    for (const char* key : {"norm_q", "norm_k"})
      shape(st, p + "attention." + key + ".weight", {256});
    for (const char* key : {"attention_norm1", "attention_norm2", "ffn_norm1", "ffn_norm2"})
      shape(st, p + key + ".weight", {4608});
    linear(st, p + "feed_forward.w1.weight", {12288, 4608}, true);
    linear(st, p + "feed_forward.w3.weight", {12288, 4608}, true);
    linear(st, p + "feed_forward.w2.weight", {4608, 12288}, true);
    linear(st, p + "adaln_modulation.weight", {18432, 512});
    shape(st, p + "adaln_modulation.bias", {18432});
  }
  linear(st, "final_layer.adaln_modulation.weight", {4608, 512});
  shape(st, "final_layer.adaln_modulation.bias", {4608});
  linear(st, "final_layer.linear.weight", {128, 4608});
  shape(st, "final_layer.linear.bias", {128});
}

std::string text_prefix(const SafeTensors& st) {
  for (const char* prefix : {"language_model.", "model.language_model.", "model."}) {
    if (!st.find(std::string(prefix) + "embed_tokens.weight"))
      continue;
    shape(st, std::string(prefix) + "embed_tokens.weight", {151936, 4096});
    for (int i = 0; i < 36; ++i) {
      const auto p = std::string(prefix) + "layers." + std::to_string(i) + ".";
      shape(st, p + "input_layernorm.weight", {4096});
      shape(st, p + "post_attention_layernorm.weight", {4096});
      linear(st, p + "self_attn.q_proj.weight", {4096, 4096});
      linear(st, p + "self_attn.k_proj.weight", {1024, 4096});
      linear(st, p + "self_attn.v_proj.weight", {1024, 4096});
      linear(st, p + "self_attn.o_proj.weight", {4096, 4096});
      shape(st, p + "self_attn.q_norm.weight", {128});
      shape(st, p + "self_attn.k_norm.weight", {128});
      linear(st, p + "mlp.gate_proj.weight", {12288, 4096});
      linear(st, p + "mlp.up_proj.weight", {12288, 4096});
      linear(st, p + "mlp.down_proj.weight", {4096, 12288});
    }
    return prefix;
  }
  throw std::invalid_argument("Ideogram requires Qwen3-VL-8B-Instruct floating-point or INT8 ConvRot weights");
}


void validate_vae(const SafeTensors& st) {
  shape(st, "encoder.conv_in.weight", {128, 3, 3, 3});
  shape(st, "encoder.conv_out.weight", {64, 512, 3, 3});
  shape(st, "decoder.conv_in.weight", {512, 32, 3, 3});
  shape(st, "decoder.conv_out.weight", {3, 128, 3, 3});
  shape(st, "bn.running_mean", {128});
  shape(st, "bn.running_var", {128});
}

void validate_dimensions(int w, int h, bool output) {
  if (w < 256 || h < 256 || w > 8192 || h > 8192 || std::max(w, h) > 6LL * std::min(w, h) ||
      (output && (w % 16 || h % 16 || int64_t(w) * h > 4096LL * 4096)))
    throw std::invalid_argument("Ideogram dimensions require sides 256..8192, aspect <=6:1; "
                                "output must be multiples of 16 and at most 4096*4096 pixels");
}

std::vector<float> sigma_schedule(int steps, int w, int h) {
  validate_dimensions(w, h, true);
  if (steps < 1 || steps > 1000)
    throw std::invalid_argument("Ideogram requires 1..1000 steps");
  const double mean = 1.25 + .25 * std::log(double(w) * h / (512. * 512.));
  const double tmin = 1 / (1 + std::exp(9.)), tmax = 1 / (1 + std::exp(-7.5));
  std::vector<float> out;
  for (int i = 0; i <= steps; ++i) {
    double t = i == 0 ? tmin : tmax;
    if (i > 0 && i < steps) {
      // Inverse normal CDF by bisection; erfc avoids cancellation in the tails.
      const double p = 1. - double(i) / steps;
      double lo = -12, hi = 12;
      for (int n = 0; n < 60; ++n) {
        const double mid = (lo + hi) / 2;
        if (.5 * std::erfc(-mid / std::sqrt(2.)) < p)
          lo = mid;
        else
          hi = mid;
      }
      t = std::clamp(1 / (1 + std::exp(mean + 2.25 * (lo + hi) / 2)), tmin, tmax);
    }
    out.push_back(float(1 - t));
  }
  return out;
}

std::vector<std::pair<int, int>> reference_sizes(const std::vector<RGBImage>& images) {
  // Fit each source independently, then share the total token budget proportionally.
  std::vector<std::pair<int, int>> out;
  double total = 0;
  for (const auto& image : images) {
    validate_dimensions(image.width, image.height, false);
    const double scale =
        std::min(1., std::sqrt((4096. * 4096) / (double(image.width) * image.height)));
    const int w = std::max(256, int(image.width * scale) / 32 * 32);
    const int h = std::max(256, int(image.height * scale) / 32 * 32);
    out.emplace_back(w, h);
    total += double(w / 32) * (h / 32);
  }
  if (images.size() > max_reference_tokens / 64)
    throw std::invalid_argument("Ideogram reference token budget exceeded");
  if (total > max_reference_tokens) {
    const auto original = out;
    auto fit = [&](double scale) {
      int64_t tokens = 0;
      for (size_t i = 0; i < original.size(); ++i) {
        const auto [w, h] = original[i];
        const double factor = std::max(scale, 256. / std::min(w, h));
        out[i] = {std::max(256, int(w * factor) / 32 * 32),
                  std::max(256, int(h * factor) / 32 * 32)};
        tokens += int64_t(out[i].first / 32) * (out[i].second / 32);
      }
      return tokens;
    };
    if (fit(0) > max_reference_tokens)
      throw std::invalid_argument(
          "Ideogram references cannot fit the token budget at minimum size");
    double lo = 0, hi = 1;
    for (int i = 0; i < 50; ++i) {
      const double mid = (lo + hi) / 2;
      if (fit(mid) <= max_reference_tokens)
        lo = mid;
      else
        hi = mid;
    }
    fit(lo);
  }
  return out;
}

std::vector<float> convert_latents(const std::vector<float>& input, const SafeTensors& vae,
                                   bool to_flux) {
  if (input.size() % 128)
    throw std::invalid_argument("Ideogram latent width must be 128");
  const auto mean = to_f32(vae.at("bn.running_mean"));
  const auto var = to_f32(vae.at("bn.running_var"));
  if (mean.size() != 128 || var.size() != 128)
    throw std::invalid_argument("Ideogram: invalid FLUX.2 normalization statistics");
  std::vector<float> out(input.size());
  for (int j = 0; j < 128; ++j) {
    const int k = (j % 32) * 4 + j / 32;
    if (!std::isfinite(mean[k]) || !std::isfinite(var[k]) || var[k] < 0)
      throw std::invalid_argument("Ideogram: invalid FLUX.2 normalization variance");
    const float scale = std::sqrt(var[k] + 1e-4f);
    for (size_t r = 0; r < input.size(); r += 128)
      if (to_flux)
        out[r + k] = (input[r + j] * latent_scale[j] + latent_shift[j] - mean[k]) / scale;
      else
        out[r + j] = (input[r + k] * scale + mean[k] - latent_shift[j]) / latent_scale[j];
  }
  return out;
}

std::vector<float> pack_reference(const std::vector<float>& input, int h, int w) {
  if (h < 2 || w < 2 || h % 2 || w % 2 || input.size() != size_t(h) * w * 128)
    throw std::invalid_argument("Ideogram reference requires an even 2x2-patch grid");
  std::vector<float> out(input.size());
  for (int y = 0; y < h / 2; ++y)
    for (int x = 0; x < w / 2; ++x)
      for (int dy = 0; dy < 4; ++dy)
        for (int dx = 0; dx < 4; ++dx)
          for (int c = 0; c < 32; ++c)
            out[(size_t(y) * (w / 2) + x) * 512 + (dy * 4 + dx) * 32 + c] =
                input[(size_t(y * 2 + dy / 2) * w + x * 2 + dx / 2) * 128 +
                      ((dy % 2) * 2 + dx % 2) * 32 + c];
  return out;
}

std::string format_prompt(const std::string& prompt, bool has_references) {
  return "<|im_start|>user\n" + prompt + "<|im_end|>\n" +
         (has_references ? "" : "<|im_start|>assistant\n");
}

void append_rope(std::vector<float>& cosine, std::vector<float>& sine, int text_tokens, int h,
                 int w, int reference_start) {
  if (text_tokens < 0 || text_tokens > max_text_tokens || h < 0 || w < 0 || reference_start < -1)
    throw std::invalid_argument("Ideogram rotary dimensions");
  for (int r = 0; r < text_tokens + h * w; ++r) {
    // Official 4.6 uses Qwen-VL positions for references, continuing after
    // text with unit grid stride. Only output tokens use the distant plane.
    const bool text = r < text_tokens;
    const int start = reference_start < 0 ? 65536 : reference_start;
    const int pos[] = {text ? r : start,
                       text ? r : start + (r - text_tokens) / w,
                       text ? r : start + (r - text_tokens) % w};
    for (int j = 0; j < 128; ++j) {
      const int axis = j < 60 && j % 3 != 0 ? j % 3 : 0;
      // Match the official float32 power followed by reciprocal. Computing
      // the negative power in double differs by an ULP, amplified at 65536.
      const float frequency = 1.f / std::pow(5000000.f, float(j) / 128.f);
      const float angle = pos[axis] * frequency;
      cosine.push_back(std::cos(angle));
      sine.push_back(std::sin(angle));
    }
  }
}
}

namespace slopfab {
GeneratePlan resolve_ideogram_plan(const GenerateRequest& r) {
  r.image_edit.validate();
  if (r.continuation || r.bridge || r.animate || r.video_transition || r.end_anchor_latents ||
      r.preserve_driving_audio || !r.reference_media.empty() || r.has_refmods() ||
      r.image_edit.invert_mask || !r.loras.empty() || r.cache_threshold != 0 || r.skip_every ||
      r.block_cache_span || r.motion_cache.active() || !r.clip_projection_path.empty() ||
      !r.regenerate.mode.empty() || r.schedule != sampler::ScheduleKind::kDefault)
    throw std::invalid_argument(
        "Ideogram does not support H3 video conditioning, outpaint, adapters or caches");
  if (r.image_edit.image && !r.reference_image_paths.empty())
    throw std::invalid_argument("Ideogram masked editing requires a single source image");
  if (!r.negative_prompt.empty() || (r.guidance_scale_set && r.guidance_scale != 1))
    throw std::invalid_argument("Ideogram 4.6 uses guidance 1 and no negative prompt");
  const auto& c = r.conditioning;
  if (c.require_prompt_embedding || c.fixed_prompt_tokens || c.image_short_edge ||
      c.media_short_edge || c.media_max_pixels || c.references_at_target_canvas ||
      c.canvas_from_reference_video || c.include_reference_audio || c.video_first ||
      c.pin_target_audio || c.max_frames || c.require_euler || c.allow_caches)
    throw std::invalid_argument("Ideogram does not use H3 conditioning settings");
  validate_sampling_settings(r.sampling);
  if (r.sampling.audio_steps || r.sampling.audio_sigma_shift || r.sampling.base_sigmas ||
      r.sampling.video_sigma_shift || r.sampling.scheduler || r.sampling.beta_alpha ||
      r.sampling.beta_beta ||
      r.sampling.sampler.value_or(sampler::SamplerKind::kEuler) != sampler::SamplerKind::kEuler)
    throw std::invalid_argument(
        "Ideogram uses its resolution-dependent logit-normal Euler schedule");
  GeneratePlan p;
  p.model.family = "ideogram4.6";
  p.model.supports_references = true;
  if (!r.transformer_path.empty() && std::filesystem::exists(r.transformer_path)) {
    SafeTensors st;
    st.open(r.transformer_path);
    if (!ideogram::is_transformer(st))
      throw std::invalid_argument("Expected an Ideogram 4.6 transformer");
    p.model = dit::resolve_model_descriptor(st);
    p.checkpoint_available = true;
  }
  if ((r.canvas_width == 0) != (r.canvas_height == 0))
    throw std::invalid_argument("Ideogram requires both canvas dimensions");
  p.canvas_width = r.canvas_width ? r.canvas_width : 1024;
  p.canvas_height = r.canvas_height ? r.canvas_height : 1024;
  if (r.image_edit.image || (!r.canvas_width && !r.reference_image_paths.empty())) {
    const auto image = r.image_edit.image ? *r.image_edit.image
                                          : load_reference_image(r.reference_image_paths.front());
    ideogram::validate_dimensions(image.width, image.height, false);
    p.canvas_width = (image.width + 15) / 16 * 16;
    p.canvas_height = (image.height + 15) / 16 * 16;
  }
  ideogram::validate_dimensions(p.canvas_width, p.canvas_height, true);
  p.aligned_frames = p.sampling_frames = 1;
  p.geometry.canvas_multiple = 16;
  p.geometry.video_channels = 128;
  p.geometry.patch_height = p.geometry.patch_width = 1;
  p.geometry.trained_max_pixels = 4096 * 4096;
  p.layout.num_latent_frames = 1;
  p.layout.latent_width = p.canvas_width / 16;
  p.layout.latent_height = p.canvas_height / 16;
  p.layout.num_video_rows = p.layout.latent_width * p.layout.latent_height;
  const int steps =
      r.num_inference_steps ? r.num_inference_steps : r.sampling.default_steps.value_or(12);
  p.video_sigmas = ideogram::sigma_schedule(steps, p.canvas_width, p.canvas_height);
  if (r.image_edit.image) {
    const int keep = std::max(1, int(std::ceil(steps * r.image_edit.strength)));
    p.video_sigmas.erase(p.video_sigmas.begin(), p.video_sigmas.begin() + steps - keep);
  }
  p.video_timesteps.assign(p.video_sigmas.begin(), p.video_sigmas.end() - 1);
  for (auto& t : p.video_timesteps)
    t = 1 - t;
  p.num_inference_steps = int(p.video_timesteps.size());
  p.sampler = sampler::SamplerKind::kEuler;
  return p;
}
}
