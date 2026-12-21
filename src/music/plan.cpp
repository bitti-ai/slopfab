#include "slopfab/music.h"
#include "slopfab/pipeline.h"
#include "slopfab/json.h"
#include "slopfab/model_profile.h"
#include <cmath>
#include <filesystem>
#include <algorithm>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace slopfab {
std::string read_music_abc(const std::string& abc_file) {
  std::ifstream in(std::filesystem::u8path(abc_file), std::ios::binary);
  if (!in)
    throw std::invalid_argument("cannot read --abc-file: " + abc_file);
  std::ostringstream contents;
  contents << in.rdbuf();
  auto abc = contents.str();
  if (abc.compare(0, 3, "\xef\xbb\xbf") == 0)
    abc.erase(0, 3);
  abc.erase(std::remove(abc.begin(), abc.end(), '\r'), abc.end());
  if (abc.find_first_not_of(" \n\t") == std::string::npos)
    throw std::invalid_argument("empty --abc-file: " + abc_file);
  return abc;
}

void validate_music_settings(const MusicSettings& s) {
  if (s.flow_sampler != "default" && s.flow_sampler != "midpoint" && s.flow_sampler != "dpmpp_2m")
    throw std::invalid_argument("music flow_sampler must be default, midpoint or dpmpp_2m");
  if (s.planning != "full" && s.planning != "melody" && s.planning != "off")
    throw std::invalid_argument("music planning must be full, melody or off");
  if (!s.abc.empty() && s.planning == "off")
    throw std::invalid_argument("ABC input requires full or melody planning");
  if (!std::isfinite(s.duration) || s.duration <= 0 || s.duration > 300)
    throw std::invalid_argument("music duration must be in (0,300] seconds");
  if (s.retake_at && (!std::isfinite(*s.retake_at) || *s.retake_at < 0 || *s.retake_at > 300))
    throw std::invalid_argument("music retake time must be in [0,300] seconds");
  if (s.extend_to && !(*s.extend_to > 0 && *s.extend_to <= 300))
    throw std::invalid_argument("YuE2 extend_to must be in (0,300] seconds");
  if (!std::isfinite(s.temperature) || s.temperature < 0 || !std::isfinite(s.top_p) ||
      s.top_p <= 0 || s.top_p > 1 || s.top_k < 0 || s.top_k > music::codec_size ||
      !std::isfinite(s.repetition_penalty) || s.repetition_penalty < 1 ||
      !std::isfinite(s.semantic_guidance) ||
      (s.semantic_guidance != 0 && s.semantic_guidance < 1) || s.abc_max_tokens < 32 ||
      s.abc_max_tokens > 4096 || !std::isfinite(s.flow_guidance) || s.flow_guidance < 0)
    throw std::invalid_argument("invalid music sampling settings");
}

MusicSettings parse_music_settings(const std::string& source) {
  MusicSettings s;
  const auto root = json::parse(source);
  if (!root.is_object())
    throw std::invalid_argument("music settings must be an object");
  for (const auto& [key, value] : root.as_object()) {
    if (key == "lyrics")
      s.lyrics = value.as_string();
    else if (key == "planning")
      s.planning = value.as_string();
    else if (key == "abc")
      s.abc = value.as_string();
    else if (key == "duration")
      s.duration = value.as_number();
    else if (key == "retake_at")
      s.retake_at = value.as_number();
    else if (key == "extend_to")
      s.extend_to = value.as_number();
    else if (key == "temperature")
      s.temperature = float(value.as_number());
    else if (key == "top_p")
      s.top_p = float(value.as_number());
    else if (key == "repetition_penalty")
      s.repetition_penalty = float(value.as_number());
    else if (key == "semantic_guidance")
      s.semantic_guidance = float(value.as_number());
    else if (key == "flow_guidance")
      s.flow_guidance = float(value.as_number());
    else if (key == "flow_sampler")
      s.flow_sampler = value.as_string();
    else if (key == "top_k" || key == "abc_max_tokens") {
      const double n = value.as_number();
      if (!std::isfinite(n) || n != std::floor(n) || n < 0 || n > 32768)
        throw std::invalid_argument("music integer setting out of range: " + key);
      (key == "top_k" ? s.top_k : s.abc_max_tokens) = int(n);
    } else
      throw std::invalid_argument("unknown music setting: " + key);
  }
  validate_music_settings(s);
  return s;
}

GeneratePlan resolve_music_plan(const GenerateRequest& r) {
  validate_music_settings(r.music);
  if (r.has_references() || r.continuation || r.bridge || r.image_edit.image || r.animate ||
      r.video_transition || r.preserve_driving_audio || !r.loras.empty() || r.still_image ||
      r.canvas_width || r.canvas_height || r.cache_threshold || r.skip_every ||
      r.block_cache_span || r.motion_cache.active() || !r.negative_prompt.empty() ||
      r.schedule != sampler::ScheduleKind::kDefault)
    throw std::invalid_argument(
        "music generation does not support video/image controls, references, adapters or caches");
  const auto& c = r.conditioning;
  if (c.require_prompt_embedding || c.fixed_prompt_tokens || c.image_short_edge ||
      c.media_short_edge || c.media_max_pixels || c.references_at_target_canvas ||
      c.canvas_from_reference_video || c.include_reference_audio || c.video_first ||
      c.pin_target_audio || c.max_frames || c.require_euler || c.allow_caches)
    throw std::invalid_argument("music does not use H3 conditioning settings");
  if (r.sampling.audio_steps || r.sampling.audio_sigma_shift || r.sampling.video_sigma_shift ||
      r.sampling.base_sigmas || r.sampling.sampler || r.sampling.scheduler ||
      r.sampling.beta_alpha || r.sampling.beta_beta)
    throw std::invalid_argument(
        "music uses its own flow solver; H3 sampling settings are unsupported");
  GeneratePlan p;
  p.model.family = request_model_family(r);
  const bool minimax = p.model.family == "minimax_music3";
  const bool ace = p.model.family == "ace_music_v1_flash";
  if (r.music.editing()) {
    if ((!ace && p.model.family != "yue2") || !r.music_composition ||
        r.music_composition->composer != p.model.family)
      throw std::invalid_argument("music edits require a matching ACE Music or YuE2 composition and renderer");
    if (ace && r.music.extend_to)
      throw std::invalid_argument("extending the duration requires YuE2");
    const auto& saved = *r.music_composition;
    if (saved.codes.empty() || saved.codes.size() > 7500 || !saved.hidden.empty() ||
        !(saved.duration > 0 && saved.duration <= 300))
      throw std::invalid_argument("invalid music edit source");
    if (!r.music.abc.empty() ||
        (ace && (saved.planning == "melody" || saved.plan.find("</think>") == std::string::npos)))
      throw std::invalid_argument("music edits require the saved plan and score");
    const double seconds = r.music.retake_at.value_or(saved.frames() / 25.0);
    if (seconds > saved.frames() / 25.0)
      throw std::invalid_argument("retake time is outside the saved audio");
    // Compare against the exact decimal boundary as 25 * seconds can round down.
    const int stride = ace ? 2 : 1;
    int cut = int(std::round(seconds * 25 / stride)) * stride;
    if (cut / 25.0 > seconds)
      cut -= stride;
    p.music_retake_frame = cut;
    p.music_render_source = !r.music_compose_only && !saved.render;
  }
  if (r.music_composition) {
    if (r.music_compose_only && !r.music.editing())
      throw std::invalid_argument("compose-only mode cannot take a composition");
    if (minimax != (r.music_composition->composer == "minimax_music3"))
      throw std::invalid_argument("MiniMax Music3 compositions and renderers require each other");
  }
  if (ace && (r.music.planning == "melody" || r.music.semantic_guidance != 0 ||
              r.music.flow_sampler == "dpmpp_2m"))
    throw std::invalid_argument("ACE Music v1 Flash supports full or off planning, midpoint flow and no guidance overrides");
  if (minimax && r.music.flow_sampler != "default")
    throw std::invalid_argument("flow_sampler is only supported by YuE2");
  p.music_flow_sampler = minimax ? "euler" :
      (r.music.flow_sampler == "default" ? "midpoint" : r.music.flow_sampler);
  if (!minimax && r.music.flow_guidance != 0)
    throw std::invalid_argument("flow_guidance is only supported by MiniMax Music3");
  if (minimax && (r.music.planning != "full" || !r.music.abc.empty() || r.music.temperature != 1 ||
                  r.music.top_p != .95f || r.music.repetition_penalty != 1.2f ||
                  r.music.abc_max_tokens != 4096))
    throw std::invalid_argument(
        "MiniMax Music3 uses top-k sampling; YuE2 planning and sampling controls are unsupported");
  if (minimax && r.music.top_k > 1024)
    throw std::invalid_argument("MiniMax Music3 top_k must be at most 1024");
  p.model.origin = "music checkpoint";
  if (!r.transformer_path.empty() && std::filesystem::exists(r.transformer_path)) {
    SafeTensors checkpoint;
    checkpoint.open(r.transformer_path);
    p.model = dit::resolve_model_descriptor(checkpoint);
    p.checkpoint_available = true;
  }
  p.duration_seconds = std::ceil(r.music.duration * 25) / 25;
  p.music_frames = int(std::ceil(r.music.duration * 25));
  if (r.music_composition) {
    const double ceiling = r.music.extend_to.value_or(r.music_composition->duration);
    p.music_frames = r.music.editing() ? int(std::ceil(ceiling * 25)) : r.music_composition->frames();
    // Decimal frame boundaries such as 0.28 can multiply to just over an
    // integer. Do not silently add an extra frame to a requested extension.
    if (r.music.extend_to && (p.music_frames - 1) / 25.0 >= ceiling)
      --p.music_frames;
    if (p.music_retake_frame >= p.music_frames)
      throw std::invalid_argument("duration ceiling must leave room for new music after the retained opening");
    p.duration_seconds = p.music_frames / 25.0;
  }
  p.layout.num_audio_latents =
      minimax ? music::minimax_latent_length(p.music_frames) : p.music_frames;
  p.layout.num_audio_rows = p.layout.num_audio_latents;
  p.num_inference_steps = r.num_inference_steps
                              ? r.num_inference_steps
                              : r.sampling.default_steps.value_or(minimax ? 30 : ace ? 16 : 32);
  if (p.num_inference_steps < 1 || p.num_inference_steps > 1000)
    throw std::invalid_argument("music flow steps must be in [1,1000]");
  if (r.music_compose_only)
    p.num_inference_steps = 0;
  p.geometry.audio_features = (minimax || ace) ? 128 : 64;
  p.geometry.audio_channels = 2;
  p.geometry.audio_latents_per_second = 25;
  p.geometry.audio_sample_rate = minimax ? 44100 : 48000;
  return p;
}

int music::minimax_latent_length(int frames) {
  if (frames < 1 || frames > 7500)
    throw std::invalid_argument("MiniMax Music3 frame count out of range");
  return std::max(1, frames * 441 / 128);
}

std::vector<float> music::minimax_rotary_table(int positions,
                                               const std::vector<float>& frequencies) {
  if (positions < 1 || positions > 690 || frequencies.size() != 16)
    throw std::invalid_argument("MiniMax Music3 rotary table shape");
  std::vector<float> values(size_t(positions) * 32);
  for (int r = 0; r < positions; ++r)
    for (int j = 0; j < 16; ++j) {
      const float phase = r * frequencies[j];
      values[size_t(r) * 32 + j] = std::sin(phase);
      values[size_t(r) * 32 + 16 + j] = std::cos(phase);
    }
  return values;
}

std::string music::yue_instruction(const std::string& mode) {
  if (mode == "off")
    return "Generate music with codec tokens from the given conditions.";
  if (mode == "melody")
    return "Generate a melody-only ABC transcription without chord symbols, then generate music with codec tokens from the given conditions.";
  return "Generate a chord-annotated ABC transcription, then generate music with codec tokens from the given conditions.";
}
}
