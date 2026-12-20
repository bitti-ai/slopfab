#include "slopfab/vulkan/dit_denoise.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

#include "slopfab/dit/adaln.h"
#include "slopfab/dit/pdd.h"
#include "slopfab/dit/rope.h"
#include "slopfab/dit/ref2va.h"
#include "slopfab/sampler/noise.h"
#include "slopfab/sampler/joint_schedule.h"

namespace slopfab::vulkan {
namespace {

TensorLayout matrix(uint64_t rows, uint64_t columns) {
  const uint64_t shape[] = {rows, columns};
  return TensorLayout::contiguous(shape, 2);
}

TensorLayout vector(uint64_t count) {
  return TensorLayout::contiguous(&count, 1);
}

uint64_t tensor_bytes(const DeviceTensor& tensor) {
  return tensor ? tensor.layout().bytes(tensor.type()) : 0;
}

bool finite_span(const float* values, uint64_t count) {
  if (count == 0)
    return true;
  if (!values)
    return false;
  for (uint64_t i = 0; i < count; ++i)
    if (!std::isfinite(values[i]))
      return false;
  return true;
}

void validate_config(const ExactH3DenoiseConfig& c) {
  c.motion_cache.validate();
  if (c.motion_cache.active() && c.transformer.main.block.vsa_tiles)
    throw std::invalid_argument("Vulkan VSA does not support MotionCache");
  if (c.transformer.main.block.veda && (c.attention_band != 0 || !c.attention_ranges.empty()))
    throw std::invalid_argument("Vulkan VEDA does not support frame banding");
  const dit::SequenceLayout& l = c.layout;
  if (c.keyframe_rows < 0 || !std::isfinite(c.keyframe_until) ||
      c.keyframe_until < 0 || c.keyframe_until > 1)
    throw std::invalid_argument("Vulkan H3: invalid keyframe release settings");
  if (c.keyframe_rows) {
    if (c.keyframe_rows >= l.num_condition_video || c.continuation || c.inpaint ||
        c.motion_cache.active() || c.transformer.main.block.veda || !c.attention_ranges.empty())
      throw std::invalid_argument("Vulkan H3: keyframe release needs ordinary references without editing constraints or caches");
    (void)dit::release_video_keyframes(l, c.indices, c.position_ids, c.keyframe_rows);
  }
  const uint32_t sequence = c.transformer.main.block.sequence;
  const uint32_t condition_video =
      l.num_condition_video < 0 ? 0u : static_cast<uint32_t>(l.num_condition_video);
  const uint32_t condition_audio =
      l.num_condition_audio < 0 ? 0u : static_cast<uint32_t>(l.num_condition_audio);
  const uint32_t target_video = l.num_video_rows < 0 ? 0u : static_cast<uint32_t>(l.num_video_rows);
  const uint32_t target_audio = l.num_audio_rows < 0 ? 0u : static_cast<uint32_t>(l.num_audio_rows);
  const uint64_t total_video_wide = uint64_t(condition_video) + target_video;
  const uint64_t total_audio_wide = uint64_t(condition_audio) + target_audio;
  const uint64_t audio_start_wide =
      uint64_t(l.num_text > 0 ? l.num_text : 0) + condition_video + condition_audio;
  const uint64_t video_start_wide = audio_start_wide + target_audio;
  const uint64_t sequence_wide = video_start_wide + target_video;
  const uint32_t total_video = total_video_wide > std::numeric_limits<uint32_t>::max()
                                   ? 0u
                                   : static_cast<uint32_t>(total_video_wide);
  const uint32_t total_audio = total_audio_wide > std::numeric_limits<uint32_t>::max()
                                   ? 0u
                                   : static_cast<uint32_t>(total_audio_wide);
  const bool conditioned = condition_video != 0 || condition_audio != 0;
  if (c.continuation && !c.continuation->capstone.empty() &&
      (!conditioned || c.continuation->capstone_start_step < 0 ||
       c.continuation->capstone.size() != uint64_t(l.rows_per_frame()) * c.transformer.video_dim ||
       !finite_span(c.continuation->capstone.data(), c.continuation->capstone.size()) ||
       c.transformer.main.block.veda || !c.attention_ranges.empty()))
    throw std::invalid_argument("Vulkan H3 denoise: invalid call-only Capstone configuration");
  if (c.transformer.main.block.vsa_tiles &&
      (c.attention_band != 0 || !c.attention_ranges.empty()))
    throw std::invalid_argument("Vulkan VSA requires unbanded attention");
  if (l.num_condition_video < 0 || l.num_condition_audio < 0 ||
      total_video_wide > std::numeric_limits<uint32_t>::max() ||
      total_audio_wide > std::numeric_limits<uint32_t>::max() ||
      sequence_wide > static_cast<uint64_t>(std::numeric_limits<int32_t>::max()) ||
      (conditioned && !l.condition_audio_is_explicit) || l.num_text <= 0 || l.num_video_rows <= 0 ||
      l.num_audio_rows < 0 || sequence_wide != sequence ||
      c.transformer.text_rows != static_cast<uint32_t>(l.num_text) ||
      c.transformer.video_rows != total_video || c.transformer.audio_rows != total_audio ||
      c.transformer.main.block.timesteps != (conditioned ? 4u : 2u) +
          (c.continuation ? c.continuation->context_noise_scales.size() : 0u) ||
      c.transformer.main.block.modalities != 3 ||
      (c.transformer.main.block.adaln_rank != dit::AdaLNTable::kRank &&
       c.transformer.main.block.adaln_rank != dit::AdaLNTable::kPH3Rank &&
       c.transformer.main.block.adaln_rank != 18) ||
      c.transformer.video_dim == 0 || c.transformer.audio_dim == 0 || c.attention_band < 0 ||
      (c.attention_band != 0 && !c.attention_ranges.empty()) ||
      c.position_ids.size() != static_cast<size_t>(sequence) * 3 ||
      c.indices.tags.size() != sequence || c.indices.text.size() != c.transformer.text_rows ||
      c.indices.audio.size() != total_audio || c.indices.video.size() != total_video ||
      (conditioned &&
       (c.transformer.video_output_rows != target_video ||
        c.transformer.audio_output_rows != target_audio ||
        c.transformer.video_output_start != static_cast<uint32_t>(video_start_wide) ||
        c.transformer.audio_output_start != static_cast<uint32_t>(audio_start_wide)))) {
    throw std::invalid_argument("Vulkan H3 denoise: unsupported sequence config");
  }
  const uint64_t range_values = uint64_t((sequence + 127u) / 128u) * 4u;
  if (!c.attention_ranges.empty() && c.attention_ranges.size() != range_values)
    throw std::invalid_argument("Vulkan H3 denoise: invalid captured ranges");
  std::vector<uint8_t> covered(sequence, 0);
  auto require_indices = [&](const std::vector<int32_t>& indices, int32_t expected_tag) {
    for (int32_t index : indices) {
      const int32_t actual_tag = index >= 0 && static_cast<uint32_t>(index) < sequence
                                     ? c.indices.tags[static_cast<uint32_t>(index)]
                                     : -1;
      if (index < 0 || static_cast<uint32_t>(index) >= sequence ||
          covered[static_cast<uint32_t>(index)] != 0 ||
          (expected_tag >= 0 ? actual_tag != expected_tag
                             : actual_tag < dit::kTagVideo || actual_tag > dit::kTagAudio))
        throw std::invalid_argument("Vulkan H3 denoise: indices are not a unique tagged cover");
      covered[static_cast<uint32_t>(index)] = 1;
    }
  };
  // Multimodal Qwen residual rows still use the text input projection, while
  // image-pad rows retain kTagVideo for AdaLN selection.
  require_indices(c.indices.text, -1);
  require_indices(c.indices.audio, dit::kTagAudio);
  require_indices(c.indices.video, dit::kTagVideo);
  if (std::find(covered.begin(), covered.end(), uint8_t{0}) != covered.end())
    throw std::invalid_argument("Vulkan H3 denoise: indices do not cover sequence");
  const int32_t condition_begin = l.num_text;
  const int32_t condition_end = static_cast<int32_t>(audio_start_wide);
  for (uint32_t i = 0; i < condition_video; ++i)
    if (c.indices.video[i] < condition_begin || c.indices.video[i] >= condition_end)
      throw std::invalid_argument("Vulkan H3 denoise: video anchor leaves condition interval");
  for (uint32_t i = 0; i < condition_audio; ++i)
    if (c.indices.audio[i] < condition_begin || c.indices.audio[i] >= condition_end)
      throw std::invalid_argument("Vulkan H3 denoise: audio anchor leaves condition interval");
  for (uint32_t i = 0; i < target_audio; ++i)
    if (c.indices.audio[condition_audio + i] != static_cast<int32_t>(audio_start_wide + i))
      throw std::invalid_argument("Vulkan H3 denoise: generated audio is not contiguous");
  for (uint32_t i = 0; i < target_video; ++i)
    if (c.indices.video[condition_video + i] != static_cast<int32_t>(video_start_wide + i))
      throw std::invalid_argument("Vulkan H3 denoise: generated video is not contiguous");
  for (double position : c.position_ids)
    if (!std::isfinite(position))
      throw std::invalid_argument("Vulkan H3 denoise: non-finite position");
}

} // namespace

struct ExactH3Denoiser::Impl {
  struct State {
    dit::AdaLNTable table;
    std::shared_ptr<const dit::Hyperflow> hyperflow;
    ExactH3Transformer transformer;
    DeviceTensor video;
    DeviceTensor audio;
    DeviceTensor video_velocity;
    DeviceTensor audio_velocity;
    DeviceTensor video_result;
    DeviceTensor audio_result;
    DeviceTensor selectors;
    DeviceTensor code;
    DeviceTensor cosine;
    DeviceTensor sine;
    DeviceTensor video_timestep_indices;
    DeviceTensor audio_timestep_indices;
    DeviceTensor video_row_indices;
    DeviceTensor audio_row_indices;
    H3AttentionRanges ranges;
    bool capstone_appended = false;
    bool keyframes_released = false;
    std::vector<float> keyframes;
  };

  TensorContext* context = nullptr;
  ExactH3DenoiseConfig config;
  std::unique_ptr<State> state;
  bool ready = false;
  bool running = false;

  Impl(TensorContext& owner, ExactH3DenoiseConfig value)
      : context(&owner), config(std::move(value)) {
  }
  void resize_keyframes(bool release) {
    auto& s = *state;
    if (s.keyframes_released == release)
      return;
    auto packed = release
        ? dit::release_video_keyframes(config.layout, config.indices, config.position_ids, config.keyframe_rows)
        : dit::Ref2VAPackedSequence{config.layout, config.indices, config.position_ids};
    const size_t first = size_t(config.layout.num_condition_video - config.keyframe_rows) * config.transformer.video_dim;
    const size_t count = size_t(config.keyframe_rows) * config.transformer.video_dim;
    std::vector<float> rows(s.video.layout().elements());
    context->download(s.video, rows.data(), rows.size());
    if (release) {
      s.keyframes.assign(rows.begin() + first, rows.begin() + first + count);
      rows.erase(rows.begin() + first, rows.begin() + first + count);
    } else {
      rows.insert(rows.begin() + first, s.keyframes.begin(), s.keyframes.end());
    }
    auto tiles = config.transformer.main.block.vsa_tiles;
    if (tiles)
      tiles = std::make_shared<dit::VsaTiles>(dit::build_vsa_tiles(packed.layout,
          config.transformer.pdd_steps > 1 ? 128 : 64, config.transformer.pdd_steps > 1 ? 10 : 5));
    s.transformer.resize_video_context(uint32_t(packed.indices.video.size()), tiles,
                                       release ? -config.keyframe_rows : config.keyframe_rows);
    s.video = context->allocate(matrix(packed.indices.video.size(), config.transformer.video_dim));
    context->upload(s.video, rows.data(), rows.size());
    s.selectors = context->allocate(vector(packed.layout.total_rows()), ScalarType::kInt32);
    const auto rope = dit::build_h3_rope_tables(packed.position_ids, 10000.f, 16);
    s.cosine = context->allocate(matrix(rope.rows, 96));
    s.sine = context->allocate(matrix(rope.rows, 96));
    context->upload(s.cosine, rope.cosine.data(), rope.cosine.size());
    context->upload(s.sine, rope.sine.data(), rope.sine.size());
    s.video_row_indices = context->allocate(vector(packed.indices.video.size()), ScalarType::kInt32);
    context->upload_bytes(s.video_row_indices, packed.indices.video.data(), packed.indices.video.size() * sizeof(int32_t));
    if (!packed.indices.audio.empty())
      context->upload_bytes(s.audio_row_indices, packed.indices.audio.data(), packed.indices.audio.size() * sizeof(int32_t));
    s.ranges = {};
    if (config.attention_band) {
      const auto band = dit::build_banded_key_ranges(packed.layout, config.attention_band, 128, 64);
      s.ranges = H3AttentionRanges::create(*context, packed.layout.total_rows(), band.ranges.data(),
                                          static_cast<uint32_t>(band.ranges.size()));
    }
    s.keyframes_released = release;
  }
  void resize_context(bool append) {
    auto& s = *state;
    if (append == s.capstone_appended)
      return;
    auto layout = config.layout;
    auto indices = config.indices;
    auto positions = config.position_ids;
    if (append)
      dit::append_video_context(layout, indices, positions);
    const uint32_t rows = static_cast<uint32_t>(indices.video.size());
    std::vector<float> video(uint64_t(rows) * config.transformer.video_dim);
    std::vector<float> old_video(s.video.layout().elements());
    context->download(s.video, old_video.data(), old_video.size());
    std::copy_n(old_video.begin(), std::min(video.size(), old_video.size()), video.begin());
    if (append)
      std::copy(config.continuation->capstone.begin(), config.continuation->capstone.end(),
                video.end() - config.continuation->capstone.size());
    auto tiles = config.transformer.main.block.vsa_tiles;
    if (append && tiles)
      tiles = std::make_shared<dit::VsaTiles>(dit::build_vsa_tiles(layout,
          config.transformer.pdd_steps > 1 ? 128 : 64, config.transformer.pdd_steps > 1 ? 10 : 5));
    s.transformer.resize_video_context(rows, tiles);
    s.video = context->allocate(matrix(rows, config.transformer.video_dim));
    context->upload(s.video, video.data(), video.size());
    s.selectors = context->allocate(vector(layout.total_rows()), ScalarType::kInt32);
    const auto rope = dit::build_h3_rope_tables(positions, 10000.f, 16);
    s.cosine = context->allocate(matrix(rope.rows, 96));
    s.sine = context->allocate(matrix(rope.rows, 96));
    context->upload(s.cosine, rope.cosine.data(), rope.cosine.size());
    context->upload(s.sine, rope.sine.data(), rope.sine.size());
    s.video_row_indices = context->allocate(vector(rows), ScalarType::kInt32);
    context->upload_bytes(s.video_row_indices, indices.video.data(), indices.video.size() * sizeof(int32_t));
    s.ranges = {};
    if (config.attention_band) {
      const auto band = dit::build_banded_key_ranges(layout, config.attention_band, 128, 64);
      s.ranges = H3AttentionRanges::create(*context, layout.total_rows(), band.ranges.data(),
                                          static_cast<uint32_t>(band.ranges.size()));
    }
    s.capstone_appended = append;
  }
};

ExactH3Denoiser::ExactH3Denoiser() = default;
ExactH3Denoiser::~ExactH3Denoiser() = default;

ExactH3Denoiser::ExactH3Denoiser(std::shared_ptr<Impl> impl) : impl_(std::move(impl)) {
}

ExactH3Denoiser::ExactH3Denoiser(ExactH3Denoiser&&) noexcept = default;
ExactH3Denoiser& ExactH3Denoiser::operator=(ExactH3Denoiser&&) noexcept = default;

ExactH3Denoiser ExactH3Denoiser::create(TensorContext& context,
                                        const ExactH3DenoiseConfig& config) {
  auto resolved = config;
  if (resolved.continuation)
    resolved.transformer.main.block.timesteps +=
        static_cast<uint32_t>(resolved.continuation->context_noise_scales.size());
  if (resolved.transformer.main.block.loras && resolved.transformer.main.block.loras->hyperflow())
    resolved.transformer.main.block.adaln_rank = resolved.transformer.main.block.loras->hyperflow()->rank();
  validate_config(resolved);
  return ExactH3Denoiser(std::make_shared<Impl>(context, resolved));
}

void ExactH3Denoiser::load(const SafeTensors& checkpoint) {
  if (!impl_)
    throw std::logic_error("Vulkan H3 denoise: empty object");
  if (loaded())
    throw std::logic_error("Vulkan H3 denoise: unload before load");
  auto next = std::make_unique<Impl::State>();
  next->table.load(checkpoint);
  const auto* loras = impl_->config.transformer.main.block.loras;
  next->hyperflow = loras ? loras->hyperflow() : nullptr;
  const auto rank = impl_->config.transformer.main.block.adaln_rank;
  if ((!next->hyperflow && rank != uint32_t(next->table.rank())) ||
      (next->hyperflow && next->table.rank() != dit::AdaLNTable::kRank))
    throw std::invalid_argument("Vulkan H3: AdaLN table rank disagrees with configuration");
  if (next->table.rank() != dit::AdaLNTable::kRank &&
      (impl_->config.motion_cache.active() || (loras && loras->projection_count())))
    throw std::invalid_argument("Vulkan H3: rank-16 modulation does not support adapters or caches");
  next->transformer = ExactH3Transformer::create(*impl_->context, impl_->config.transformer);
  next->transformer.load(checkpoint);
  try {
    const auto& c = impl_->config;
    TensorContext& context = *impl_->context;
    next->video = context.allocate(matrix(c.transformer.video_rows, c.transformer.video_dim));
    const bool has_audio = c.transformer.audio_rows != 0;
    if (has_audio) {
      next->audio = context.allocate(matrix(c.transformer.audio_rows, c.transformer.audio_dim));
    }
    const uint32_t video_output = c.transformer.video_output_rows ? c.transformer.video_output_rows
                                                                  : c.transformer.video_rows;
    const uint32_t audio_output = c.transformer.audio_output_rows ? c.transformer.audio_output_rows
                                                                  : c.transformer.audio_rows;
    next->video_velocity = context.allocate(matrix(video_output, c.transformer.video_dim));
    if (has_audio) {
      next->audio_velocity = context.allocate(matrix(audio_output, c.transformer.audio_dim));
    }
    const bool conditioned = c.layout.num_condition_video != 0 || c.layout.num_condition_audio != 0;
    if (conditioned) {
      next->video_result = context.allocate(matrix(video_output, c.transformer.video_dim));
      if (has_audio) {
        next->audio_result = context.allocate(matrix(audio_output, c.transformer.audio_dim));
      }
    }
    next->selectors =
        context.allocate(vector(c.transformer.main.block.sequence), ScalarType::kInt32);
    next->code =
        context.allocate(matrix(c.transformer.main.block.timesteps, c.transformer.main.block.adaln_rank));
    const dit::H3RopeTables rope = dit::build_h3_rope_tables(c.position_ids, 10000.0f, 16);
    if (rope.rows != c.transformer.main.block.sequence ||
        rope.cosine.size() != static_cast<size_t>(rope.rows) * 96 ||
        rope.sine.size() != rope.cosine.size())
      throw std::runtime_error("Vulkan H3 denoise: invalid canonical RoPE table");
    next->cosine = context.allocate(matrix(rope.rows, 96));
    next->sine = context.allocate(matrix(rope.rows, 96));
    next->video_timestep_indices = context.allocate(vector(video_output), ScalarType::kInt32);
    if (has_audio) {
      next->audio_timestep_indices = context.allocate(vector(audio_output), ScalarType::kInt32);
    }
    if (conditioned) {
      next->video_row_indices =
          context.allocate(vector(c.transformer.video_rows), ScalarType::kInt32);
      if (has_audio) {
        next->audio_row_indices =
            context.allocate(vector(c.transformer.audio_rows), ScalarType::kInt32);
      }
      context.upload_transient_bytes(next->video_row_indices, c.indices.video.data(),
                                     c.indices.video.size() * sizeof(int32_t));
      if (has_audio) {
        context.upload_transient_bytes(next->audio_row_indices, c.indices.audio.data(),
                                       c.indices.audio.size() * sizeof(int32_t));
      }
    }
    context.upload_transient(next->cosine, rope.cosine.data(), rope.cosine.size());
    context.upload_transient(next->sine, rope.sine.data(), rope.sine.size());
    if (c.attention_band > 0 || !c.attention_ranges.empty()) {
      std::vector<int32_t> range_values = c.attention_ranges;
      if (range_values.empty()) {
        const dit::BandedKeyRanges band =
            dit::build_banded_key_ranges(c.layout, c.attention_band, 128, 64);
        range_values = band.ranges;
      }
      next->ranges =
          H3AttentionRanges::create(context, c.transformer.main.block.sequence, range_values.data(),
                                    static_cast<uint32_t>(range_values.size()));
    }
  } catch (...) {
    next->transformer.unload();
    throw;
  }
  impl_->state = std::move(next);
  impl_->ready = false;
}

void ExactH3Denoiser::unload() noexcept {
  if (!impl_ || impl_->running)
    return;
  impl_->state.reset();
  try {
    impl_->context->collect();
  } catch (...) {
  }
  impl_->ready = false;
}

bool ExactH3Denoiser::loaded() const noexcept {
  return impl_ && impl_->state && impl_->state->transformer.loaded();
}

bool ExactH3Denoiser::prepared() const noexcept {
  return loaded() && impl_->ready && impl_->state->transformer.text_prepared();
}

const ExactH3DenoiseConfig& ExactH3Denoiser::config() const noexcept {
  return impl_->config;
}

void ExactH3Denoiser::prepare(const float* prompt, uint64_t prompt_elements,
                              const float* video_rows, uint64_t video_elements,
                              const float* audio_rows, uint64_t audio_elements,
                              const H3TransformerTextReplayTaps* taps) {
  if (!loaded())
    throw std::logic_error("Vulkan H3 denoise: not loaded");
  if (impl_->running)
    throw std::logic_error("Vulkan H3 denoise: run is active");
  impl_->resize_context(false);
  impl_->resize_keyframes(false);
  const auto& c = impl_->config.transformer;
  const uint64_t expected_prompt = uint64_t(c.text_rows) * c.text_dim;
  const uint64_t expected_video = uint64_t(c.video_rows) * c.video_dim;
  const uint64_t expected_audio = uint64_t(c.audio_rows) * c.audio_dim;
  if (prompt_elements != expected_prompt || video_elements != expected_video ||
      audio_elements != expected_audio || !finite_span(prompt, prompt_elements) ||
      !finite_span(video_rows, video_elements) || !finite_span(audio_rows, audio_elements))
    throw std::invalid_argument("Vulkan H3 denoise: invalid prepare inputs");
  Impl::State& s = *impl_->state;
  const uint32_t condition_video = static_cast<uint32_t>(impl_->config.layout.num_condition_video);
  const uint32_t condition_audio = static_cast<uint32_t>(impl_->config.layout.num_condition_audio);
  const uint32_t video_output = c.video_output_rows ? c.video_output_rows : c.video_rows;
  const uint32_t audio_output = c.audio_output_rows ? c.audio_output_rows : c.audio_rows;
  DeviceTensor prompt_tensor = impl_->context->allocate(matrix(c.text_rows, c.text_dim));
  std::vector<TensorUpload> base_uploads{{&prompt_tensor, prompt, prompt_elements * sizeof(float)},
                                         {&s.video, video_rows, video_elements * sizeof(float)}};
  if (expected_audio != 0) {
    base_uploads.push_back({&s.audio, audio_rows, audio_elements * sizeof(float)});
  }
  impl_->context->upload_batch(base_uploads.data(), static_cast<uint32_t>(base_uploads.size()));
  if (condition_video != 0 || condition_audio != 0) {
    std::vector<TensorUpload> result_uploads{
        {&s.video_result, video_rows + uint64_t(condition_video) * c.video_dim,
         uint64_t(video_output) * c.video_dim * sizeof(float)}};
    if (expected_audio != 0) {
      result_uploads.push_back({&s.audio_result,
                                audio_rows + uint64_t(condition_audio) * c.audio_dim,
                                uint64_t(audio_output) * c.audio_dim * sizeof(float)});
    }
    impl_->context->upload_batch(result_uploads.data(),
                                 static_cast<uint32_t>(result_uploads.size()));
  }
  s.transformer.prepare_text(prompt_tensor, taps);
  impl_->ready = true;
}

ExactH3DenoiseResult ExactH3Denoiser::run(const sampler::FlowScheduler& video,
                                          const sampler::FlowScheduler& audio,
                                          const ExactH3DenoiseProgress& progress,
                                          const ExactH3DenoiseBoundary& boundary,
                                          const H3TransformerForwardReplayTaps* taps,
                                          const std::function<void(int, const std::vector<float>&)>& preview) {
  if (!prepared())
    throw std::logic_error("Vulkan H3 denoise: not prepared");
  if (impl_->running)
    throw std::logic_error("Vulkan H3 denoise: run is active");
  impl_->resize_context(false);
  impl_->resize_keyframes(false);
  const bool renoise = video.sampler() == sampler::SamplerKind::kRenoise;
  const bool stochastic = sampler::stochastic_sampler(video.sampler());
  if (video.sampler() != audio.sampler() ||
      (!stochastic && video.sampler() != sampler::SamplerKind::kEuler))
    throw std::invalid_argument(
        "Vulkan H3 denoise: requires matching Euler, re-noising or ER-SDE samplers");
  if (stochastic && impl_->config.motion_cache.active())
    throw std::invalid_argument(
        "Vulkan H3 denoise: stochastic sampling does not support MotionCache");
  if (video.num_steps() == 0 || audio.num_steps() == 0 ||
      video.timesteps().size() != video.sigmas().size() - 1 ||
      audio.timesteps().size() != audio.sigmas().size() - 1)
    throw std::invalid_argument("Vulkan H3 denoise: incompatible schedules");
  const auto schedule = sampler::joint_schedule(video.num_steps(), audio.num_steps());
  if (video.num_steps() != audio.num_steps() &&
      (impl_->config.motion_cache.active() || impl_->config.pin_target_audio ||
       impl_->config.layout.num_audio_rows == 0))
    throw std::invalid_argument(
        "Vulkan H3 denoise: independent audio steps require generated audio without MotionCache");

  struct RunGuard {
    bool& value;

    ~RunGuard() {
      value = false;
    }
  } guard{impl_->running};

  impl_->running = true;

  Impl::State& s = *impl_->state;
  const auto& c = impl_->config;
  const uint32_t code_rows = c.transformer.main.block.timesteps;
  const bool has_capstone = c.continuation && !c.continuation->capstone.empty();
  if (has_capstone && size_t(c.continuation->capstone_start_step) >= video.num_steps())
    throw std::invalid_argument("Vulkan H3: Capstone delay exceeds video updates");
  if (c.continuation && (c.inpaint || c.pin_target_audio || c.motion_cache.active()))
    throw std::invalid_argument(
        "Vulkan H3 denoise: locked overlap is incompatible with image editing, pinned audio or MotionCache");
  uint32_t condition_video = static_cast<uint32_t>(c.layout.num_condition_video);
  const uint32_t condition_audio = static_cast<uint32_t>(c.layout.num_condition_audio);
  const uint32_t video_output =
      c.transformer.video_output_rows ? c.transformer.video_output_rows : c.transformer.video_rows;
  const uint32_t audio_output =
      c.transformer.audio_output_rows ? c.transformer.audio_output_rows : c.transformer.audio_rows;
  const bool has_audio = c.transformer.audio_rows != 0;
  const bool refine = c.inpaint && c.inpaint->langevin_steps > 0;
  if (refine && (has_audio || c.motion_cache.active()))
    throw std::invalid_argument("Langevin refinement requires still-image sampling without caches");
  if (c.pin_target_video && (c.pin_target_audio || c.layout.num_audio_rows == 0 ||
                             c.continuation || c.inpaint || c.sampling_effect || preview || s.hyperflow))
    throw std::invalid_argument("audio refinement requires generated audio without editing constraints");
  if (c.pin_target_audio && c.layout.num_audio_rows == 0)
    throw std::invalid_argument("Vulkan H3 denoise: pinned target audio needs target rows");
  std::vector<float> code(uint64_t(code_rows) * c.transformer.main.block.adaln_rank);
  std::vector<int32_t> video_indices(video_output);
  std::vector<int32_t> audio_indices(audio_output);
  ExactH3DenoiseResult result;
  const uint32_t steps = static_cast<uint32_t>(schedule.size());
  const uint32_t limit = static_cast<uint32_t>(c.range.limit(schedule));
  const bool conditioned = condition_video != 0 || condition_audio != 0;
  auto video_host = video, audio_host = audio;
  video_host.reset();
  audio_host.reset();
  std::vector<float> renoise_rows, renoise_velocity, renoise_noise;
  if (stochastic) {
    const size_t count = std::max(uint64_t(video_output) * c.transformer.video_dim,
                                  uint64_t(audio_output) * c.transformer.audio_dim);
    renoise_rows.resize(count);
    renoise_velocity.resize(count);
    renoise_noise.resize(count);
  }
  std::vector<float> edited_video;
  ContinuationConstraint overlap;
  std::vector<float> overlap_video, overlap_audio;
  const auto constrain = [&](DeviceTensor& state, const LatentPrefixConstraint& constraint,
                             std::vector<float>& rows, float sigma, int completed_steps = 0) {
    impl_->context->download(state, rows.data(), rows.size());
    constraint.apply(rows.data(), rows.size(), sigma, completed_steps);
    impl_->context->upload(state, rows.data(), rows.size());
  };
  if (c.continuation) {
    overlap = *c.continuation;
    overlap_video.resize(uint64_t(video_output) * c.transformer.video_dim);
    overlap_audio.resize(uint64_t(audio_output) * c.transformer.audio_dim);
    DeviceTensor& vs = conditioned ? s.video_result : s.video;
    DeviceTensor& as = conditioned ? s.audio_result : s.audio;
    impl_->context->download(vs, overlap_video.data(), overlap_video.size());
    impl_->context->download(as, overlap_audio.data(), overlap_audio.size());
    overlap.video.capture_noise(overlap_video.data(), overlap_video.size());
    overlap.audio.capture_noise(overlap_audio.data(), overlap_audio.size());
    // Validate both modalities before mutating either prepared state.
    overlap.video.apply(overlap_video.data(), overlap_video.size(), video.sigmas().front());
    overlap.audio.apply(overlap_audio.data(), overlap_audio.size(), audio.sigmas().front());
    impl_->context->upload(vs, overlap_video.data(), overlap_video.size());
    impl_->context->upload(as, overlap_audio.data(), overlap_audio.size());
  }
  if (c.inpaint) {
    c.inpaint->validate(uint64_t(video_output) * c.transformer.video_dim);
    edited_video = c.inpaint->initial(video.sigmas().front());
    impl_->context->upload(conditioned ? s.video_result : s.video, edited_video.data(),
                           edited_video.size());
  }
  dit::MotionCache motion(c.motion_cache, c.layout, c.transformer.video_dim,
                          c.transformer.audio_dim, steps, video.shift(), c.pin_target_audio);
  std::vector<float> motion_video, motion_audio, motion_vv, motion_av;
  std::vector<float> effect_rows, effect_velocity, effect_modified, effect_prediction;
  if (motion.enabled()) {
    motion_video.resize(uint64_t(video_output) * c.transformer.video_dim);
    motion_audio.resize(uint64_t(audio_output) * c.transformer.audio_dim);
    motion_vv.resize(motion_video.size());
    motion_av.resize(motion_audio.size());
  }
  const auto released = c.keyframe_rows
      ? dit::release_video_keyframes(c.layout, c.indices, c.position_ids, c.keyframe_rows)
      : dit::Ref2VAPackedSequence{};
  for (uint32_t step = static_cast<uint32_t>(c.range.begin); step < limit; ++step) {
    if (c.transformer.main.block.veda)
      c.transformer.main.block.veda->step = static_cast<int>(step);
    const auto& update_step = schedule[step];
    const bool tack = has_capstone && update_step.video >= size_t(c.continuation->capstone_start_step);
    if (tack)
      impl_->resize_context(true);
    const float video_t = c.pin_target_video ? 1.0f : video.timesteps()[update_step.video];
    if (c.keyframe_rows && video.sigmas()[update_step.video] < c.keyframe_until)
      impl_->resize_keyframes(true);
    const auto& active_layout = s.keyframes_released ? released.layout : c.layout;
    const auto& active_indices = s.keyframes_released ? released.indices : c.indices;
    condition_video = static_cast<uint32_t>(active_layout.num_condition_video);
    const float audio_t = c.pin_target_audio ? 1.0f : audio.timesteps()[update_step.audio];
    dit::RowTimesteps row = s.hyperflow
        ? dit::build_hyperflow_timesteps(active_layout, active_indices, video_t,
            1.f - video.sigmas()[update_step.video + 1], audio_t,
            c.pin_target_audio ? 1.f : 1.f - audio.sigmas()[update_step.audio + 1])
        : conditioned ? dit::build_row_timesteps(active_layout, active_indices, video_t, audio_t,
                                               std::max(video_t, 0.999f), 1.0f)
                    : dit::build_row_timesteps(active_layout, active_indices, video_t, audio_t);
    if (c.continuation)
      overlap.prepare_context_call(nullptr, 0, c.layout, c.indices, row,
                                   video.sigmas()[update_step.video],
                                   video.sigmas()[update_step.video + 1], c.transformer.video_dim);
    if (tack)
      dit::append_clean_video_timesteps(row, c.layout.rows_per_frame());
    if (row.unique.empty() || row.unique.size() > code_rows ||
        row.adaln.size() != s.transformer.config().main.block.sequence)
      throw std::runtime_error("Vulkan H3 denoise: invalid row timestep plan");
    if (s.hyperflow) code = s.hyperflow->code(row, code_rows);
    else for (uint32_t t = 0; t < code_rows; ++t) {
      const float value = row.unique[std::min<size_t>(t, row.unique.size() - 1)];
      const auto selected = s.table.lookup_code(value);
      std::copy(selected.begin(), selected.end(),
                code.begin() + uint64_t(t) * c.transformer.main.block.adaln_rank);
    }
    for (uint32_t i = 0; i < video_output; ++i)
      video_indices[i] = row.indices[static_cast<size_t>(active_indices.video[condition_video + i])];
    for (uint32_t i = 0; i < audio_output; ++i)
      audio_indices[i] = row.indices[static_cast<size_t>(active_indices.audio[condition_audio + i])];
    std::vector<TensorUpload> controls{
        {&s.selectors, row.adaln.data(), row.adaln.size() * sizeof(int32_t)},
        {&s.code, code.data(), code.size() * sizeof(float)},
        {&s.video_timestep_indices, video_indices.data(), video_indices.size() * sizeof(int32_t)}};
    if (has_audio) {
      controls.push_back({&s.audio_timestep_indices, audio_indices.data(),
                          audio_indices.size() * sizeof(int32_t)});
    }
    impl_->context->upload_batch(controls.data(), static_cast<uint32_t>(controls.size()));

    const float video_sigma = 1.0f - video_t;
    const float audio_sigma = 1.0f - audio_t;
    const float video_ratio =
        video.sigmas()[update_step.video + 1] / video.sigmas()[update_step.video];
    const float audio_ratio =
        audio.sigmas()[update_step.audio + 1] / audio.sigmas()[update_step.audio];
    bool compute = true;
    if (motion.enabled()) {
      impl_->context->download(conditioned ? s.video_result : s.video, motion_video.data(),
                               motion_video.size());
      if (has_audio)
        impl_->context->download(conditioned ? s.audio_result : s.audio, motion_audio.data(),
                                 motion_audio.size());
      compute = motion.should_compute(step, video_sigma, motion_video.data(), motion_audio.data());
      if (!compute) {
        motion.reuse(motion_video.data(), motion_audio.data(), motion_vv.data(), motion_av.data());
        impl_->context->upload(s.video_velocity, motion_vv.data(), motion_vv.size());
        if (has_audio)
          impl_->context->upload(s.audio_velocity, motion_av.data(), motion_av.size());
      }
    }
    DeviceTensor& video_state = conditioned ? s.video_result : s.video;
    if (refine) {
      impl_->context->download(video_state, edited_video.data(), edited_video.size());
      const bool completed = c.inpaint->refine(
          edited_video.data(), edited_video.size(), video.sigmas()[update_step.video], c.seed, step,
          [&](const float* candidate, float* velocity) {
            impl_->context->upload(video_state, candidate, edited_video.size());
            auto inner_batch = impl_->context->begin_batch();
            inner_batch.require_operator_capacity(required_step_operators(taps));
            if (conditioned)
              inner_batch.copy_rows(s.video_result, s.video, 0, condition_video, video_output);
            s.transformer.record_forward(
                inner_batch, s.video, s.audio, s.selectors, s.code, s.cosine, s.sine,
                s.video_timestep_indices, s.audio_timestep_indices, s.video_velocity, s.audio_velocity,
                s.ranges ? &s.ranges : nullptr, taps, conditioned ? &s.video_row_indices : nullptr,
                nullptr, dit::pdd_step(c.transformer.pdd_steps, video_t));
            inner_batch.submit().wait();
            impl_->context->download(s.video_velocity, velocity, edited_video.size());
            ++result.steps_computed;
            return !progress || progress(step, steps);
          });
      impl_->context->upload(video_state, edited_video.data(), edited_video.size());
      if (!completed) {
        result.cancelled = true;
        break;
      }
    }
    TensorBatch batch = impl_->context->begin_batch();
    batch.require_operator_capacity(required_step_operators(taps));
    if (conditioned) {
      batch.copy_rows(s.video_result, s.video, 0, condition_video, video_output);
      if (!overlap.context_noise_scales.empty()) {
        const uint32_t held = static_cast<uint32_t>(overlap.context_noise_scales.size()) * c.layout.rows_per_frame();
        batch.copy_rows(s.video_result, s.video, 0, condition_video - held, held);
      }
      if (has_audio) {
        batch.copy_rows(s.audio_result, s.audio, 0, condition_audio, audio_output);
      }
    }
    if (compute)
      s.transformer.record_forward(
          batch, s.video, s.audio, s.selectors, s.code, s.cosine, s.sine, s.video_timestep_indices,
          s.audio_timestep_indices, s.video_velocity, s.audio_velocity,
          s.ranges ? &s.ranges : nullptr, taps, conditioned ? &s.video_row_indices : nullptr,
          conditioned && has_audio ? &s.audio_row_indices : nullptr,
          dit::pdd_step(c.transformer.pdd_steps, video_t));
    if (motion.enabled() && compute) {
      batch.submit().wait();
      impl_->context->download(s.video_velocity, motion_vv.data(), motion_vv.size());
      if (has_audio)
        impl_->context->download(s.audio_velocity, motion_av.data(), motion_av.size());
      motion.update(video_sigma, motion_video.data(), motion_audio.data(), motion_vv.data(),
                    motion_av.data());
      batch = impl_->context->begin_batch();
    }
    if (compute)
      ++result.steps_computed;
    else
      ++result.steps_skipped;
    if (c.sampling_effect) {
      batch.submit().wait();
      const auto apply = [&](bool is_video) {
        const auto& scheduler = is_video ? video : audio;
        SamplingStep info;
        info.modality = is_video ? 0 : 1;
        info.step = static_cast<int>(is_video ? update_step.video : update_step.audio);
        info.total_steps = static_cast<int>(scheduler.num_steps());
        info.evaluation = static_cast<int>(step);
        info.sigma = is_video ? video_sigma : audio_sigma;
        info.sigma_next = scheduler.sigmas()[info.step + 1];
        info.frames = is_video ? c.layout.num_latent_frames : 0;
        info.height = is_video ? c.layout.latent_height : 0;
        info.width = is_video ? c.layout.latent_width : 0;
        info.row_width = is_video ? c.transformer.video_dim : c.transformer.audio_dim;
        info.count = is_video ? uint64_t(video_output) * c.transformer.video_dim
                              : uint64_t(audio_output) * c.transformer.audio_dim;
        effect_rows.resize(info.count);
        effect_velocity.resize(info.count);
        DeviceTensor& state = is_video ? video_state : (conditioned ? s.audio_result : s.audio);
        DeviceTensor& velocity = is_video ? s.video_velocity : s.audio_velocity;
        impl_->context->download(state, effect_rows.data(), info.count);
        impl_->context->download(velocity, effect_velocity.data(), info.count);
        info.latent = effect_rows.data();
        if (!apply_sampling_effect(c.sampling_effect, info, effect_velocity.data(), effect_modified,
                                   effect_prediction))
          return false;
        impl_->context->upload(velocity, effect_modified.data(), info.count);
        return true;
      };
      if ((update_step.advance_video && !apply(true)) ||
          (update_step.advance_audio && has_audio && !c.pin_target_audio && !apply(false))) {
        result.cancelled = true;
        break;
      }
      batch = impl_->context->begin_batch();
    }
    if (preview && update_step.advance_video) {
      batch.submit().wait();
      const size_t count = size_t(video_output) * c.transformer.video_dim;
      std::vector<float> clean(count), velocity(count);
      impl_->context->download(video_state, clean.data(), count);
      impl_->context->download(s.video_velocity, velocity.data(), count);
      for (size_t j = 0; j < count; ++j) clean[j] += video_sigma * velocity[j];
      preview(static_cast<int>(step), clean);
      batch = impl_->context->begin_batch();
    }
    // A zero Euler ratio writes x0 directly, while audio still advances to
    // its original next sigma. No low-resolution noise draw is needed.
    const bool handoff = step + 1 == limit && limit < steps;
    if (handoff)
      batch.dit_euler_step_f32(video_state, s.video_velocity,
                               renoise ? video.sigmas()[update_step.video] : video_sigma, 0.f);
    if (stochastic) {
      batch.submit().wait();
      const auto update = [&](DeviceTensor& state, DeviceTensor& velocity,
                              sampler::FlowScheduler& scheduler, sampler::NoiseStream stream,
                              size_t count, size_t modality_step) {
        impl_->context->download(state, renoise_rows.data(), count);
        impl_->context->download(velocity, renoise_velocity.data(), count);
        if (modality_step + 1 < scheduler.num_steps())
          sampler::fill_renoise_normal(c.seed, static_cast<int>(modality_step), stream,
                                       renoise_noise.data(), count);
        scheduler.step(static_cast<int>(modality_step), renoise_rows.data(),
                       renoise_velocity.data(), count, renoise_rows.data(), renoise_noise.data());
        // Apply before the shared noise buffer is reused for audio.
        if (c.inpaint && stream == sampler::NoiseStream::kVideoLatents)
          c.inpaint->apply(renoise_rows.data(), count, scheduler.sigmas()[modality_step + 1],
                           renoise ? renoise_noise.data() : nullptr);
        impl_->context->upload(state, renoise_rows.data(), count);
      };
      if (update_step.advance_video && !c.pin_target_video && !handoff)
        update(video_state, s.video_velocity, video_host, sampler::NoiseStream::kVideoLatents,
               uint64_t(video_output) * c.transformer.video_dim, update_step.video);
      if (update_step.advance_audio && has_audio && !c.pin_target_audio)
        update(conditioned ? s.audio_result : s.audio, s.audio_velocity, audio_host,
               sampler::NoiseStream::kAudioLatents,
               uint64_t(audio_output) * c.transformer.audio_dim, update_step.audio);
    } else {
      if (update_step.advance_video && !c.pin_target_video && !handoff)
        batch.dit_euler_step_f32(video_state, s.video_velocity, video_sigma, video_ratio);
      if (update_step.advance_audio && has_audio && !c.pin_target_audio) {
        DeviceTensor& audio_state = conditioned ? s.audio_result : s.audio;
        batch.dit_euler_step_f32(audio_state, s.audio_velocity, audio_sigma, audio_ratio);
      }
      batch.submit().wait();
    }
    result.steps_completed = step + 1;
    if (c.continuation) {
      if (update_step.advance_video)
        constrain(video_state, overlap.video, overlap_video, video.sigmas()[update_step.video + 1],
                  static_cast<int>(update_step.video + 1));
      if (update_step.advance_audio)
        constrain(conditioned ? s.audio_result : s.audio, overlap.audio, overlap_audio,
                  audio.sigmas()[update_step.audio + 1]);
    }
    if (c.inpaint && !stochastic && update_step.advance_video) {
      impl_->context->download(video_state, edited_video.data(), edited_video.size());
      c.inpaint->apply(edited_video.data(), edited_video.size(),
                       video.sigmas()[update_step.video + 1]);
      impl_->context->upload(video_state, edited_video.data(), edited_video.size());
    }
    if (boundary) {
      result.video_rows.resize(uint64_t(video_output) * c.transformer.video_dim);
      result.audio_rows.resize(uint64_t(audio_output) * c.transformer.audio_dim);
      impl_->context->download(video_state, result.video_rows.data(), result.video_rows.size());
      if (has_audio) {
        DeviceTensor& audio_state = conditioned ? s.audio_result : s.audio;
        impl_->context->download(audio_state, result.audio_rows.data(), result.audio_rows.size());
      }
      boundary(step, result.video_rows, result.audio_rows);
    }
    if (progress && !progress(step, steps)) {
      result.cancelled = true;
      break;
    }
  }
  result.video_rows.resize(uint64_t(video_output) * c.transformer.video_dim);
  result.audio_rows.resize(uint64_t(audio_output) * c.transformer.audio_dim);
  DeviceTensor& final_video = conditioned ? s.video_result : s.video;
  impl_->context->download(final_video, result.video_rows.data(), result.video_rows.size());
  if (has_audio) {
    DeviceTensor& final_audio = conditioned ? s.audio_result : s.audio;
    impl_->context->download(final_audio, result.audio_rows.data(), result.audio_rows.size());
  }
  if (c.continuation)
    c.continuation->restore_video(result.video_rows);
  return result;
}

uint64_t ExactH3Denoiser::persistent_bytes() const noexcept {
  return loaded() ? impl_->state->transformer.persistent_bytes() : 0;
}

std::vector<float> ExactH3Denoiser::video_hidden_states() const {
  if (!loaded()) throw std::logic_error("Vulkan H3: denoiser not loaded");
  return impl_->state->transformer.video_hidden_states();
}

uint64_t ExactH3Denoiser::scratch_bytes() const noexcept {
  if (!loaded())
    return 0;
  const Impl::State& s = *impl_->state;
  uint64_t total = s.transformer.scratch_bytes();
  for (const DeviceTensor* tensor :
       {&s.video, &s.audio, &s.video_velocity, &s.audio_velocity, &s.video_result, &s.audio_result,
        &s.selectors, &s.code, &s.cosine, &s.sine, &s.video_timestep_indices,
        &s.audio_timestep_indices, &s.video_row_indices, &s.audio_row_indices}) {
    const uint64_t bytes = tensor_bytes(*tensor);
    if (bytes > std::numeric_limits<uint64_t>::max() - total)
      return std::numeric_limits<uint64_t>::max();
    total += bytes;
  }
  const uint64_t range_bytes = s.ranges.resident_bytes();
  if (range_bytes > std::numeric_limits<uint64_t>::max() - total)
    return std::numeric_limits<uint64_t>::max();
  total += range_bytes;
  return total;
}

uint64_t ExactH3Denoiser::peak_device_bytes() const noexcept {
  const uint64_t persistent = persistent_bytes();
  const uint64_t scratch = scratch_bytes();
  return scratch > std::numeric_limits<uint64_t>::max() - persistent
             ? std::numeric_limits<uint64_t>::max()
             : persistent + scratch;
}

uint32_t
ExactH3Denoiser::required_step_operators(const H3TransformerForwardReplayTaps* taps) const {
  if (!loaded())
    throw std::logic_error("Vulkan H3 denoise: not loaded");
  const uint32_t forward = impl_->state->transformer.required_forward_operators(taps);
  const bool conditioned = impl_->config.layout.num_condition_video != 0 ||
                           impl_->config.layout.num_condition_audio != 0;
  const bool has_audio = impl_->config.transformer.audio_rows != 0;
  const uint32_t tail = (conditioned ? 2u : 1u) * (has_audio ? 2u : 1u) -
                        (has_audio && impl_->config.pin_target_audio ? 1u : 0u) +
                        (impl_->config.continuation &&
                         !impl_->config.continuation->context_noise_scales.empty() ? 1u : 0u);
  if (forward > UINT32_MAX - tail)
    throw std::overflow_error("Vulkan H3 denoise: step operator overflow");
  return forward + tail;
}

} // namespace slopfab::vulkan
