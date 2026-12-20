// The t2va denoising loop (spec 1.6).
//
// One transformer call per iteration serving both modalities, then two
// independent scheduler updates. With unequal counts, update boundaries are
// interleaved and each modality keeps its own step index and noise level.
// There is no guider and no second forward pass: the
// released checkpoints are CFG-distilled.

#include "slopfab/dit/denoise.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <string>

#include "slopfab/cuda/profile.h"
#include "slopfab/dit/ref2va.h"
#include "slopfab/sampler/noise.h"
#include "slopfab/sampler/joint_schedule.h"

namespace slopfab::dit {
namespace {

void require(bool ok, const char* message) {
  if (!ok)
    throw std::runtime_error(std::string("denoise: ") + message);
}

} // namespace

DenoiseOutputs denoise(Transformer& transformer, const DenoiseInputs& inputs,
                       const ProgressFn& progress) {
  require(inputs.layout != nullptr, "layout is null");
  require(inputs.indices != nullptr, "indices is null");
  require(inputs.video_timesteps != nullptr && inputs.audio_timesteps != nullptr,
          "both timestep schedules are required");
  require(inputs.video_scheduler != nullptr && inputs.audio_scheduler != nullptr,
          "both schedulers are required");

  SequenceLayout layout = *inputs.layout;
  PackedIndices indices = *inputs.indices;
  const std::vector<float>& video_t = *inputs.video_timesteps;
  const std::vector<float>& audio_t = *inputs.audio_timesteps;

  require(video_t == inputs.video_scheduler->timesteps() &&
              audio_t == inputs.audio_scheduler->timesteps(),
          "timestep lists disagree with schedulers");
  const auto schedule = sampler::joint_schedule(video_t.size(), audio_t.size());
  const bool independent = video_t.size() != audio_t.size();
  require(inputs.keyframe_rows >= 0 && std::isfinite(inputs.keyframe_until) &&
              inputs.keyframe_until >= 0 && inputs.keyframe_until <= 1,
          "invalid keyframe release settings");
  require(!inputs.keyframe_rows || (inputs.position_ids && !inputs.continuation && !inputs.inpaint &&
              !inputs.cache.enabled() && !inputs.motion_cache.active() &&
              !transformer.block_cache_config().enabled()),
          "keyframe release requires positions without editing constraints or caches");
  Ref2VAPackedSequence released;
  if (inputs.keyframe_rows)
    released = release_video_keyframes(layout, indices, *inputs.position_ids, inputs.keyframe_rows);
  require(!inputs.continuation ||
              (!inputs.inpaint && !inputs.pin_target_audio && !inputs.cache.enabled() &&
               !inputs.motion_cache.active() && !transformer.block_cache_config().enabled()),
          "locked continuation overlap is incompatible with image editing, pinned audio or caches");
  require(!independent || (!inputs.pin_target_audio && layout.num_audio_rows > 0),
          "independent audio steps require generated target audio");
  require(!independent || (!inputs.cache.enabled() && !inputs.motion_cache.active() &&
                           !transformer.block_cache_config().enabled()),
          "independent audio steps do not support approximate caches");
  require(transformer.config().adaln_rank == AdaLNTable::kRank ||
              (!inputs.cache.enabled() && !inputs.motion_cache.active()),
          "rank-16 modulation does not support approximate caches");
  const int patch = transformer.config().video_patch_dim();
  const int audio_dim = transformer.config().audio_in_channels;
  const size_t video_rows = indices.video.size();
  const size_t audio_rows = indices.audio.size();

  DenoiseOutputs out;
  size_t cv = static_cast<size_t>(layout.num_condition_video) * patch;
  const size_t ca = static_cast<size_t>(layout.num_condition_audio) * audio_dim;
  require((cv == 0) == (inputs.condition_video_rows == nullptr),
          "condition video rows are missing or unexpected");
  require((ca == 0) == (inputs.condition_audio_rows == nullptr),
          "condition audio rows are missing or unexpected");
  if (cv)
    require(inputs.condition_video_rows->size() == cv,
            "condition video shape disagrees with layout");
  if (ca)
    require(inputs.condition_audio_rows->size() == ca,
            "condition audio shape disagrees with layout");
  std::vector<float> all_video(video_rows * patch, 0.0f);
  const size_t audio_values = audio_rows * static_cast<size_t>(audio_dim);
  // Keep a valid address even for the video-only still path. The transformer
  // and optional capture hooks receive the pointer alongside a logical row
  // count of zero; a one-float sentinel avoids null-pointer arithmetic in
  // instrumentation without introducing an audio token or output sample.
  std::vector<float> all_audio(std::max<size_t>(audio_values, 1), 0.0f);
  if (cv)
    std::copy(inputs.condition_video_rows->begin(), inputs.condition_video_rows->end(),
              all_video.begin());
  if (ca)
    std::copy(inputs.condition_audio_rows->begin(), inputs.condition_audio_rows->end(),
              all_audio.begin());
  out.video_rows.assign(all_video.size() - cv, 0.0f);
  out.audio_rows.assign(audio_values - ca, 0.0f);
  require(!inputs.pin_target_video ||
              (inputs.init_video_rows && inputs.init_audio_rows && !inputs.pin_target_audio &&
               !inputs.continuation && !inputs.inpaint && !inputs.sampling_effect &&
               !inputs.preview && !inputs.hyperflow && !out.audio_rows.empty()),
          "audio refinement requires initial video and audio without editing constraints");
  require(!inputs.pin_target_audio || (inputs.init_audio_rows && !out.audio_rows.empty()),
          "pinned target audio requires nonempty initial audio rows");

  // Draw order matters for reproducibility even though our generator is not
  // torch's: video first, in `(24, F, Hl, Wl)` layout and then patchified, then
  // audio drawn directly in row layout `(2A, 32)` (spec 1.3).
  //
  // Supplied initial latents replace the draw entirely rather than perturbing
  // it, and both modalities are all-or-nothing per modality so a caller cannot
  // half-substitute one and silently get seeded noise for the rest.
  if (inputs.inpaint) {
    require(inputs.init_video_rows == nullptr, "inpainting replaces initial video latents");
    inputs.inpaint->validate(out.video_rows.size());
    out.video_rows = inputs.inpaint->initial(inputs.video_scheduler->sigmas().front());
  } else if (inputs.init_video_rows != nullptr) {
    require(inputs.init_video_rows->size() == out.video_rows.size(),
            "the supplied initial video latents disagree with the layout");
    out.video_rows = *inputs.init_video_rows;
  } else {
    const std::vector<float> noise =
        sampler::video_noise(inputs.seed, layout.num_latent_frames, layout.latent_height,
                             layout.latent_width, transformer.config().in_channels);
    patchify_video(noise.data(), layout, out.video_rows.data());
  }
  if (inputs.init_audio_rows != nullptr) {
    require(inputs.init_audio_rows->size() == out.audio_rows.size(),
            "the supplied initial audio latents disagree with the layout");
    out.audio_rows = *inputs.init_audio_rows;
  } else if (!out.audio_rows.empty()) {
    const std::vector<float> noise =
        sampler::audio_noise(inputs.seed, layout.num_audio_latents, audio_dim);
    require(noise.size() == out.audio_rows.size(), "audio noise shape disagrees with the layout");
    out.audio_rows = noise;
  }
  if (transformer.config().pdd_steps > 1 || inputs.scale_initial_noise) {
    if (!inputs.inpaint && !inputs.init_video_rows)
      for (auto& v : out.video_rows) v *= inputs.video_scheduler->sigmas().front();
    if (!inputs.init_audio_rows)
      for (auto& v : out.audio_rows) v *= inputs.audio_scheduler->sigmas().front();
  }
  ContinuationConstraint overlap;
  if (inputs.continuation) {
    overlap = *inputs.continuation;
    overlap.video.capture_noise(out.video_rows.data(), out.video_rows.size());
    overlap.audio.capture_noise(out.audio_rows.data(), out.audio_rows.size());
    overlap.video.apply(out.video_rows.data(), out.video_rows.size(),
                        inputs.video_scheduler->sigmas().front());
    overlap.audio.apply(out.audio_rows.data(), out.audio_rows.size(),
                        inputs.audio_scheduler->sigmas().front());
  }
  std::copy(out.video_rows.begin(), out.video_rows.end(), all_video.begin() + cv);
  std::copy(out.audio_rows.begin(), out.audio_rows.end(), all_audio.begin() + ca);

  // These persist across iterations and are the whole of the cache's storage:
  // a skipped step simply does not overwrite them, and the two schedulers
  // consume the velocities still sitting here. 14.3 MB at the default geometry,
  // already allocated, so the feature costs no memory at all.
  std::vector<float> video_velocity(all_video.size(), 0.0f);
  std::vector<float> audio_velocity(std::max<size_t>(audio_values, 1), 0.0f);

  const int steps = static_cast<int>(schedule.size());
  const int limit = inputs.range.limit(schedule);
  StepCache cache(inputs.cache, steps);
  MotionCache motion(inputs.motion_cache, layout, patch, audio_dim, steps,
                     inputs.video_scheduler->shift(), inputs.pin_target_audio);
  const bool renoise = inputs.video_scheduler->sampler() == sampler::SamplerKind::kRenoise;
  const bool stochastic = sampler::stochastic_sampler(inputs.video_scheduler->sampler());
  require(inputs.video_scheduler->sampler() == inputs.audio_scheduler->sampler(),
          "samplers must match for both modalities");
  require(!stochastic || (!cache.enabled() && !motion.enabled() &&
                          !transformer.block_cache_config().enabled()),
          "stochastic samplers do not support approximate caches");
  std::vector<float> video_noise(stochastic ? out.video_rows.size() : 0);
  std::vector<float> audio_noise(stochastic ? out.audio_rows.size() : 0);
  const bool refine = inputs.inpaint && inputs.inpaint->langevin_steps > 0;
  require(!refine || (layout.num_audio_rows == 0 && !cache.enabled() && !motion.enabled() &&
                      !transformer.block_cache_config().enabled() &&
                      (renoise || inputs.video_scheduler->sampler() == sampler::SamplerKind::kEuler)),
          "Langevin refinement requires still-image Euler or re-noising without caches");
  int model_evaluations = 0;
  require(!motion.enabled() || (!cache.enabled() && !transformer.block_cache_config().enabled() &&
                                inputs.video_scheduler->sampler() == sampler::SamplerKind::kEuler &&
                                inputs.audio_scheduler->sampler() == sampler::SamplerKind::kEuler),
          "MotionCache requires Euler without step or block caching");

  // The signature of a step, `c(t_v)` then `c(t_a)`. Built only when the cache
  // is on, so a default run never touches the AdaLN table here.
  //
  // `adaln_code` honours the configured lookup mode rather than hardcoding one
  // — the grid semantics are unresolved and the mode is deliberately a knob
  // (spec 3.5). Two distinct timesteps per step for t2va (spec 7.5), on grids
  // of different shift that move at different rates, so both go into it.
  const CodeFn code = inputs.code ? inputs.code : CodeFn([&transformer](float t) {
    return transformer.adaln_code(t);
  });
  std::vector<float> signature;
  std::vector<float> effect_video, effect_audio, effect_prediction;
  const bool has_capstone = inputs.continuation && !inputs.continuation->capstone.empty();
  auto call_layout = layout;
  auto call_indices = indices;
  std::vector<double> call_positions;
  std::vector<float> call_video, call_velocity;
  bool context_prepared = false;
  if (has_capstone) {
    require(inputs.position_ids && inputs.continuation->capstone_start_step >= 0 &&
                size_t(inputs.continuation->capstone_start_step) < video_t.size() &&
                inputs.continuation->capstone.size() == size_t(layout.rows_per_frame()) * patch,
            "invalid call-only Capstone");
    require(std::all_of(inputs.continuation->capstone.begin(), inputs.continuation->capstone.end(),
                        [](float x) { return std::isfinite(x); }), "non-finite Capstone");
    call_positions = *inputs.position_ids;
    append_video_context(call_layout, call_indices, call_positions);
    call_video.resize(all_video.size() + inputs.continuation->capstone.size());
    call_velocity.resize(call_video.size());
  }

  out.decisions.reserve(static_cast<size_t>(std::max(0, steps)));
  bool keyframes_released = false;
  for (int i = inputs.range.begin; i < limit; ++i) {
    const auto& update = schedule[static_cast<size_t>(i)];
    const float vt = inputs.pin_target_video ? 1.0f : video_t[update.video];
    if (inputs.keyframe_rows && !keyframes_released &&
        inputs.video_scheduler->sigmas()[update.video] < inputs.keyframe_until) {
      const size_t count = size_t(inputs.keyframe_rows) * patch;
      all_video.erase(all_video.begin() + cv - count, all_video.begin() + cv);
      video_velocity.resize(all_video.size());
      cv -= count;
      layout = released.layout;
      indices = released.indices;
      if (!inputs.velocity)
        transformer.prepare_sequence(layout, indices, released.position_ids);
      keyframes_released = true;
    }
    const float at = inputs.pin_target_audio ? 1.0f : audio_t[update.audio];
    bool compute = true;
    if (motion.enabled()) {
      compute = motion.should_compute(i, 1.0f - vt, all_video.data() + cv, all_audio.data() + ca);
    } else if (cache.enabled()) {
      cuda::HostSpan span("step_cache");
      // Shared with `plan_step_cache`, so the loop and the planner cannot
      // disagree about what this step's signature is — only about what to do
      // with it, which is the thing under test.
      build_signature(code, vt, at, signature);
      compute = cache.should_compute(i, signature.data(), static_cast<int>(signature.size()));
    } else {
      compute = cache.should_compute(i, nullptr, 0);
    }
    // Recorded here, from the variable that gates the call below, before
    // anything can act on it.
    out.decisions.push_back(compute ? 1u : 0u);

    // The skip. Not calling `forward` is the entire mechanism; the velocity
    // buffers below still hold the last computed prediction.
    //
    // NOTE for whoever lands the AB2 sampler: if `--sampler ab2` and a nonzero
    // `--cache-threshold` are ever enabled together, AB2's velocity history is
    // built partly from *reused* velocities rather than from fresh evaluations,
    // so its two-point extrapolation is extrapolating a constant over the
    // skipped interval. That is recorded, not solved, and the two speedups are
    // not multiplicative either.
    if (compute) {
      RowTimesteps row_timesteps;
      {
        // Rebuilt every step because `torch.unique(sorted=True)` reorders the
        // two timesteps as the schedules cross, so this is not cacheable. It is
        // pure host work over `seq` rows and it is on the critical path — and
        // it is the *only* per-step work a skipped step also avoids, which is
        // why it sits inside this branch rather than above it.
        cuda::HostSpan span("build_row_timesteps");
        row_timesteps = inputs.hyperflow
            ? build_hyperflow_timesteps(layout, indices, vt,
                1.f - inputs.video_scheduler->sigmas()[update.video + 1], at,
                inputs.pin_target_audio ? 1.f : 1.f - inputs.audio_scheduler->sigmas()[update.audio + 1])
            : layout.condition_audio_is_explicit
                ? build_row_timesteps(layout, indices, vt, at, std::max(vt, 0.999f), 1.0f)
                : build_row_timesteps(layout, indices, vt, at);
      }
      if (inputs.continuation)
        overlap.prepare_context_call(all_video.data(), all_video.size(), layout, indices,
                                     row_timesteps, inputs.video_scheduler->sigmas()[update.video],
                                     inputs.video_scheduler->sigmas()[update.video + 1], patch);
      const auto evaluate = [&] {
        const bool tack = has_capstone && update.video >= size_t(inputs.continuation->capstone_start_step);
        auto call_times = row_timesteps;
        if (tack) {
          append_clean_video_timesteps(call_times, layout.rows_per_frame());
          std::copy(all_video.begin(), all_video.end(), call_video.begin());
          std::copy(inputs.continuation->capstone.begin(), inputs.continuation->capstone.end(),
                    call_video.begin() + all_video.size());
          if (!inputs.velocity && !context_prepared) {
            transformer.prepare_sequence(call_layout, call_indices, call_positions);
            context_prepared = true;
          }
        }
        if (inputs.velocity) {
          inputs.velocity(i, call_times, tack ? call_video.data() : all_video.data(), all_audio.data(),
                          tack ? call_velocity.data() : video_velocity.data(),
                          audio_velocity.data());
        } else {
          transformer.set_denoise_step(i);
          transformer.forward(tack ? call_video.data() : all_video.data(), all_audio.data(), call_times,
                              tack ? call_velocity.data() : video_velocity.data(), audio_velocity.data());
        }
        if (tack)
          std::copy_n(call_velocity.begin(), video_velocity.size(), video_velocity.begin());
        ++model_evaluations;
      };
      if (refine) {
        const bool completed = inputs.inpaint->refine(
            all_video.data() + cv, out.video_rows.size(), inputs.video_scheduler->sigmas()[update.video],
            inputs.seed, i, [&](const float*, float* velocity) {
              evaluate();
              std::copy_n(video_velocity.data() + cv, out.video_rows.size(), velocity);
              return !progress || progress(i, steps);
            });
        if (!completed) {
          out.cancelled = true;
          std::copy(all_video.begin() + cv, all_video.end(), out.video_rows.begin());
          // The outer evaluation was planned but never executed.
          out.decisions.pop_back();
          break;
        }
      }
      evaluate();
      motion.update(1.0f - vt, all_video.data() + cv, all_audio.data() + ca,
                    video_velocity.data() + cv, audio_velocity.data() + ca);
    } else if (motion.enabled()) {
      motion.reuse(all_video.data() + cv, all_audio.data() + ca, video_velocity.data() + cv,
                   audio_velocity.data() + ca);
    }

    const float* video_step_velocity = video_velocity.data() + cv;
    const float* audio_step_velocity = audio_velocity.data() + ca;
    if (inputs.sampling_effect) {
      const auto apply = [&](bool is_video, std::vector<float>& modified) {
        const auto& scheduler = is_video ? *inputs.video_scheduler : *inputs.audio_scheduler;
        SamplingStep step;
        step.modality = is_video ? 0 : 1;
        step.step = static_cast<int>(is_video ? update.video : update.audio);
        step.total_steps = static_cast<int>(scheduler.num_steps());
        step.evaluation = i;
        step.sigma = 1.0f - scheduler.timesteps()[step.step];
        step.sigma_next = scheduler.sigmas()[step.step + 1];
        step.frames = is_video ? layout.num_latent_frames : 0;
        step.height = is_video ? layout.latent_height : 0;
        step.width = is_video ? layout.latent_width : 0;
        step.row_width = is_video ? patch : audio_dim;
        step.count = is_video ? out.video_rows.size() : out.audio_rows.size();
        step.latent = is_video ? all_video.data() + cv : all_audio.data() + ca;
        return apply_sampling_effect(inputs.sampling_effect, step,
                                     is_video ? video_step_velocity : audio_step_velocity, modified,
                                     effect_prediction);
      };
      if ((update.advance_video && !apply(true, effect_video)) ||
          (update.advance_audio && !inputs.pin_target_audio && !out.audio_rows.empty() &&
           !apply(false, effect_audio))) {
        out.cancelled = true;
        break;
      }
      if (update.advance_video)
        video_step_velocity = effect_video.data();
      if (update.advance_audio && !inputs.pin_target_audio && !out.audio_rows.empty())
        audio_step_velocity = effect_audio.data();
    }
    const bool handoff = i + 1 == limit && limit < steps;
    if ((inputs.preview || handoff) && update.advance_video) {
      std::vector<float> clean(out.video_rows.size());
      const float sigma = handoff && !renoise ? 1.f - vt : inputs.video_scheduler->sigmas()[update.video];
      for (size_t j = 0; j < clean.size(); ++j)
        clean[j] = all_video[cv+j] + sigma * video_step_velocity[j];
      if (inputs.preview)
        inputs.preview(i, clean);
      if (handoff)
        out.video_rows = std::move(clean);
    }
    {
      // In place: FlowScheduler::step permits `out` to alias `sample`.
      cuda::HostSpan span("scheduler_step");
      if (update.advance_video && !inputs.pin_target_video && !handoff) {
        if (stochastic && update.video + 1 < video_t.size())
          sampler::fill_renoise_normal(inputs.seed, static_cast<int>(update.video),
                                       sampler::NoiseStream::kVideoLatents, video_noise.data(),
                                       video_noise.size());
        inputs.video_scheduler->step(static_cast<int>(update.video), all_video.data() + cv,
                                     video_step_velocity, out.video_rows.size(),
                                     out.video_rows.data(), video_noise.data());
        if (inputs.inpaint)
          inputs.inpaint->apply(out.video_rows.data(), out.video_rows.size(),
                                inputs.video_scheduler->sigmas()[update.video + 1],
                                renoise ? video_noise.data() : nullptr);
        if (inputs.continuation)
          overlap.video.apply(out.video_rows.data(), out.video_rows.size(),
                              inputs.video_scheduler->sigmas()[update.video + 1],
                              static_cast<int>(update.video + 1));
      }
      if (update.advance_audio && !inputs.pin_target_audio) {
        if (stochastic && update.audio + 1 < audio_t.size())
          sampler::fill_renoise_normal(inputs.seed, static_cast<int>(update.audio),
                                       sampler::NoiseStream::kAudioLatents, audio_noise.data(),
                                       audio_noise.size());
        inputs.audio_scheduler->step(static_cast<int>(update.audio), all_audio.data() + ca,
                                     audio_step_velocity, out.audio_rows.size(),
                                     out.audio_rows.data(), audio_noise.data());
        if (inputs.continuation)
          overlap.audio.apply(out.audio_rows.data(), out.audio_rows.size(),
                              inputs.audio_scheduler->sigmas()[update.audio + 1]);
      }
      std::copy(out.video_rows.begin(), out.video_rows.end(), all_video.begin() + cv);
      std::copy(out.audio_rows.begin(), out.audio_rows.end(), all_audio.begin() + ca);
    }

    if (inputs.boundary)
      inputs.boundary(i, out.video_rows, out.audio_rows);

    if (progress && !progress(i, steps)) {
      out.cancelled = true;
      break;
    }
  }

  out.steps_computed = model_evaluations;
  out.steps_skipped = motion.enabled() ? motion.skipped() : cache.skipped();
  if (inputs.continuation)
    inputs.continuation->restore_video(out.video_rows);
  if (context_prepared)
    transformer.prepare_sequence(layout, indices, *inputs.position_ids);
  if (keyframes_released && !inputs.velocity)
    transformer.prepare_sequence(*inputs.layout, *inputs.indices, *inputs.position_ids);
  return out;
}

} // namespace slopfab::dit
