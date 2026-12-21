#include "ace.cuh"
#include "composition.h"
#include "slopfab/audio/wav.h"
#include "slopfab/safetensors_write.h"
#include "slopfab/sampler/noise.h"
#include "slopfab/tensor_convert.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>

namespace slopfab::SLOPFAB_MUSIC_NS {
namespace ace {
namespace {
Tensor timestep(Runtime& rt, float t) {
  std::vector<float> values(256);
  for (int j = 0; j < 128; ++j) {
    float phase = t * std::pow(10000.f, -float(j) / 128);
    values[j] = std::cos(phase);
    values[j + 128] = std::sin(phase);
  }
  auto h = rt.project(moss::from_host(values, 1, 256), dit + "t_embed.mlp.0");
  return rt.project(moss::activate(h), dit + "t_embed.mlp.2");
}

std::vector<float> flow(Runtime& rt, const Conditioning& c, std::vector<int32_t> codes,
                        int steps, uint64_t seed, Progress& progress, RunResult& result,
                        int kept = 0, const std::vector<float>& reference = {}) {
#ifndef SLOPFAB_MUSIC_VULKAN
  moss::TemporaryBufferScope buffers;
#endif
  const int frames = int(codes.size()), length = frames + frames % 2;
  const int locked = kept * 128;
  if (kept < 0 || kept >= frames || size_t(locked) > reference.size())
    throw std::invalid_argument("invalid ACE retake latent prefix");
  auto source = to_f32(rt.checkpoint.at(dit + "silence_latents"));
  source.resize(length * 128);
  std::vector<int32_t> mask(length, 1), time(length);
  if (length > frames) {
    mask.back() = 0;
    codes.push_back(codes.back());
  }
  for (int i = 0; i < length; i += 5)
    time[i] = i / 5 + 1;
  const auto table = dit + "embeddings.";
  auto music = rt.project(embedding(rt, table + "hk_music_token_embed.weight", codes),
                          table + "hk_music_token_pair_proj");
  Tensor features(length, 8192);
  auto put = [&](const Tensor& x, int column) {
    if (x.cols != 2048 || x.rows != length)
      throw std::invalid_argument("ACE Music conditioning dimensions");
    gpu_copy_columns(x, features, column);
  };
  put(rt.project(moss::from_host(source, length, 128), dit + "src_proj"), 2048);
  put(embedding(rt, table + "mask_embed.weight", mask), 4096);
  put(embedding(rt, table + "time_embed.weight", time), 6144);
  auto vocal =
      moss::from_host(to_f32(rt.checkpoint.at(dit + "vocal_ref_encoder.null_token")), 1, 2048);
  auto text = moss::concatenate(rt.project(c.prompt, dit + "prompt_proj"),
                                rt.project(c.lyrics, dit + "lyric_proj"));
  auto prefix = moss::concatenate(text, vocal);
  std::vector<float> state = source;
  sampler::fill_normal(seed, sampler::NoiseStream::kAudioLatents, state.data(), frames * 128);
  const std::vector<float> noise(state.begin(), state.begin() + locked);
  auto predict = [&](std::vector<float>& x, float t) {
    // At both midpoint evaluations the prefix follows the known noise trajectory.
    for (int j = 0; j < locked; ++j)
      x[j] = (1 - t) * reference[j] + t * noise[j];
    put(rt.project(moss::from_host(x, length, 128), dit + "target_proj"), 0);
    auto h = rt.project(features, dit + "proj_in");
    moss::residual(h, music);
    auto input = moss::concatenate(moss::concatenate(prefix, timestep(rt, t)), h);
    auto hidden = tower(rt, std::move(input), dit, progress, prefix.rows + 1);
    auto velocity = rt.project(rt.project(hidden, dit + "proj_out"), dit + "flow_head");
    if (velocity.cols != 128)
      throw std::invalid_argument("ACE Music velocity dimensions");
    return moss::to_host(velocity);
  };

  // Uniform midpoint integration. Keep the odd padding row fixed at silence.
  float dt = 1.f / steps;
  for (int i = 0; i < steps; ++i) {
    auto first = predict(state, 1 - i * dt);
    auto mid = state;
    for (int j = locked; j < frames * 128; ++j)
      mid[j] -= dt * .5f * first[j];
    auto velocity = predict(mid, 1 - (i + .5f) * dt);
    for (int j = locked; j < frames * 128; ++j) {
      state[j] -= dt * velocity[j];
      if (!std::isfinite(state[j]))
        throw std::runtime_error("non-finite ACE Music flow");
    }
    ++result.steps_computed;
    progress.advance();
  }
  state.resize(frames * 128);
  std::copy_n(reference.begin(), locked, state.begin());
  return state;
}

// Decoder convolutions reach across the splice. Restore the original samples
// exactly up to the cut and fade only the editable part, with one gain per pair.
void splice(std::vector<float>& audio, const AceRender& edit) {
  const auto& old = edit.source_pcm;
  const size_t start = size_t(edit.cut) * ace_stereo_values;
  const size_t end = std::min(old.size(), audio.size());
  if (start > end)
    throw std::invalid_argument("ACE retake exceeds available samples");
  std::copy_n(old.begin(), start, audio.begin());
  for (size_t i = start; i + 2 < end; i += 2) {
    float gain = float(i - start) / float(end - start - 2);
    for (size_t j : {i, i + 1})
      audio[j] = (1 - gain) * old[j] + gain * audio[j];
  }
}
} // namespace
} // namespace ace

RunResult run_ace(const GenerateRequest& request, const GeneratePlan& plan,
                  const RunOptions& options) {
  RunResult result;
  Progress progress(options);
  using Clock = std::chrono::steady_clock;
  auto elapsed = [](auto start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
  };
  auto parent = [](const std::string& path) {
    auto directory = std::filesystem::path(path).parent_path();
    if (!directory.empty())
      std::filesystem::create_directories(directory);
  };
  try {
    validate_generation_options(request, plan, options);
    progress.begin(RunStage::kStarting);
    progress.begin(RunStage::kTransformerLoad);
    ace::Runtime rt(request.transformer_path);
    rt.cache_dense_weights = true;
    auto start = Clock::now();
    auto c = ace::condition(rt, request, plan, progress);
    result.seconds_conditioning = elapsed(start);
    result.conditioner_executed = true;
    const auto* original = request.music_composition.get();
    const bool retake = plan.music_retake_frame >= 0;
    auto composition = [&] {
      MusicComposition saved = original ? *original : MusicComposition{};
      if (original && !retake)
        return saved;
      saved.ace_render.reset();
      saved.codes = c.codes;
      saved.plan = c.plan;
      saved.score = c.score;
      return saved;
    };
    if (request.music_compose_only) {
      progress.begin(RunStage::kDelivering);
      save_composition(options.dump_latents_path, request, composition());
      progress.begin(RunStage::kFinished);
      result.ok = true;
      return result;
    }
    auto source = original ? original->ace_render : nullptr;
    const int steps = plan.num_inference_steps;
    progress.begin(RunStage::kDenoising, plan.music_render_source ? 2 * steps : steps);
    start = Clock::now();
    // A composition-only archive has no waveform yet. Render its codes with
    // the saved seed using the same text conditioning as the new take.
    if (plan.music_render_source) {
      auto render = std::make_shared<AceRender>();
      render->latents = ace::flow(rt, c, original->codes, steps, original->seed, progress, result);
      source = std::move(render);
    }
    const int cut = retake ? plan.music_retake_frame : source ? source->cut : -1;
    auto latent = cut >= 0
        ? ace::flow(rt, c, c.codes, steps, request.seed, progress, result, cut, source->latents)
        : ace::flow(rt, c, c.codes, steps, request.seed, progress, result);
    rt.release_prefix(ace::dit);
    result.seconds_denoise = result.seconds_denoise_loop = elapsed(start);
    progress.begin(RunStage::kAudioDecode);
    start = Clock::now();
    auto audio = ace::decode(rt, latent, progress);
    auto edit = source;
    if (retake) {
      auto take = std::make_shared<AceRender>();
      take->cut = cut;
      auto& pcm = take->source_pcm;
      // Keep the source decoder's original window boundaries. A previous
      // splice needs its whole fade to reproduce the gain at every sample.
      int end = std::min(int(c.codes.size()), cut + ace_fade_frames);
      if (end <= source->cut) {
        pcm.assign(source->source_pcm.begin(), source->source_pcm.begin() + end * ace_stereo_values);
      } else {
        int previous = int(source->source_pcm.size() / ace_stereo_values);
        pcm = ace::decode(rt, source->latents, progress, std::max(end, previous));
        if (source->cut >= 0)
          ace::splice(pcm, *source);
        pcm.resize(std::min(pcm.size(), size_t(end) * ace_stereo_values));
      }
      edit = std::move(take);
    }
    if (cut >= 0)
      ace::splice(audio, *edit);
    result.seconds_audio_decode = elapsed(start);
    for (float v : audio)
      if (!std::isfinite(v))
        throw std::runtime_error("non-finite ACE Music audio");
    progress.begin(RunStage::kDelivering);
    if (!options.dump_latents_path.empty()) {
      auto saved = composition();
      saved.ace_render = edit;
      save_composition(options.dump_latents_path, request, std::move(saved),
                       {{"audio_latents", {int64_t(c.codes.size()), 128}, std::move(latent)}});
    }
    RunSamples samples;
    samples.channels = 0;
    samples.audio_channels = 2;
    samples.audio_sample_rate = 48000;
    samples.audio = &audio;
    if (!options.on_samples || !options.on_samples(samples, options.hook_userdata)) {
      if (std::filesystem::path(request.out_path).extension() != ".wav")
        throw std::invalid_argument("music file output requires .wav");
      parent(request.out_path);
      audio::write_wav(request.out_path, audio, 2, 48000);
      result.outputs.push_back(request.out_path);
    }
    progress.begin(RunStage::kFinished);
    result.ok = true;
  } catch (const ProgressCancelled&) {
    result.cancelled = true;
    result.message = "music generation cancelled";
  } catch (const std::exception& e) {
    result.message = e.what();
  }
  return result;
}
} // namespace slopfab::SLOPFAB_MUSIC_NS
