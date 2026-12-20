// Running a resolved request.
//
// `pipeline.h` turns a request into a plan by reading available checkpoint headers;
// this runs the plan. It lives apart from `pipeline.h` because it needs the
// decoders, and the dependency in this project runs one way — cuda depends on
// core, never back — so the orchestration that touches both belongs on the
// cuda side.
//
// The stages run strictly in sequence because they do not fit together: the
// int8 conditioner is 24.4 GB resident and the fp8 transformer 19.3 GB, on a
// 32 GB card. Each stage frees its weights before the next loads.
#pragma once

#include <optional>
#include <functional>
#include <string>
#include <vector>

#include "slopfab/attention_mode.h"
#include "slopfab/dit/veda.h"
#include "slopfab/video/y4m.h"
#include "slopfab/pixel_buffer.h"
#include "slopfab/upscale.h"
#include "slopfab/latent_upscale.h"
#include "slopfab/pipeline.h"
#include "slopfab/sampler/scheduler.h"
#include "slopfab/sampling_effect.h"
#include "slopfab/lcs.h"

namespace slopfab {

// Where a run is, for `RunOptions::on_progress`. A run may skip stages (no
// references/audio VAE, synthetic latents). Upscaling is appended for ABI
// compatibility, so stage numbers do not imply execution order. Values are
// mirrored by SLOPFAB_STAGE_* in capi.h and must not be renumbered.
enum class RunStage {
  kStarting = 0,
  kReferences = 1,
  kConditioning = 2,
  kTransformerLoad = 3,
  kDenoising = 4,
  kVideoDecode = 5,
  kAudioDecode = 6,
  kDelivering = 7,
  kFinished = 8,
  kUpscaling = 9, // appended to preserve existing stage values
};

// The decoded run, borrowed by `RunOptions::on_samples` for the duration of
// the call.
//
// The two buffers are non-const so a caller that wants to keep them can move
// out of them rather than copy: at the default geometry the video plane alone
// is 2.3 GB of float. Returning true from the hook means exactly that the
// caller took them, and `run_generate` then writes no file and never reads
// them again.
struct RunSamples {
  int channels = 3;
  int frames = 0;
  int height = 0;
  int width = 0;
  PixelBuffer* video = nullptr; // [channels][frames][height][width], fp32 in [0,1]

  int audio_channels = 0;
  int audio_sample_rate = 0;
  std::vector<float>* audio = nullptr; // interleaved, may be null or empty
};

// Where the latents come from. The stages land one at a time, so the runner
// has to be able to say precisely which one is missing rather than failing
// somewhere deep in a decoder.
enum class LatentSource {
  // Encode the prompt, load the transformer, run the denoising loop.
  kDenoise,
  // Skip conditioning and denoising and feed the decoders seeded noise. Not a
  // useful video, but it exercises unpatchify, both VAEs, the colour
  // transform and the muxer against real weights — which is most of the
  // failure surface of the output half, and none of it needs 44 GB of
  // conditioner and transformer to test.
  kSyntheticNoise,
};

struct GenerationPreview {
  std::vector<uint8_t> rgb;
  int frames = 0, width = 0, height = 0, step = 0;
  double fps = 0;
};

struct RunOptions {
  // Optional, best-effort H3 preview; never changes the sampled trajectory.
  std::string preview_vae_path;
  std::function<void(const GenerationPreview&)> on_preview;
  std::function<bool()> preview_cancelled;
  SamplingEffect sampling_effect;
  std::shared_ptr<const LcsData> lcs_data;
  LcsSettings lcs;
  std::vector<float> lcs_mask;
  LatentSource source = LatentSource::kDenoise;
  // Neural backend. Defaults to CUDA when built, otherwise Vulkan. Both support
  // reference video/audio encoding; backends never fall back silently.
#if !SLOPFAB_WITH_CUDA && SLOPFAB_WITH_VULKAN
  DeviceBackend inference_backend = DeviceBackend::kVulkan;
#else
  DeviceBackend inference_backend = DeviceBackend::kCuda;
#endif
  // Portable Vulkan executes the same shader graphs on feature-compatible
  // devices without promising CUDA bit parity. Strict mode requires an
  // independently qualified GPU/driver tuple. CUDA ignores this setting.
#ifdef __linux__
  bool vulkan_portable_arithmetic = true;
#else
  bool vulkan_portable_arithmetic = false;
#endif
  bool verbose = true;
  // Optional RealESRGAN_x4plus postprocessing, after VAE release and before delivery.
  std::string upscale_model_path;
  UpscaleMethod upscale_method = UpscaleMethod::kRealEsrgan;
  UpscaleOptions upscale;
  // Optional normalized-latent upscaling, after denoising and before VAE load.
  // Saved/on_latents snapshots retain the original diffusion resolution.
  std::string latent_upscale_model_path;
  LatentUpscaleOptions latent_upscale;

  // Retain conditioning and compatible CUDA H3 weights in this session.
  // The final call can consume the cache and release it on return.
  bool reuse_models = false;
  bool release_reused_models = false;

  // An explicit override of the sampler resolved from settings/metadata.
  // Unset inherits the plan; without settings the plan uses Euler.
  std::optional<sampler::SamplerKind> sampler;

  // Optional second H3 pass. Freeze generated video and re-noise
  // audio before sampling with GenerateRequest::audio_refiner_path() without LoRAs.
  int audio_refine_steps = 0;
  float audio_refine_strength = 0.08f;
  // Spatial pooling factor for frozen video context only. Keep all frames.
  int audio_refine_downsample = 1;
  // Optional linked-channel neural mask on the decoded H3 soundtrack.
  float audio_restore = 0.f;

  // If set, the denoiser's own output — the packed video and audio rows,
  // fp32 — is written here as safetensors before either VAE sees it.
  //
  // This is the diff point for a change to the transformer. `decode --dump`
  // compares pixels, which works but puts 9 GB of VAE between the change and
  // the comparison and costs 400 MB a side; these are the bytes the change
  // actually moves, and 7.5 MB of them at the default geometry. Two runs of
  // the same seed and geometry must produce byte-identical files, so
  // `slopfab compare a b --abs-tol 0` is the whole test.
  std::string dump_latents_path;

  // Versioned, self-describing archive suitable for continuation. Includes the
  // cumulative clip after an extension. Written before VAE decode.
  std::string save_latents_path;
  // Optional in-memory handoff before decoding. A host can retain the shared
  // immutable snapshot without copying buffers. Completion still uses RunResult.
  void (*on_latents)(const std::shared_ptr<const LatentClip>&, void*) = nullptr;

  // Frame-banded attention: a video row attends to +/- this many latent frames
  // rather than the whole packed sequence. 0 is off and is the default.
  //
  // Lossy by construction and therefore not a tuning knob: it changes the
  // sample. Text and audio rows keep global attention and every video row keeps
  // the text/audio prefix, so the conditioning path is unaffected; what it drops
  // is distant video-to-video attention. Its cost scales as the band's share of
  // the sequence, so it saves more the longer the request.
  int attention_band = 0;
  bool reference_cache = false; // H3 CUDA approximate reference replay
  // Select a supported default for the compiled neural backend.
#if !SLOPFAB_WITH_CUDA && SLOPFAB_WITH_VULKAN
  AttentionMode attention_mode = AttentionMode::kExact;
#else
  AttentionMode attention_mode = AttentionMode::kFlash2;
#endif
  // Optional Vulkan Sage scratch per shared attention plan. Zero disables
  // parallel smoothing and prepared FP16 V; mandatory Q/K scratch is separate.
  uint64_t vulkan_sage_extra_workspace_bytes = 64ull << 20;
  SolSchedule sol_schedule;
  dit::VedaOptions veda;
  // If set, the fp32 latent rows in this file replace the seeded noise draw.
  // Off by default; nothing about a normal run reads it.
  //
  // It does two jobs, and both belong to the frame-banding quality probe:
  //
  //   - with the denoiser, it starts a chunk from its slice of the *full*
  //     request's noise field instead of an independent chunk-sized draw, so
  //     the probe measures the loss of cross-chunk attention rather than three
  //     unrelated samples;
  //   - with `--synthetic-latents`, it skips conditioning and denoising
  //     altogether and sends the file's own rows through unpatchify, both VAEs
  //     and the muxer — which is how a cross-faded latent becomes an MP4 with
  //     its audio, without a second decode path existing to drift.
  //
  // The file is the same shape `--dump-latents` writes: `video_rows` [V, 96]
  // and `audio_rows` [Sa, 32], both fp32, both checked against the layout.
  std::string init_latents_path;

  // Optional F32 `prompt_embedding` [L,5120]; reference runs also require
  // I32/I64 `text_token_tags` [L]. Both backends bypass tokenizer and Qwen.
  std::string prompt_embedding_path;

  // --- host hooks -----------------------------------------------------------
  //
  // Plain function pointers rather than std::function, because the one caller
  // that needs them is the C ABI in capi.h and these have to survive the trip
  // through it. All three default to null, and a run that leaves them null is
  // byte-for-byte the run it was.
  //
  // Called at each stage boundary and after each denoising step, with `step`
  // -1 outside the loop, except upscaling reports completed/total tiles.
  // YuE2 conditioning reports zero-based completed token indices and a token
  // budget (revised on early EOS). MiniMax conditioning uses the same convention
  // for acoustic frames, excluding priming. Music flow counts completed iterations
  // across chunks/windows; block heartbeats repeat the last completed index.
  // Returning false cancels: the run stops at that point
  // and returns `ok == false`, `cancelled == true`. Cancellation is only as
  // fine-grained as the checkpoints — a cancel during a multi-gigabyte
  // checkpoint read is not seen until that read finishes.
  bool (*on_progress)(RunStage stage, int step, int steps, void* userdata) = nullptr;

  // Called once, after both VAEs and before anything is written. Returning
  // true means the caller has taken the samples and no output file is
  // produced — which is how a host gets frames and PCM without the muxer, and
  // therefore without FFmpeg being loaded at all. Returning false leaves the
  // normal output stage to run.
  bool (*on_samples)(RunSamples& samples, void* userdata) = nullptr;

  void* hook_userdata = nullptr;
  // Output-only acceleration hook, independent of `inference_backend`.
  video::FrameConverter* output_frame_converter = nullptr;
};

inline bool generation_backend_supported(DeviceBackend backend, LatentSource source,
                                         AttentionMode attention) noexcept {
  switch (backend) {
  case DeviceBackend::kCuda:
    return true;
  case DeviceBackend::kVulkan:
    return (source == LatentSource::kSyntheticNoise || source == LatentSource::kDenoise) &&
           attention_mode_supported(backend, attention);
  }
  return false;
}

struct VideoDecodeTimings {
  double seconds_prepare = 0.0;
  double seconds_upscale = 0.0;
  double seconds_model_open = 0.0;
  double seconds_weight_load = 0.0;
  double seconds_compute = 0.0;
  double seconds_cleanup = 0.0;
};

struct RunResult {
  bool ok = false;
  // Set when `RunOptions::on_progress` returned false. Distinct from a plain
  // failure: nothing went wrong and `message` says only where it stopped.
  bool cancelled = false;
  std::string message;

  // Paths actually written. More than one when muxing was unavailable and the
  // run fell back to .y4m + .wav.
  std::vector<std::string> outputs;

  double seconds_conditioning = 0.0;
  // True only when this run executed a text conditioner. False for an
  // explicitly supplied prompt embedding and for a conditioning-cache hit.
  bool conditioner_executed = false;
  // Opening the checkpoint and filling the device arena. Part of
  // `seconds_denoise`, broken out because it is fixed cost and the loop is not.
  double seconds_transformer_load = 0.0;
  // `prepare_text` (the token refiner, once per request) plus
  // `prepare_sequence` (rotary tables, index uploads, workspace reserve).
  double seconds_prepare = 0.0;
  // The denoising loop alone: no load, no prepare.
  double seconds_denoise_loop = 0.0;
  // Evaluations actually run, and evaluations served from a cached prediction.
  // `steps_skipped` is zero unless step caching or MotionCache was enabled.
  int steps_computed = 0;
  int steps_skipped = 0;
  double seconds_denoise = 0.0;
  double seconds_video_decode = 0.0;
  VideoDecodeTimings video_decode_timings;
  double seconds_audio_decode = 0.0;
  double seconds_output = 0.0;
};

// Device-free validation shared by CLI, C API and runner. Plans can still be
// inspected before checkpoint paths exist; execution validates file contents.
void validate_generation_options(const GenerateRequest& request, const GeneratePlan& plan,
                                 const RunOptions& options);

RunResult run_generate(const GenerateRequest& request, const GeneratePlan& plan,
                       const RunOptions& options = {});

// Owns reusable host conditioning/reference state. Device stages still release
// their weights between phases. Execution remains serialized while device
// dispatch and profiling retain process-wide state; separate sessions isolate
// caches, not concurrent GPU execution.
class GenerationSession {
public:
  GenerationSession();
  ~GenerationSession();
  GenerationSession(const GenerationSession&) = delete;
  GenerationSession& operator=(const GenerationSession&) = delete;
  void clear();

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
  friend RunResult run_generate(GenerationSession&, const GenerateRequest&, const GeneratePlan&,
                                const RunOptions&);
};

RunResult run_generate(GenerationSession& session, const GenerateRequest& request,
                       const GeneratePlan& plan, const RunOptions& options = {});

// Releases weights, tokenizer, conditioning and prepared references retained by
// `RunOptions::reuse_models`. The host must serialize this with run_generate.
void clear_reused_generation_models();

} // namespace slopfab
