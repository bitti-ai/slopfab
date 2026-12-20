/* Stable C ABI for slopfab.
 *
 * The C++ headers beside this one are the library's real API, and they are not
 * callable from anything but C++ built by the same compiler with the same CRT:
 * `std::string` and `std::vector` cross nearly every signature and exceptions
 * propagate out of them. This header exists so that Rust, C#, Python, Go and
 * plain C can drive the pipeline over an interface that survives a toolchain
 * mismatch.
 *
 * **This API produces pixels, not files.** A generation hands back the decoded
 * frames as planar float RGB and the audio as interleaved float PCM, and
 * writes no media files. Optional latent and conditioning archives can be saved.
 * Encoding, muxing and playback belong to the host,
 * which is why the DLL needs no FFmpeg: the one part of this project that
 * loads it is the muxer, and nothing here calls it. A host that wants an MP4
 * feeds these buffers to its own encoder; `slopfab.exe` is the reference
 * consumer that does exactly that.
 *
 * The shape of the interface, and what it costs:
 *
 *   - **Opaque handles.** A caller never sees the layout of a request or a
 *     generation, so adding a field to either is not an ABI break. The three
 *     plain structs that do cross the boundary — `slopfab_plan`,
 *     `slopfab_progress` and `slopfab_output` — have their layout fixed here,
 *     and changing any of them bumps the minor version.
 *
 *   - **No exceptions escape.** Every function is noexcept in effect: what the
 *     C++ side throws becomes a status code plus a message on
 *     `slopfab_last_error()`. Unwinding through a C frame is undefined
 *     behaviour, and on MSVC it kills the host process without a diagnostic.
 *
 *   - **Status codes are plain `int`, not an enum.** Deliberate: a caller
 *     linked against an older header can receive a status this header does not
 *     name and hold it faithfully, where an enum-typed return would be an
 *     out-of-range value with undefined behaviour behind it.
 *
 *   - **One allocation contract.** The only pointer the caller ever frees is a
 *     `char*` from `slopfab_describe_plan`, and it is freed by
 *     `slopfab_free_string` — in this DLL, on the heap that allocated it.
 *     Calling the host's own `free` on it would cross CRTs, which on Windows
 *     is a crash often enough to matter. Everything else is owned by a handle
 *     and documented against it.
 *
 * Generation is **asynchronous**: `slopfab_generation_start` returns as soon as
 * the request is known to be satisfiable and the work proceeds on a worker
 * thread, so a UI stays responsive across a run that takes minutes. Progress
 * arrives on that worker thread, not the caller's.
 */
#ifndef SLOPFAB_CAPI_H
#define SLOPFAB_CAPI_H

#include <stddef.h>
#include <stdint.h>

/* Linkage. Consumers of the DLL need nothing: the default is the import side.
 * Define SLOPFAB_C_STATIC when linking these entry points into a binary rather
 * than importing them, and SLOPFAB_C_BUILD only when building the library. */
#if defined(_WIN32)
#if defined(SLOPFAB_C_BUILD)
#define SLOPFAB_C_API __declspec(dllexport)
#elif defined(SLOPFAB_C_STATIC)
#define SLOPFAB_C_API
#else
#define SLOPFAB_C_API __declspec(dllimport)
#endif
/* Named rather than left to the compiler default, because a consumer built
 * with /Gz would otherwise disagree with this DLL about the calling convention
 * on 32-bit x86 and corrupt the stack. On x64 there is one convention and this
 * expands to nothing that matters. */
#define SLOPFAB_CALL __cdecl
#else
#if defined(SLOPFAB_C_BUILD)
#define SLOPFAB_C_API __attribute__((visibility("default")))
#else
#define SLOPFAB_C_API
#endif
#define SLOPFAB_CALL
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* --- version ---------------------------------------------------------------
 *
 * MAJOR changes when something already here changes meaning or disappears;
 * MINOR when a function or a struct field is added. Adding a function is not a
 * break: an unresolved import fails at load time, which is loud, rather than
 * misreading memory, which is not.
 *
 * A binding should compare `slopfab_capi_version()` against the value it was
 * compiled with and refuse a different MAJOR. */
#define SLOPFAB_CAPI_VERSION_MAJOR 1
#define SLOPFAB_CAPI_VERSION_MINOR 58
#define SLOPFAB_CAPI_VERSION_PATCH 0

/* Since 1.46: optional reduced-resolution H3 previews. The packed RGB8 buffer
 * is borrowed for the callback only; copy it before returning. Callbacks run
 * on the generation thread and stop before wait/destroy returns. step is zero
 * based; fps spans the sampled segment (not any retained continuation source).
 * Preview errors disable previews without failing the generation. */
typedef struct slopfab_preview {
  const uint8_t* rgb;
  size_t byte_count;
  int32_t frames, width, height, step;
  double fps;
} slopfab_preview;
typedef void (SLOPFAB_CALL *slopfab_preview_fn)(const slopfab_preview*, void* userdata);

/* Packed as (major << 24) | (minor << 12) | patch.
 *
 * The 12-bit minor field is not generosity: minor bumps whenever functions
 * are added, an 8-bit field would have run out at 255 revisions, and widening
 * the packing after the fact is itself the ABI break this number exists to
 * report. */
SLOPFAB_C_API uint32_t SLOPFAB_CALL slopfab_capi_version(void);

/* The same three numbers as a dotted string, built from the macros above so
 * the two cannot disagree. Owned by the library and valid forever. */
SLOPFAB_C_API const char* SLOPFAB_CALL slopfab_capi_version_string(void);

/* SeedVR2 3B streaming restoration (CUDA, ABI 1.20).
 * Synchronous: run on a host worker thread if needed. No media codec dependency.
 * read_frame fills packed [height][width][3] float RGB in [0,1], already resized
 * to the requested output geometry. Return 1 for a frame, 0 for EOF, -1 on error.
 * write_frame consumes the same layout; return 0 on success, -1 on error. Buffer
 * pointers are borrowed only for the callback. Callbacks run on the calling
 * thread and must not throw. Audio/timing remain owned by the host.
 * cancelled is optional and returns nonzero to stop between tiles/DiT blocks.
 * Memory is bounded by segment size, not total video duration. Output frames
 * already delivered before cancellation/error remain owned by the host. */
typedef int (SLOPFAB_CALL *slopfab_seedvr2_read_fn)(void*, float*, uint64_t);
typedef int (SLOPFAB_CALL *slopfab_seedvr2_write_fn)(void*, const float*, uint64_t);
typedef int (SLOPFAB_CALL *slopfab_seedvr2_cancel_fn)(void*);
typedef void (SLOPFAB_CALL *slopfab_seedvr2_progress_fn)(void*, const char*);
typedef struct slopfab_seedvr2_options {
  uint32_t struct_size; /* sizeof(slopfab_seedvr2_options) */
  const char* transformer_path; /* Comfy-Org 3B FP16/FP8 .safetensors */
  const char* vae_path; /* Comfy-Org ema_vae_fp16.safetensors */
  int32_t width, height;
  int32_t segment_frames; /* 1 or 4n+1; recommended 5 */
  int32_t vae_tile; /* 0 untiled, or multiple of 16 >=128; recommended 256 */
  int32_t device;
  int32_t color_match; /* 0 or 1 */
  uint64_t seed;
} slopfab_seedvr2_options;
SLOPFAB_C_API int SLOPFAB_CALL slopfab_seedvr2_upscale(
    const slopfab_seedvr2_options* options, slopfab_seedvr2_read_fn read_frame,
    slopfab_seedvr2_write_fn write_frame, slopfab_seedvr2_cancel_fn cancelled,
    slopfab_seedvr2_progress_fn progress, void* user, uint64_t* frames_written);

/* Since 1.50: same streaming contract with explicit backend (0 CUDA, 1 Vulkan).
 * The original entry point uses CUDA when built, otherwise Vulkan. The options
 * structure is unchanged; device selects an ordinal within the chosen backend. */
SLOPFAB_C_API int SLOPFAB_CALL slopfab_seedvr2_upscale_backend(
    const slopfab_seedvr2_options* options, int32_t backend,
    slopfab_seedvr2_read_fn read_frame, slopfab_seedvr2_write_fn write_frame,
    slopfab_seedvr2_cancel_fn cancelled, slopfab_seedvr2_progress_fn progress,
    void* user, uint64_t* frames_written);

/* ABI 1.22: stream existing RGB frames through Real-ESRGAN x4plus.
 * Uses the callback contract above; input is width*height*3 packed floats,
 * output is (width*4)*(height*4)*3. Keeps one model loaded for the stream.
 * backend is 0 CUDA or 1 Vulkan; tile_size is 0..512 input pixels (0 untiled).
 * Frames are processed independently; Real-ESRGAN has no sampling seed.
 * The host owns codecs, timing, audio and any final resampling. */
SLOPFAB_C_API int SLOPFAB_CALL slopfab_realesrgan_upscale(
    const char* model_path, int32_t width, int32_t height, int32_t backend,
    int32_t tile_size, slopfab_seedvr2_read_fn read_frame,
    slopfab_seedvr2_write_fn write_frame, slopfab_seedvr2_cancel_fn cancelled,
    void* user, uint64_t* frames_written);

/* --- status ----------------------------------------------------------------
 *
 * Returned as `int` by every fallible function. The distinctions that carry
 * weight are INVALID_REQUEST versus RUNTIME — the first means the request
 * could never work and no file was opened to learn that, the second means it
 * was plausible and something failed doing it — and OUT_OF_MEMORY, which is
 * separated because the answer to it is a smaller geometry rather than a bug
 * report, and because it is the ordinary failure on a card that is also
 * driving a desktop. */
#define SLOPFAB_OK 0
/* A null pointer, an out-of-range index, or an id this build does not know. */
#define SLOPFAB_ERR_INVALID_ARGUMENT (-1)
/* The request cannot be resolved: an aspect outside 1:4..4:1, a canvas axis
 * that is not a multiple of 32, too few frames, a schedule shorter than one
 * step, or a tenth reference image. Nothing was read to determine it. */
#define SLOPFAB_ERR_INVALID_REQUEST (-2)
/* A path the caller named does not exist or cannot be read. */
#define SLOPFAB_ERR_NOT_FOUND (-3)
/* Host or device allocation failed. */
#define SLOPFAB_ERR_OUT_OF_MEMORY (-4)
/* The run started and failed: a malformed checkpoint, a driver error, a
 * decoder fault. */
#define SLOPFAB_ERR_RUNTIME (-5)
/* An exception with no better classification reached the boundary. */
#define SLOPFAB_ERR_UNKNOWN (-6)
/* The generation is still running, so what was asked for does not exist yet.
 * Also the status a generation holds until it finishes. */
#define SLOPFAB_ERR_NOT_READY (-7)
/* Stopped by `slopfab_generation_cancel`. Not a failure: nothing went wrong and
 * the message says only where it stopped. */
#define SLOPFAB_ERR_CANCELLED (-8)
/* A generation is already running in this process. See
 * `slopfab_generation_start`. */
#define SLOPFAB_ERR_BUSY (-9)
/* The requested feature has an input contract but no execution backend yet. */
#define SLOPFAB_ERR_UNSUPPORTED (-10)

/* The message belonging to the most recent failure **on the calling thread**,
 * or "" when the last call on this thread succeeded. Never null.
 *
 * Thread-local, so two threads cannot overwrite each other's diagnosis — and
 * therefore *not* where a run's failure lands, because the run fails on a
 * worker thread the caller never enters. Use `slopfab_generation_error` for
 * that. The pointer is valid until the next slopfab call on this thread. */
SLOPFAB_C_API const char* SLOPFAB_CALL slopfab_last_error(void);

/* Frees a string this library allocated — only ever the `char*` out-parameter
 * of `slopfab_describe_plan`. Null is a no-op. */
SLOPFAB_C_API void SLOPFAB_CALL slopfab_free_string(char* text);

/* --- CUDA runtime selection ------------------------------------------------
 *
 * Windows builds contain one CUDA 12.8 static-runtime fat binary and resolve
 * cuBLAS from an installed CUDA 13 or CUDA 12 toolkit on first use. The
 * default is "auto" (13, then 12); SLOPFAB_CUDA_VERSION provides the same
 * process-wide setting for hosts that prefer environment configuration.
 * Linux links the toolkit selected at build time: an explicit major must
 * match that toolkit. Builds without CUDA return ERR_RUNTIME from both calls.
 *
 * This setter is the DLL equivalent of slopfab.exe's --cuda-version option.
 * Call it before the first CUDA/cuBLAS operation. `version` is "auto", "13"
 * or "12". Selection is immutable after initialization, including if another
 * thread initialized it first.
 */
SLOPFAB_C_API int SLOPFAB_CALL slopfab_cuda_set_version(const char* version);

/* Initializes cuBLAS if necessary and writes the selected toolkit major (12
 * or 13). This is also a cheap host-side installation check before starting a
 * generation. `out_major` must not be null. */
SLOPFAB_C_API int SLOPFAB_CALL slopfab_cuda_loaded_major(int32_t* out_major);

/* --- ids -------------------------------------------------------------------
 *
 * Plain integers rather than enums, for the reason given for the status codes:
 * they cross the ABI as values, and a caller must be able to hold one this
 * header does not name. */

/* Which checkpoint a path names. An empty tokenizer path
 * selects the copy embedded in the library module. */
#define SLOPFAB_MODEL_TRANSFORMER 0
#define SLOPFAB_MODEL_TEXT_ENCODER 1
#define SLOPFAB_MODEL_TOKENIZER 2
#define SLOPFAB_MODEL_VIDEO_VAE 3
#define SLOPFAB_MODEL_AUDIO_VAE 4
/* Since 1.44: optional video decoder override (e.g. Sol-H3-VAE, CUDA/Vulkan).
 * VIDEO_VAE still supplies reference/anchor encoding. Empty path clears override. */
#define SLOPFAB_MODEL_VIDEO_DECODER 5
/* Since 1.57. Optional H3 audio refinement checkpoint. An empty path restores
 * the main transformer. Neither choice applies first-pass LoRAs. */
#define SLOPFAB_MODEL_AUDIO_REFINE_TRANSFORMER 6

/* Neural backend. Vulkan denoising accepts exact, flash2 and sage2, supports native
 * text-only conditioning, and never calls the CUDA conditioner. */
#define SLOPFAB_INFERENCE_CUDA 0
#define SLOPFAB_INFERENCE_VULKAN 1

#define SLOPFAB_VULKAN_ARITHMETIC_EXACT 0
#define SLOPFAB_VULKAN_ARITHMETIC_PORTABLE 1

/* Where a run is, in `slopfab_progress::stage`. Ordered, and a run may skip
 * several of them: no references, no audio VAE, synthetic latents. These
 * mirror slopfab::RunStage and must not be renumbered. */
#define SLOPFAB_STAGE_STARTING 0
#define SLOPFAB_STAGE_REFERENCES 1
#define SLOPFAB_STAGE_CONDITIONING 2
#define SLOPFAB_STAGE_TRANSFORMER_LOAD 3
#define SLOPFAB_STAGE_DENOISING 4
#define SLOPFAB_STAGE_VIDEO_DECODE 5
#define SLOPFAB_STAGE_AUDIO_DECODE 6
#define SLOPFAB_STAGE_DELIVERING 7
#define SLOPFAB_STAGE_FINISHED 8
#define SLOPFAB_STAGE_UPSCALING 9

/* --- handles --------------------------------------------------------------- */

typedef struct slopfab_request slopfab_request;
typedef struct slopfab_session slopfab_session;
typedef struct slopfab_generation slopfab_generation;
typedef struct slopfab_reference_video slopfab_reference_video;

/* Sessions isolate cached weights, conditioning and references. GPU execution is
 * still serialized. Requests and running generations retain shared ownership,
 * so destroying the session handle does not invalidate an attached request. */
SLOPFAB_C_API int SLOPFAB_CALL slopfab_session_create(slopfab_session** out_session);
SLOPFAB_C_API void SLOPFAB_CALL slopfab_session_destroy(slopfab_session* session);
SLOPFAB_C_API int SLOPFAB_CALL slopfab_session_clear(slopfab_session* session);
SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_set_session(slopfab_request* request,
                                                           const slopfab_session* session);

/* Decoded video/audio reference ingestion (no FFmpeg).
 *
 * Generation supports CUDA and Vulkan with a Ref2VA transformer. Video uses
 * the video VAE encoder; attached/standalone audio also needs an audio VAE
 * with floating-point encoder weights. Vulkan video references also require
 * floating-point encoder weights. Host frames and PCM never require FFmpeg.
 *
 * Video duration is 2..15 seconds. Frame times are relative to the clip start:
 * first time zero, subsequent times strictly increasing and below duration.
 * Dimensions stay constant. Row stride is positive, in bytes; only visible
 * pixels are read and RGBA alpha is ignored. Every append copies its input.
 *
 * Soundtracks are interleaved float PCM in [-1,1], mono or stereo, at a positive
 * native sample rate. float_count counts floats, not sample frames or bytes.
 * set_audio replaces the soundtrack and copies before returning. The start
 * offset is clip-relative; the soundtrack must end within the video duration.
 *
 * Attaching retains an immutable snapshot: the video handle may then be edited
 * or destroyed and input buffers reused. A failed setter leaves the handle
 * unchanged. Serialize access to each mutable video or request handle.
 *
 * Images precede video/audio inputs; video/audio inputs retain insertion order.
 * Animate mode instead packs its single driving video before its repainted image.
 * At most 9 images, 3 videos, 3 standalone audios, and 12 total references.
 * Videos and standalone audios each have a 15 second aggregate duration limit.
 * A video's soundtrack does not consume a standalone audio-reference slot.
 * Standalone audio references require at least one image or video in the
 * completed request; this is checked by slopfab_resolve_plan.
 */
SLOPFAB_C_API int SLOPFAB_CALL slopfab_reference_video_create(double duration_seconds,
                                                              slopfab_reference_video** out_video);
SLOPFAB_C_API void SLOPFAB_CALL slopfab_reference_video_destroy(slopfab_reference_video* video);
SLOPFAB_C_API int SLOPFAB_CALL slopfab_reference_video_append_rgb24(
    slopfab_reference_video* video, const uint8_t* pixels, size_t buffer_bytes, int32_t width,
    int32_t height, size_t row_stride_bytes, double timestamp_seconds);
SLOPFAB_C_API int SLOPFAB_CALL slopfab_reference_video_append_rgba8(
    slopfab_reference_video* video, const uint8_t* pixels, size_t buffer_bytes, int32_t width,
    int32_t height, size_t row_stride_bytes, double timestamp_seconds);
SLOPFAB_C_API int SLOPFAB_CALL slopfab_reference_video_set_audio_f32(
    slopfab_reference_video* video, const float* samples, size_t float_count, int32_t channels,
    int32_t sample_rate, double start_seconds);
SLOPFAB_C_API int SLOPFAB_CALL
slopfab_request_add_reference_video(slopfab_request* request, const slopfab_reference_video* video);
SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_add_reference_audio_f32(slopfab_request* request,
                                                                       const float* samples,
                                                                       size_t float_count,
                                                                       int32_t channels,
                                                                       int32_t sample_rate);

/* --- plan ------------------------------------------------------------------
 *
 * Everything a request implies that can be known without opening a weight
 * file. Filled by `slopfab_resolve_plan`, which is instant — so a host can
 * validate a request, show its geometry and estimate its cost before 20 GB of
 * I/O happens. */
typedef struct slopfab_plan {
  /* Internal generation canvas. Image edits pad to H3 alignment; delivered
   * slopfab_output dimensions equal the original source dimensions. */
  int32_t canvas_width;
  int32_t canvas_height;
  /* The frame count snapped up to the next 17*k + 5 the video VAE can encode,
   * which is what will actually be produced; exactly 1 in still-image mode. */
  int32_t aligned_frames;
  double duration_seconds;
  /* Forward passes the loop will run. Normally grid points minus one;
   * independent audio steps include all interleaved modality updates. */
  int32_t num_model_evaluations;
  /* Packed rows excluding text, which is not known until the prompt is
   * tokenised. Attention cost grows with the square of this. */
  int32_t sequence_rows_without_text;
  int32_t latent_frames;
  int32_t latent_height;
  int32_t latent_width;
  int32_t num_video_rows;
  int32_t num_audio_rows;
  int32_t num_audio_latents;
} slopfab_plan;

/* --- progress --------------------------------------------------------------
 *
 * Delivered on the worker thread, not the caller's: a callback that touches
 * host UI state must marshal to its own thread. `step` is -1 outside the
 * denoising loop and on entry before its first step completes; `total_steps`
 * is already set on denoising entry and is 0 where it means nothing. During
 * UPSCALING these fields instead report completed/total tiles (0/0 on entry).
 * Sol-H3-VAE VIDEO_DECODE reports completed/total transformer layers (0..24).
 * YuE2 CONDITIONING also reports completed ABC/semantic tokens: step is the
 * last completed zero-based token index, or -1 before any token completes.
 * Its total is an upper bound and shrinks when a phase ends early at EOS.
 * ACE Music v1 Flash counts metadata, optional ABC and music tokens this way.
 * MiniMax Music3 CONDITIONING uses the same convention for completed acoustic
 * frames, excluding the initial priming prediction, and revises its total at EOS.
 * Music DENOISING counts completed flow iterations across all chunks/windows,
 * without resetting. YuE2 and ACE midpoint iterations include two predictions.
 * Music block heartbeats may repeat a progress value for cancellation checks;
 * repeated callbacks do not indicate additional completed work. */
typedef struct slopfab_progress {
  int32_t stage; /* one of SLOPFAB_STAGE_* */
  int32_t step;
  int32_t total_steps;
  double elapsed_seconds;
} slopfab_progress;

typedef void(SLOPFAB_CALL* slopfab_progress_fn)(const slopfab_progress* progress, void* userdata);

/* Since 1.31. Writable sampling predictions, H3 CUDA and Vulkan. Called on
 * the worker thread before each advancing modality's outer sampler update,
 * after in-sampling native LCS. Output Tone/color/edge passes run later and
 * are not included in these buffers. Video precedes audio when both advance. Excludes inner
 * Langevin evaluations, fixed reference rows and pinned audio.
 * F32 CPU buffers in normalized model space: denoised = latent + sigma*velocity.
 * Video packing: [latent_frames, latent_height/2, latent_width/2, 24, 2, 2].
 * Audio packing: [2, audio_latents, 32]. count counts floats; row_width is 96
 * for video, 32 for audio. Geometry fields are zero for audio. step/total_steps
 * describe the modality schedule; evaluation is the joint schedule index.
 * Only denoised's contents may be changed; all pointers expire on return.
 * No-op callbacks preserve arithmetic exactly. Non-finite output fails the run.
 * Return 0 to continue, 1 to cancel, any other value to fail the run.
 * Callbacks must not throw, wait for/destroy this generation, or start another
 * generation. slopfab_generation_cancel is allowed. Keep callback/userdata alive
 * until generation completion, even if the request is destroyed or reused.
 * Vulkan synchronizes and transfers target buffers when this hook is enabled. */
typedef struct slopfab_sampling_step {
  uint32_t struct_size;
  int32_t modality; /* 0 video, 1 audio */
  int32_t step, total_steps, evaluation;
  float sigma, sigma_next;
  int32_t latent_frames, latent_height, latent_width, row_width;
  uint64_t count;
  const float* latent;
  float* denoised;
} slopfab_sampling_step;

typedef int(SLOPFAB_CALL* slopfab_sampling_fn)(const slopfab_sampling_step*, void* userdata);

/* Null callback clears the hook. Request snapshots copy the callback and
 * userdata values, not the pointed-to state. Native LCS is configured separately. */
SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_set_sampling_callback(slopfab_request* request,
                                                                     slopfab_sampling_fn callback,
                                                                     void* userdata);

/* Since 1.31. Calibrate H3 color and sharpness subspaces using the request's
 * video VAE and backend. Synchronous; run on an application worker thread.
 * Only the VAE encoder is loaded. colors: 8..4096 (recommended 64+), image_size:
 * 64..512 divisible by 32 (recommended 256). Progress is on the calling thread;
 * return 0 to continue, 1 to cancel, another value to fail. Null is allowed.
 * Writes a reusable safetensors calibration atomically on success only.
 * Its full VAE SHA256 is checked on generation. No Python/ComfyUI is required.
 * Calibration shares the process-wide generation lock (BUSY if occupied). */
typedef int(SLOPFAB_CALL* slopfab_lcs_progress_fn)(int32_t completed, int32_t total,
                                                   void* userdata);
SLOPFAB_C_API int SLOPFAB_CALL slopfab_lcs_calibrate(const slopfab_request* request,
                                                     const char* output_path, int32_t colors,
                                                     int32_t image_size,
                                                     slopfab_lcs_progress_fn progress,
                                                     void* userdata);

/* Load and snapshot calibration plus JSON settings. Null/empty path clears
 * native LCS and its mask, preserving the application callback. Null/empty JSON
 * selects neutral defaults. See docs/lcs.md for keys and ranges. Invalid calls
 * preserve prior settings. Files are read now, and may be removed afterwards.
 * color_stability/edge_stability act once on new output latents after joining;
 * they require fitted reference tensors and a spatial mask (or no mask). */
SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_set_lcs(slopfab_request* request,
                                                       const char* calibration_path,
                                                       const char* settings_json);
/* Optional copied F32 patch mask, frame-major. count is either one spatial
 * plane (latent_height/2 * latent_width/2), or all target video patch rows.
 * Values are [0,1]; null with count=0 clears. Native effects only. */
SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_set_lcs_mask(slopfab_request* request,
                                                            const float* values, size_t count);

/* --- output ----------------------------------------------------------------
 *
 * The decoded run, borrowed from the generation. **Every pointer here is owned
 * by the generation handle and dies with `slopfab_generation_destroy` or
 * `slopfab_generation_release_samples`** — at
 * the default geometry the video plane alone is over 2 GB, so it is handed
 * over by pointer rather than copied, and a host that wants to keep it past
 * the handle must copy it out.
 *
 * Video is planar float RGB in [0,1], shaped [channels][frames][height][width]
 * — channel-major, so the red plane for every frame precedes the green. That
 * is the decoder's own layout, kept rather than interleaved because converting
 * gigabytes to please a consumer that may want something else again is not the
 * library's call. `slopfab_generation_frame_rgba8` does the common conversion
 * for one frame at a time.
 *
 * Audio is interleaved float in [-1,1], `audio_channels` per frame. */
typedef struct slopfab_output {
  const float* video;
  size_t video_float_count;
  int32_t channels;
  int32_t frames;
  int32_t width;
  int32_t height;

  const float* audio; /* null when the run had no audio VAE */
  size_t audio_float_count;
  int32_t audio_channels;
  int32_t audio_sample_rate;
  int64_t audio_frames; /* per channel */

  /* Frames per second the request resolved to, for a host assembling a
   * container or scheduling playback. */
  double fps;

  double seconds_conditioning;
  double seconds_denoise;
  double seconds_video_decode;
  double seconds_audio_decode;
  double seconds_total;
  /* Evaluations actually run, and evaluations served from the previous
   * velocity. `steps_skipped` is zero unless a cache was turned on. */
  int32_t steps_computed;
  int32_t steps_skipped;
} slopfab_output;

/* Since 1.27. Wall-clock breakdown of seconds_video_decode, in seconds.
 * Compute includes decoder workspace allocation, transfers, kernels and tile
 * assembly. Cleanup includes decoder destruction and remaining host/file
 * teardown and instrumentation overhead. No additional GPU synchronization
 * is introduced to collect these timings. */
typedef struct slopfab_video_decode_timings {
  double seconds_prepare;
  double seconds_upscale;
  double seconds_model_open;
  double seconds_weight_load;
  double seconds_compute;
  double seconds_cleanup;
} slopfab_video_decode_timings;

/* Independent getter preserves the slopfab_output ABI. Requires a successful
 * completed generation. Timings remain available after release_samples.
 * The destination is not written when the call fails. */
SLOPFAB_C_API int SLOPFAB_CALL slopfab_generation_video_decode_timings(
    const slopfab_generation* generation, slopfab_video_decode_timings* out_timings);

/* --- request ---------------------------------------------------------------
 *
 * Created with the library defaults — 16:9, 124 frames, 50 steps, seed 0,
 * Euler, Flash2 — except that no output path is set and raw output is on,
 * because this API delivers pixels and writes nothing.
 *
 * Returns null only if allocation failed, with the reason on
 * `slopfab_last_error()`. Every setter copies what it is given, so the caller's
 * strings need not outlive the call, and every setter rejects a null handle
 * with SLOPFAB_ERR_INVALID_ARGUMENT rather than faulting. */
SLOPFAB_C_API slopfab_request* SLOPFAB_CALL slopfab_request_create(void);
/* Null/empty path or callback disables previews. The callback and userdata
 * must remain valid until the generation is destroyed. */
SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_set_preview(
    slopfab_request*, const char* vae_path, slopfab_preview_fn, void* userdata);
SLOPFAB_C_API void SLOPFAB_CALL slopfab_request_destroy(slopfab_request* request);

/* UTF-8, and on Windows genuinely UTF-8 rather than the active code page. */
SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_set_prompt(slopfab_request* request,
                                                          const char* utf8);

/* Reads the prompt out of a UTF-8 file, applying the same normalisation
 * `slopfab generate --prompt-file` does: a BOM, CR characters and surrounding
 * blank space are stripped. Long Context-IR prompts do not belong in a string
 * literal. SLOPFAB_ERR_NOT_FOUND if the file cannot be read. */
SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_set_prompt_file(slopfab_request* request,
                                                               const char* path);

/* Only the ratio matters: the short edge is fixed at 768 and the area capped
 * at the trained 768*1344. Setting an aspect clears any explicit resolution. */
SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_set_aspect(slopfab_request* request, int32_t width,
                                                          int32_t height);

/* A canvas named outright, which wins over the aspect. Both axes must be a
 * multiple of 32 and the ratio must stay inside 1:4..4:1, checked when the
 * plan is resolved. Unlike the aspect path the area is *not* capped: a caller
 * naming 1920x1088 gets it, and pays attention cost with the square of the
 * area. */
SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_set_resolution(slopfab_request* request,
                                                              int32_t width, int32_t height);

/* Snapped up to the next 17*k + 5 the video VAE can encode; `slopfab_plan`
 * reports what it became. */
SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_set_frames(slopfab_request* request, int32_t frames);

/* Selects the dedicated still-image path. When enabled, `frames` is ignored:
 * the plan contains one video latent frame, no target audio rows, and one
 * decoded output frame. The VAE repeats that latent across seven temporal
 * positions and retains phase 3 of the first position. This is a distinct
 * sampling mode and is not bit-equivalent to frame zero of a video request.
 * Disabling it restores the request's previous frame count. */
SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_set_still_image(slopfab_request* request,
                                                               int32_t enable);

/* Bounding-box inpainting. Each setter copies/decodes the source immediately,
 * validates the whole edit, and enables still-image mode. Failed setters leave
 * the request unchanged. Coordinates are source pixels, with exclusive right
 * and bottom edges. Strength is in (0,1]; feather is inward in pixels (>=0).
 * RGB24 permits positive row padding. Source dimensions are limited to 8192.
 * Outside the box, output pixels equal source RGB bytes divided by 255.
 * Requires Euler or re-noising, a VAE with encoder weights, and no sampling caches.
 * Attaching a new source clears any pixel mask.
 * Clearing the edit retains still-image mode. */
SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_set_image_edit_path(slopfab_request* request,
                                                                   const char* path, int32_t x,
                                                                   int32_t y, int32_t width,
                                                                   int32_t height, float strength,
                                                                   int32_t feather);
SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_set_image_edit_rgb24(
    slopfab_request* request, const uint8_t* pixels, size_t buffer_bytes, int32_t image_width,
    int32_t image_height, size_t row_stride_bytes, int32_t x, int32_t y, int32_t width,
    int32_t height, float strength, int32_t feather);
SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_clear_image_edit(slopfab_request* request);

/* Restore unchanged pixels from the edit source or first image reference when
 * output sizes match. 1 enables, 0 disables, -1 restores the model default
 * (on for Ideogram 4.6, off otherwise). Explicit edit masks are applied last;
 * outpainting and video outputs are excluded. */
SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_set_image_snapback(slopfab_request* request,
                                                               int enable);

/* Since 1.32. Attach a copied, source-sized U8 pixel mask to an existing image
 * edit. Overrides the rectangle and its feather: 0 preserves exactly, 255
 * replaces, and intermediate values blend source/generated pixels. Supply
 * feathering/antialiasing in the mask. Any nonzero pixel unlocks its H3 16x16
 * latent cell; final compositing enforces the exact pixel coverage.
 * Dimensions must equal the source; positive row padding is allowed and the
 * final row needs only width bytes. Empty selections are rejected; full-image
 * selections are allowed. Requires non-inverted editing. To invert a selection,
 * submit 255-value bytes; rectangular outpainting is a separate mode.
 * Copies before returning; failed calls leave the request unchanged. */
SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_set_image_edit_mask_u8(
    slopfab_request* request, const uint8_t* mask, size_t buffer_bytes,
    int32_t width, int32_t height, size_t row_stride_bytes);
/* Since 1.32. Remove the pixel mask, restoring the original rectangle and
 * feather. No-op if no mask is attached; null request is invalid. */
SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_clear_image_edit_mask(slopfab_request* request);

/* Since 1.20. Invert an existing image edit: use its box as source context and
 * generate all surrounding pixels together. Since 1.28, the default final blend
 * reaches into the source edge and sampling adds Langevin iterations (see below).
 * Requires zero feather, room outside
 * the box and at least one complete 16x16 latent cell within it. Failed calls
 * leave the edit unchanged. Ordinary image-edit setters reset this to disabled. */
SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_set_image_edit_invert_mask(
    slopfab_request* request, int32_t enable);

/* Since 1.28. Outpaint final edge blend: odd kernel size in [1,51], default 9.
 * Expands the generated mask into the source box, Gaussian-feathers it, then
 * alpha-blends. 1 preserves the entire box exactly; larger values preserve its
 * interior beyond a kernel_size-1 pixel band on edges facing generated space.
 * Requires an inverted image edit. Failed calls leave the edit unchanged.
 * Attaching a new source resets the kernel to 9. */
SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_set_outpaint_blend_overlap(
    slopfab_request* request, int32_t blend_overlap);

/* Since 1.28. Extra Langevin iterations per outpaint denoising step, in [0,100].
 * Default 5; 0 disables refinement. Each iteration adds one model evaluation.
 * Requires an inverted image edit; supports CUDA/Vulkan Euler and re-noising.
 * New image-edit sources reset to 5; failed calls leave settings unchanged.
 * Progress may repeat the current schedule step between inner evaluations so
 * cancellation remains responsive. Output steps_computed includes these calls. */
SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_set_outpaint_langevin_steps(
    slopfab_request* request, int32_t steps);

/* Family also accepts ideogram4.6: experimental V4-compatible generation and reference editing,
 * with Qwen3-VL-8B, FLUX.2 VAE, CUDA or portable Vulkan and flash2 attention.
 * Since 1.30. Family is h3, moss, fibo2 (since 1.34), krea2, yue2, minimax_music3
 * (since 1.37), ace_music_v1_flash, ph3_image, h3_image, or empty for checkpoint detection.
 * ACE Music v1 Flash uses a single TRANSFORMER bundle on CUDA or portable Vulkan.
 * It supports full or off ABC planning and defaults to 16 midpoint steps.
 * Both ACE and YuE2 can compose or render each other's music codes on either backend.
 * P-H3 Image supports native text-to-image with its matching text encoder and VAE.
 * MOSS is image-only and uses CUDA/flash2, Qwen3.5-9B and the FLUX.2 small VAE.
 * Krea 2 uses CUDA or portable Vulkan, flash2, Qwen3-VL-4B and Qwen-Image VAE;
 * defaults to 8 steps, CFG 0.
 * Supply paths using the existing model-path setter, including TOKENIZER and
 * VIDEO_VAE. Family selection does not download/discover files in the C API. */
/* Replace music settings with a JSON object. Fields: lyrics, duration (seconds),
 * planning (full/melody/off), abc, temperature, top_p, top_k,
 * repetition_penalty, semantic_guidance, flow_guidance, abc_max_tokens, flow_sampler.
 * Since 1.37. Music returns audio-only samples through the existing result API. */
SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_set_music_settings(
    slopfab_request* request, const char* settings_json);
/* Since 1.56. Write a replayable music archive at generation time.
 * compose_only=1 stops before flow and returns no samples. With 0 the archive
 * also includes rendered latents and normal sample delivery is unchanged.
 * An empty path with 0 disables the dump. Existing files are replaced. */
SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_set_music_dump(
    slopfab_request* request, const char* path, int32_t compose_only);
/* Snapshot the composition now. Empty path clears it. Select the renderer
 * with the usual model family and checkpoint setters. No prompt or duration
 * is needed. An explicit request seed overrides the saved seed. */
SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_set_music_composition(
    slopfab_request* request, const char* path);
SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_set_model_family(
    slopfab_request* request, const char* family);
/* Since 1.30. MOSS CFG and negative-branch block skipping. Defaults: CFG 3,
 * empty negative prompt, skip layer 22. count=0 disables skipping; otherwise
 * indices must be in [0,42). Krea 2 uses cond + scale*(cond-uncond); pass count=0.
 * Failed calls leave the request unchanged. */
SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_set_image_guidance(
    slopfab_request* request, float scale, const char* negative_prompt,
    const int32_t* skip_layers, int32_t count);

/* Requested denoising updates, at least 1. H3 adds terminal zero as an
 * extra grid endpoint. Fixed grids determine their own update count; snapping
 * the training grid can remove duplicate steps. An unset count inherits model
 * defaults. */
SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_set_steps(slopfab_request* request, int32_t steps);

/* Since 1.21. Experimental independent audio updates, in [1,1000000].
 * Zero clears this explicit override.
 * Without an inherited audio_steps setting, audio follows the video grid.
 * Extra updates run the shared transformer and hold video fixed between its
 * updates. Requires generated target audio; unsupported with FastH3 V2 or
 * approximate caches when counts differ. No quality improvement is guaranteed.
 * This changes sampling.audio_steps; set_sampling_settings replaces it. */
SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_set_audio_steps(slopfab_request* request,
                                                               int32_t steps);

/* Since 1.57. Freeze the generated H3 video and refine the audio for 1..64
 * additional steps. Use strength in (0,1] (0.08 for light refinement, 1 for
 * new audio) and downsample >= 1 (1 keeps full video context). With zero
 * steps, disable refinement and clear the optional checkpoint override.
 * Set SLOPFAB_MODEL_AUDIO_REFINE_TRANSFORMER for a separate H3 checkpoint. */
SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_set_audio_refinement(
    slopfab_request* request, int32_t steps, float strength, int32_t downsample);

SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_set_seed(slopfab_request* request, uint64_t seed);

/* `which` is one of SLOPFAB_MODEL_*. There is no discovery here: unlike the
 * CLI, which looks beside its own executable, a host names every checkpoint it
 * wants used. */
SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_set_model_path(slopfab_request* request,
                                                              int32_t which, const char* path);

/* Upscaling method identifiers. Further implementations can be added without
 * changing the request API. Unknown identifiers are rejected. */
#define SLOPFAB_UPSCALE_REALESRGAN 1
#define SLOPFAB_UPSCALE_SEEDVR2 2
#define SLOPFAB_UPSCALE_IMAGESR 3

/* Since 1.24. Optional H3 3D conv v1 latent upscaling on CUDA or Vulkan,
 * before video VAE decoding. path is copied; an empty string disables it.
 * scale must be finite in [1,4]; decoded sizes round to multiples of 32.
 * temporal_chunking is 0 or 1 (32-frame segments, as in the reference node).
 * Saved/returned latents retain their diffusion resolution. Pixel upscaling
 * can be configured separately and runs after decode. Image editing rejects
 * latent upscaling. Reports progress using SLOPFAB_STAGE_UPSCALING. */
SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_set_latent_upscaler(slopfab_request* request,
                                                                   const char* path, float scale,
                                                                   int32_t temporal_chunking);

/* Optional postprocessing on the selected inference backend. Method is one of
 * SLOPFAB_UPSCALE_*. REALESRGAN requires RealESRGAN_x4plus safetensors weights.
 * IMAGESR uses weights/vae/flux1-ae.safetensors, 4x and creativity 4. Set
 * tile_size to an even latent side in [16,128]. It ignores both padding
 * fields and reports three stages per tile (encode, restore, decode).
 * Empty path disables it. For REALESRGAN, tiles use input pixels and 0 means
 * full-frame inference. Defaults: 128/10/10. Output width/height are multiplied
 * by four; the generation plan still describes the original diffusion canvas.
 * Progress uses UPSCALING with step/steps counting completed/total tiles.
 * Image editing cannot be combined with upscaling. */
SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_set_upscaler(slopfab_request* request,
    int32_t method, const char* model_path, int32_t tile_size, int32_t tile_pad, int32_t pre_pad);

/* ABI 1.20: select SeedVR2 for generated output and configure its VAE, target
 * dimensions, temporal segments and seed. Copies options and both paths.
 * Width/height are output dimensions, as in the streaming API above.
 * set_upscaler(SEEDVR2, ...) also works with 4x output and the default VAE path;
 * its tile_size specifies VAE output pixels, while tile/pre padding is unused. */
SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_set_seedvr2_options(
    slopfab_request* request, const slopfab_seedvr2_options* options);

/* Optional safetensors containing F32 `prompt_embedding` [L,5120]. Reference
 * runs also require I32/I64 `text_token_tags` [L]. Both backends bypass Qwen
 * and tokenization entirely when this is supplied, including video references. */
SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_set_prompt_embedding_path(slopfab_request* request,
                                                                         const char* path);

/* Since 1.10. Enable the Viggle-Animate recipe: four sigma boundaries, Euler,
 * fixed conditioning, driving video before one repainted image, and references
 * resized to the target short edge. Without an explicit canvas, derive it
 * from the driving video on a 32-pixel grid. Supply the converted shipped
 * embedding with set_prompt_embedding_path, the Viggle transformer and its
 * distillation LoRA separately. Step count can be changed after this call.
 * preserve_driving_audio pins the attached soundtrack in clean target rows;
 * otherwise the soundtrack is omitted from references and audio is generated.
 * Disabling clears these two mode flags but retains other request settings. */
SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_set_animate(slopfab_request* request, int32_t enable,
                                                           int32_t preserve_driving_audio);

/* Since 1.51. Viggle Remake: mode is "swap", "edit", or "" to disable.
 * Requires one source video, 1..4 painted images and a six-section H3 prompt.
 * Defaults to the trained six-step Euler grid; set_steps selects other counts
 * with a uniform base schedule and shifts 12/3. Preserves the source soundtrack
 * through the audio VAE (silence for a silent source). A merged Remake INT8
 * transformer needs no LoRA; a pruned FL2VA base needs the matching mode LoRA.
 * References set appearance; set_remake_pins also anchors them on the timeline. */
SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_set_remake(slopfab_request* request, const char* mode);

/* Since 1.53. Optional zero-based frame per reference image, in image order.
 * count=0 clears pins; otherwise count must be 1..4. Frame bounds and matching
 * reference count are validated at plan resolution. Keyframes remain while
 * video sigma >= keyframe_until, in [0,1] (upstream default 0.9). */
SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_set_remake_pins(slopfab_request* request,
    const int32_t* frames, size_t count, float keyframe_until);

/* Since 1.52. Open-H3-Regenerate-2K-IC: "up3", "up4", "hf8", or "" to disable.
 * Pass the published silence latent and (for up3/up4) H3 latent upscaler paths.
 * Add the IC and HyperFlow LoRAs separately with add_lora; use a Ref2VA base,
 * one 124-frame draft video, and a multimodal Qwen encoder. Default: 2560x1440.
 * No weight discovery occurs in the C API. Strings are copied. */
SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_set_regenerate_2k(
    slopfab_request* request, const char* mode, const char* silence_path, const char* upsampler_path);

/* Since 1.13. Synchronously prepare an adapter's AdaLN grid outside inference.
 * adapter_path is a nonempty UTF-8 path; width is the positive base transformer
 * hidden width. Validates an embedded grid or atomically replaces the adapter
 * with a copy containing its local companion grid. Requires write access and
 * temporary space for a full adapter copy when embedding. Close other readers
 * of that adapter before calling; do not prepare it during generation.
 * reserved must be zero; the former download option is no longer supported.
 * Only local assets are used. No GPU work occurs.
 * Returns INVALID_ARGUMENT for null/empty paths, nonpositive widths or nonzero
 * reserved values; file,
 * grid and preparation errors use the usual runtime status/last_error contract.
 * Repeating the call on a valid embedded grid succeeds without rewriting it. */
SLOPFAB_C_API int SLOPFAB_CALL slopfab_prepare_lora_grid(const char* adapter_path, int32_t width,
                                                         int32_t reserved);

/* H3 attention/MLP LoRA adapters, combined by summing their updates. Paths are copied.
 * A finite strength may be zero (disabled) or negative. */
SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_add_lora(slopfab_request* request, const char* path,
                                                        float strength);
SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_clear_loras(slopfab_request* request);

/* ComfyUI H3 refmod safetensors (image/video/audio, v5 bundles since 1.17). Loads and owns
 * the latents immediately; later file changes do not affect queued requests.
 * strength: 0..1 (0 disables), copies: 1..10. Requires a Ref2VA transformer.
 * Refmods follow native references and do not alter the text prompt. Since 1.8.
 * A bundle expands in member order; strength/copies apply to every member.
 * Any invalid member rejects the whole addition, leaving the request unchanged. */
SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_add_refmod(slopfab_request* request,
                                                          const char* path, float strength,
                                                          int32_t copies);
SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_clear_refmods(slopfab_request* request);

/* Since 1.17. Synchronous text-only encoding and atomic safetensors export.
 * Uses only request prompt, text-encoder/tokenizer paths, inference backend and
 * arithmetic settings. Other fields, including media/references, are ignored.
 * No transformer/VAE is loaded; CUDA encoding streams weights. Requires an
 * explicit text encoder path and nonempty prompt. The request is not modified.
 * Returns BUSY if generation or another export is active. The caller must not
 * mutate/destroy the request during this call. Load with set_prompt_embedding_path.
 * Exported conditioning replaces the entire prompt; it is not a text RefMod. */
SLOPFAB_C_API int SLOPFAB_CALL slopfab_export_prompt_embedding(const slopfab_request* request,
                                                               const char* output_path);

/* Since 1.18. Synchronously encode attached raw references into a RefMod file.
 * Uses add_reference_image paths, add_reference_video frames/soundtracks, and
 * add_reference_audio_f32 PCM, plus VIDEO_VAE/AUDIO_VAE paths and backend.
 * Images precede media; video soundtracks become separate audio members after
 * their video. One member saves v4; multiple members save a mixed v5 bundle.
 * Only the needed VAEs are loaded. Prompt, text encoder, transformer, generation
 * size/seed, existing RefMods and LoRAs are ignored. Visual posterior seed is 42.
 * short_edge: 0 selects 768, otherwise a multiple of 32 in 32..768. Aspect is
 * retained, area capped at 768*1344. Video is sampled at 24 fps and snapped down
 * to 17*n+5 frames; existing 2..15 second input limits apply. Audio becomes
 * planar stereo at 32 kHz. Name/description may be NULL; descriptions are metadata.
 * Saves clean normalized F32 latents atomically; parent directory must exist.
 * Returns BUSY during generation/another export. Do not mutate/destroy request
 * during this call. File-backed images must remain readable until it returns.
 * Load with add_refmod; no source media is needed after successful export. */
SLOPFAB_C_API int SLOPFAB_CALL slopfab_export_refmod(const slopfab_request* request,
                                                     const char* output_path, const char* name,
                                                     const char* description, int32_t short_edge);

/* Since 1.17. Package existing standalone/bundle files into a v5 RefMod bundle.
 * Inputs are flattened in order (1..256 resulting members); no GPU work occurs.
 * Member dtypes and metadata are preserved. Nullable name/description override
 * container metadata inherited from the first input bundle, if any. Otherwise
 * the default name is the output stem. Output is replaced atomically on success.
 * Descriptions are metadata only; no text is inserted into generation prompts. */
SLOPFAB_C_API int SLOPFAB_CALL slopfab_save_refmod_bundle(const char* const* paths,
                                                          int32_t path_count,
                                                          const char* output_path, const char* name,
                                                          const char* description);
#define SLOPFAB_SCHEDULE_DEFAULT 0
#define SLOPFAB_SCHEDULE_TAOMATE_3STEP 1
#define SLOPFAB_SCHEDULE_DMAD_4STEP 2 /* Four evaluations with fresh re-noising, shifts 12/2. */
#define SLOPFAB_SCHEDULE_BETA 3 /* Beta quantiles; alpha=beta=0.6 unless sampling JSON overrides. */
/* TaoMate uses three evaluations and overrides the ordinary step count.
 * Requires an enabled TaoMate adapter and no step/block caches; defaults to Euler.
 * DMAD (since 1.16) is a settings alias for four re-noising evaluations at
 * shifts 12/2. New recipes can use set_sampling_settings, including sampler. */
SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_set_schedule(slopfab_request* request,
                                                            int32_t schedule);

// Replace explicit sampling overrides with a version-1 JSON object (see
// docs/sampling_settings.md). Null JSON clears overrides. Model and enabled
// LoRA metadata defaults are resolved during validation; existing ABI structs
// and schedule enum values are unchanged.
SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_set_sampling_settings(slopfab_request* request,
                                                                     const char* json);
SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_set_conditioning_settings(slopfab_request* request,
                                                                         const char* json);

/* Since 1.55. Opt in to approximate reference replay within CUDA H3 sampling.
 * Accepts 0 (default) or 1. Uses RAM or a temporary disk cache. */
SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_set_reference_cache(slopfab_request* request,
                                                                   int32_t enabled);

/* Optional MotionCache on CUDA/Vulkan. Disabled on new requests. Defaults:
 * threshold .15, strength 1, warmup 4, max skips 2, range 0.15..0.95, subsample 8.
 * threshold 0 disables reuse. Requires ordinary Euler denoising; incompatible
 * with FastH3 V2, TaoMate and Animate. Failed setters leave the request intact.
 * Ranges: threshold 0..1, strength 0..4, warmup 2..20, skips 1..10,
 * 0 <= start < end <= 1, subsample 1..32. Boolean arguments accept 0 or 1. */
SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_set_motion_cache(
    slopfab_request* request, int32_t enabled, float reuse_threshold, float motion_strength,
    int32_t warmup_steps, int32_t max_consecutive_skips, float start_percent, float end_percent,
    int32_t subsample_factor, int32_t verbose);

/* Ordered subject/style/scene references; presence selects the Ref2VA task and
 * this order labels the images in the packed sequence. At most nine, and the
 * tenth is refused here rather than at run time. Requires a Ref2VA transformer
 * checkpoint — FL2VA weights are not compatible.
 *
 * Decoding is by path because that is what the pipeline consumes. Which
 * formats are readable depends on the build: PPM always, and everything the
 * platform image APIs or a runtime-loaded FFmpeg can open otherwise. A host
 * that already holds pixels should write a PPM, which is a 15-byte header and
 * the bytes. */
SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_add_reference_image(slopfab_request* request,
                                                                   const char* path);

/* "none", "flash2" (the default), "sage2", "sol", "sol-experimental", "veda" or
 * "exact". Exact selects the pinned deterministic cooperative H3 arithmetic;
 * it never remaps to another implementation. Named by string rather than by id
 * so that an attention implementation can be added without a new constant in
 * this header. */
SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_set_attention(slopfab_request* request,
                                                             const char* mode);

/* Since 1.29. Configure VEDA on CUDA or Vulkan. Select "veda" with set_attention.
 * predictor_path is a local VEDA safetensors bundle; empty clears it.
 * generated_sparsity is "trained" (also used for NULL), a skipped percentage
 * such as "90%", or a kept tile count such as "32". Reference attention is dense.
 * Strings are copied. This does not download weights. */
SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_set_veda(slopfab_request* request,
                                                        const char* predictor_path,
                                                        const char* generated_sparsity);

/* Selects the neural backend. Defaults to CUDA when built, otherwise Vulkan. */
SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_set_inference_backend(slopfab_request* request,
                                                                     int32_t backend);

/* Since 1.15. Selects the Vulkan arithmetic policy. Linux defaults to PORTABLE;
 * other platforms default to EXACT. PORTABLE uses device feature checks and
 * does not promise CUDA bit parity. EXACT requires a qualified device/driver.
 * This is separate from the attention algorithm selected by set_attention.
 * CUDA inference ignores this option. Music requires PORTABLE (since 1.38).
 * Unknown policies are rejected. */
SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_set_vulkan_arithmetic(slopfab_request* request,
                                                                     int32_t policy);

/* Skip conditioning and denoising and feed the decoders seeded noise. Not a
 * useful video, but it exercises both VAEs and the colour transform against
 * real weights without loading 44 GB of conditioner and transformer — which
 * makes it the cheap way for a host to prove its own plumbing. */
SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_set_synthetic_latents(slopfab_request* request,
                                                                     int32_t enable);

/* Progress prose on the process's stdout. On by default, because the library
 * default is on; a GUI host wants it off and the progress callback instead. */
SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_set_verbose(slopfab_request* request,
                                                           int32_t enable);

/* Enable on each serial request to retain conditioning, references, tokenizer
 * and compatible CUDA H3 weights, including streamed layers. Off by default.
 * Use slopfab_session_clear for an attached session. The default session uses
 * `slopfab_reused_models_clear`; overlapping generations remain forbidden. */
SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_set_reuse_models(slopfab_request* request,
                                                                int32_t enable);

/* --- saved latents and continuation ----------------------------------------
 * All functions are optional. Existing generations keep their old memory and
 * file behavior unless saving or retention is requested. Archives contain
 * normalized FP32 video AND audio, geometry, and the cumulative timeline.
 */

/* Save the completed (joined, when continuing) latents before VAE decode.
 * Null or empty path disables saving. A later decode failure does not remove
 * the saved archive. Does not require retention. */
SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_set_save_latents(slopfab_request* request,
                                                                const char* path);

/* Keep a shared immutable latent snapshot on the generation handle. Default
 * off. Required for generation_save_latents and set_continuation_generation. */
SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_set_retain_latents(slopfab_request* request,
                                                                  int32_t enable);

/* Since 1.42. Upscale completed H3 latents without diffusion or VAE decoding.
 * File inputs are loaded immediately; generation inputs must have successfully
 * completed with retained latents. Inputs remain unchanged and may be destroyed
 * after start returns. A successful job automatically retains the enlarged clip:
 * use generation_save_latents or attach it as continuation/ending/bridge source.
 * Canvas and packed video grow; audio, frame count and normalization are preserved.
 * Reuses generation wait/status/error/cancel/destroy; generation_output returns
 * INVALID_REQUEST because no pixels/audio samples are decoded. Progress reports
 * STARTING, UPSCALING (completed/total work), FINISHED on the worker thread.
 * Uses the same single-operation BUSY guard as generation. Backend is
 * SLOPFAB_INFERENCE_CUDA/VULKAN, scale is [1,4], temporal_chunking is 0/1.
 * Checkpoint path is copied and read by the worker; keep that file available.
 * Empty checkpoint paths are rejected, even for a 1x no-op. */
SLOPFAB_C_API int SLOPFAB_CALL slopfab_latent_upscale_file_start(
    const char* source_path, const char* checkpoint, float scale, int32_t temporal_chunking,
    int32_t backend, slopfab_progress_fn callback, void* userdata,
    slopfab_generation** out_generation);
SLOPFAB_C_API int SLOPFAB_CALL slopfab_latent_upscale_generation_start(
    const slopfab_generation* source, const char* checkpoint, float scale,
    int32_t temporal_chunking, int32_t backend, slopfab_progress_fn callback,
    void* userdata, slopfab_generation** out_generation);

/* Since 1.43. Upscale saved latents, then decode video and optional audio in
 * process. No diffusion or muxing. Retains the enlarged archive for save_latents;
 * generation_output exposes decoded samples. Original archive is unchanged.
 * The same scale, backend, cancellation and lifetime rules apply as above. */
SLOPFAB_C_API int SLOPFAB_CALL slopfab_latent_upscale_decode_file_start(
    const char* source_path, const char* checkpoint, float scale,
    const char* video_vae, const char* audio_vae, int32_t backend,
    slopfab_progress_fn callback, void* userdata, slopfab_generation** out_generation);

/* Load an owning snapshot now, so deleting/replacing the file later is safe.
 * overlap_frames must be 17*k+5, at least 5, and fit in the source. With
 * continuation set, request frames means NEW frames (rounded up to a multiple
 * of 17). The source canvas is inherited unless an explicit matching canvas
 * is set. Output pixels and saved latents contain the full extended clip.
 * Synthetic and still-image generation cannot continue. */
SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_set_continuation_file(slopfab_request* request,
                                                                     const char* path,
                                                                     int32_t overlap_frames);

/* Share retained latents from a successful generation; source may be destroyed
 * after this returns. No disk I/O and no latent buffer copy. */
SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_set_continuation_generation(
    slopfab_request* request, const slopfab_generation* source, int32_t overlap_frames);
SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_clear_continuation(slopfab_request* request);

/* Since 1.23. Experimental: constrain target video/audio overlap to the source
 * at each noise level. enable must be 0 or 1; default is 0. May be set before
 * attaching a source, but planning requires continuation when enabled. No
 * approximate caches. clear_continuation also disables this option. */
SLOPFAB_C_API int SLOPFAB_CALL
slopfab_request_set_continuation_lock_overlap(slopfab_request* request, int32_t enable);

/* Since 1.47: regenerate the last N frames of a locked overlap and splice the
 * complete sampled window into the joined output. N must be a multiple of 17
 * smaller than overlap_frames. Zero preserves the entire previous clip.
 * clear_continuation resets this option. */
SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_set_continuation_regenerate_frames(
    slopfab_request* request, int32_t frames);

/* Since 1.45. Persistent original-clip video anchors for continuation.
 * capstone=0 locks only the front keystone; capstone=1 also appends the original
 * clip's last single-frame latent as clean context during model calls.
 * lock_after_steps counts video updates before appending it (0 = immediate).
 * It must be nonnegative and, with an active capstone, less than the resolved
 * video update count. Use 4 for an eight-update schedule.
 * The source must be completed retained H3 video with the continuation canvas.
 * File attachment owns a snapshot; generation attachment retains shared ownership.
 * Replacing/clearing continuation does not clear this source. Without a
 * continuation it is dormant. Active use locks both video/audio overlap.
 * Frame zero is restored before output; capstone context never enters sampler
 * output or audio. Frames still means NEW output frames, with no extra tail.
 * Other ending anchors, source initialization and approximate caches are rejected;
 * capstone also requires attention without VEDA.
 * Failed setters leave the previous configuration attached. */
SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_set_keystone_file(
    slopfab_request* request, const char* path, int32_t capstone, int32_t lock_after_steps);
SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_set_keystone_generation(
    slopfab_request* request, const slopfab_generation* source,
    int32_t capstone, int32_t lock_after_steps);
SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_clear_keystone(slopfab_request* request);

/* Since 1.49: experimental H3 continuation context noise, independent of Keystone.
 * strength is [0,1], 0 disables (default); try 0.8. ease=0 uses a linear fade,
 * ease=1 a squared fade. skip_first=1 leaves the first held slice clean.
 * Keystone always stays clean; noise fades to zero at the join. Held video is
 * restored before output; audio is unchanged. Enables overlap locking and is
 * dormant without continuation, so the same request can generate the first shot.
 * Requires fresh-noise denoising without caches, edits, transitions, source
 * initialization or ending anchors. Both flags must be 0 or 1. */
SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_set_context_noise(
    slopfab_request* request, float strength, int32_t ease, int32_t skip_first);

/* Since 1.41. Experimental: initialize newly generated video from the source's
 * final latent slice mixed with noise, with a matching partial video schedule.
 * enable is 0/1; noise_strength is finite in (0,1] (1 = fresh noise).
 * Requires H3 continuation; supports an optional ending anchor. Always locks
 * boundary video/audio; new audio keeps its normal full-noise schedule.
 * No approximate caches or fixed/distilled grids. May be set before attaching
 * the source; clear_continuation disables it. Default off. No motion guarantee. */
SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_set_continuation_source_init(
    slopfab_request* request, int32_t enable, float noise_strength);

/* Since 1.39. Guide the ending of H3 video generation or continuation toward
 * an image, resized to the target canvas. Fixed conditioning, not exact pixel
 * replacement. Supports FL2VA and compatible Ref2VA weights on CUDA/Vulkan.
 * Path is copied; file is read during generation. NULL/empty clears the anchor.
 * Independent of continuation: clearing either leaves the other intact. */
SLOPFAB_C_API int SLOPFAB_CALL
slopfab_request_set_end_anchor(slopfab_request* request, const char* path);

/* Since 1.54. Guide the opening of H3 video toward an image, resized to the
 * target canvas at its first rotary time. Supports FL2VA (including pi-H3)
 * and compatible Ref2VA on CUDA/Vulkan. Combine with set_end_anchor for
 * first+last conditioning. Requires the video VAE encoder, not pixel copying.
 * Incompatible with continuation. NULL/empty clears only the opening anchor. */
SLOPFAB_C_API int SLOPFAB_CALL
slopfab_request_set_start_anchor(slopfab_request* request, const char* path);

/* Since 1.40. Preserve a completed ending segment's video AND audio latents.
 * context_frames is 17*k+5 (>=5), fitting in the source; its opening context
 * is locked during sampling. Without continuation, frames means NEW lead-in
 * frames (>0), rounded up to a multiple of 17. With continuation, frames means
 * a NEW gap, rounded up to 17*k+12 (minimum 12); both sources are retained in full and
 * both boundary contexts are locked, regardless of continuation_lock_overlap.
 * Output/save/retention contain the full joined clip. Canvas is inherited;
 * any beginning must match. Use compatible H3 VAE normalization throughout.
 * File sources load now; generation sources require successful completion and
 * retained latents. Ownership survives file deletion/source destruction.
 * Failed setters leave the previous anchor intact. Other references and
 * continuation remain attached. Incompatible with the image ending anchor,
 * explicit bridge, transitions, still images, Animate, pinned audio, initial
 * latents, synthetic generation and approximate caches. */
SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_set_end_anchor_file(
    slopfab_request* request, const char* path, int32_t context_frames);
SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_set_end_anchor_generation(
    slopfab_request* request, const slopfab_generation* source, int32_t context_frames);
/* Clears only the latent ending source/context. */
SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_clear_end_anchor_latents(slopfab_request* request);

/* Since 1.26. Bridge retained clips without VAE re-encoding. Margins replace
 * the left tail/right head and must be nonnegative multiples of 17 frames.
 * context_frames is 17*k+5 (>=5), fitting outside each margin. Both contexts
 * are constrained during sampling. Request frames means the added GAP, rounded
 * up to 17*k+12 (minimum 12); output/save/retention contain the full joined clip.
 * Sources must be completed videos with matching canvas/geometry and compatible
 * VAE normalization. Files are loaded now; generation sources require retention.
 * Snapshots survive destruction of the sources. A failed setter changes nothing.
 * Existing image/media/refmod references stay attached, allowing a reusable
 * request to carry the same original references through successive bridges.
 * Incompatible with continuation, imported-video transitions, still images,
 * Animate, pinned audio, initial latents and approximate denoising caches. */
SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_set_latent_bridge_files(
    slopfab_request* request, const char* left_path, const char* right_path,
    int32_t left_margin_frames, int32_t right_margin_frames, int32_t context_frames);
SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_set_latent_bridge_generations(
    slopfab_request* request, const slopfab_generation* left, const slopfab_generation* right,
    int32_t left_margin_frames, int32_t right_margin_frames, int32_t context_frames);
/* Clears only bridge sources/settings; original references remain attached. */
SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_clear_latent_bridge(slopfab_request* request);

/* Since 1.14. Encode imported reference videos as temporal latent guides.
 * mode 0 disables, 1 extends the tail of video 1, 2 bridges from the tail of
 * video 1 to the head of video 2. Requires exactly one/two videos, no other
 * references, Animate, still image, or saved-latent continuation. Each source
 * must contain at least 22 frames at 24 fps. Boundary clips are encoded at the
 * target canvas; audio is generated from the prompt, not copied. Frames and
 * output describe only the newly generated segment. Planning does no encoding. */
SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_set_video_transition(slopfab_request* request,
                                                                    int32_t mode);

/* Save retained latents after a successful generation. NOT_READY while
 * running; INVALID_REQUEST when retention was not enabled. */
SLOPFAB_C_API int SLOPFAB_CALL slopfab_generation_save_latents(const slopfab_generation* generation,
                                                               const char* path);

/* --- plan ------------------------------------------------------------------ */

/* Resolves `request` into `out_plan`. Reads no weights. With continuation,
 * aligned_frames/duration describe the full output; latent sizes and row
 * counts describe the bounded sampling window, including hidden overlap.
 * SLOPFAB_ERR_INVALID_REQUEST, with the reason on `slopfab_last_error()`, if the
 * request cannot be satisfied. */
SLOPFAB_C_API int SLOPFAB_CALL slopfab_resolve_plan(const slopfab_request* request,
                                                    slopfab_plan* out_plan);

/* The human-readable summary the CLI prints for `--dry-run`. On SLOPFAB_OK,
 * `*out_text` holds a NUL-terminated string the caller must release with
 * `slopfab_free_string`; on failure it is null. */
SLOPFAB_C_API int SLOPFAB_CALL slopfab_describe_plan(const slopfab_request* request,
                                                     char** out_text);

/* --- generation ------------------------------------------------------------
 *
 * Starts the run on a worker thread and returns immediately. The request is
 * copied, so the caller may destroy or reuse theirs as soon as this returns —
 * the only sane contract when the run outlives the call by minutes.
 *
 * The request is resolved before the thread starts, so an unsatisfiable one
 * comes back as SLOPFAB_ERR_INVALID_REQUEST here rather than as a handle that
 * fails a millisecond later. `callback` may be null.
 *
 * **One at a time.** The CUDA context and the device
 * arena are process-global, so a second start while one is still running
 * returns SLOPFAB_ERR_BUSY rather than corrupting the first. The run holds that
 * claim until it finishes, not until its handle is destroyed — so a caller may
 * start the next generation while still reading the previous one's pixels.
 * Serialise in the host if you want a queue; this only refuses to overlap. */

/* Releases reusable models in the default session. Returns
 * SLOPFAB_ERR_BUSY if a generation is active, so the cache can never be freed
 * while its worker is reading it. Finished generation pixel buffers are
 * independent and remain valid. */
SLOPFAB_C_API int SLOPFAB_CALL slopfab_reused_models_clear(void);

SLOPFAB_C_API int SLOPFAB_CALL slopfab_generation_start(const slopfab_request* request,
                                                        slopfab_progress_fn callback,
                                                        void* userdata,
                                                        slopfab_generation** out_generation);

/* Asks the run to stop at its next checkpoint; returns without waiting. The
 * generation then finishes with SLOPFAB_ERR_CANCELLED. Cancellation is only as
 * fine-grained as the checkpoints: one issued during a multi-gigabyte
 * checkpoint read is not seen until that read completes. Null is a no-op. */
SLOPFAB_C_API void SLOPFAB_CALL slopfab_generation_cancel(slopfab_generation* generation);

/* SLOPFAB_ERR_NOT_READY while it runs, then SLOPFAB_OK or a failure code. Safe
 * to poll from any thread. */
SLOPFAB_C_API int SLOPFAB_CALL slopfab_generation_status(const slopfab_generation* generation);

/* Blocks until the run finishes or `timeout_ms` elapses, and returns the
 * status either way — so a timeout is reported as SLOPFAB_ERR_NOT_READY rather
 * than as a distinct code. Negative waits forever. */
SLOPFAB_C_API int SLOPFAB_CALL slopfab_generation_wait(slopfab_generation* generation,
                                                       int32_t timeout_ms);

/* Why this generation failed, or "" if it has not — including while it is
 * still running, which is a defined answer rather than an accident: the string
 * is not readable until the run has finished writing it. Owned by the
 * generation.
 *
 * This is where a run's message lives; `slopfab_last_error` cannot carry it,
 * because the run failed on a thread the caller never entered. */
SLOPFAB_C_API const char* SLOPFAB_CALL
slopfab_generation_error(const slopfab_generation* generation);

/* Fills `out_output` with pointers into the finished generation's buffers.
 * SLOPFAB_ERR_NOT_READY while it is still running, or the failure code if it
 * failed. The pointers are valid until `slopfab_generation_destroy` or
 * `slopfab_generation_release_samples`. Returns INVALID_REQUEST after release. */
SLOPFAB_C_API int SLOPFAB_CALL slopfab_generation_output(const slopfab_generation* generation,
                                                         slopfab_output* out_output);
/* Since 1.56. Write completed, unreleased audio to a PCM16 WAV file. */
SLOPFAB_C_API int SLOPFAB_CALL slopfab_generation_save_wav(
    const slopfab_generation* generation, const char* path);

/* One frame converted to tightly packed 8-bit RGBA, alpha 255 — the layout a
 * texture upload or a screenshot wants, and the one conversion common enough
 * to be worth doing here rather than in every binding. `dst` must hold at
 * least `width * height * 4` bytes; `dst_bytes` is checked. Values are clamped
 * to [0,255] and rounded. */
SLOPFAB_C_API int SLOPFAB_CALL slopfab_generation_frame_rgba8(const slopfab_generation* generation,
                                                              int32_t frame_index, uint8_t* dst,
                                                              size_t dst_bytes);

/* Since 1.25. Free decoded video/audio buffers after the caller has consumed
 * them, while retaining the handle, status and any retained latents for later
 * saving/continuation. Returns NOT_READY while running; otherwise idempotent.
 * Invalidates ALL previously borrowed sample pointers. Subsequent output and
 * frame_rgba8 calls on a successful generation return INVALID_REQUEST.
 * Serialize this call with sample readers, output/frame accessors and destroy.
 * Destroy the generation instead if no further access to its latents is needed. */
SLOPFAB_C_API int SLOPFAB_CALL slopfab_generation_release_samples(slopfab_generation* generation);

/* Cancels if still running, waits for the worker to drain, and frees
 * everything including the pixel buffers. Every pointer from
 * `slopfab_generation_output` dangles after this. Null is a no-op.
 *
 * It blocks: the worker is joined rather than detached, because a detached one
 * would outlive the buffers it is about to write and the caller has no way to
 * know when the last CUDA call has drained. A cancel can take as long as the
 * checkpoint read it lands in.
 *
 * Not a way to interrupt a `slopfab_generation_wait` from another thread: this
 * frees the handle those waiters are parked on. Cancel, let the waits return,
 * then destroy. */
SLOPFAB_C_API void SLOPFAB_CALL slopfab_generation_destroy(slopfab_generation* generation);

/* Since 1.58. H3 can deliver just the 32 kHz audio buffer. It still samples
 * both modalities, and reference encoding may still require a video VAE.
 * Restoration runs after audio decoding. A mix of zero disables it. */
SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_set_h3_audio_only(slopfab_request*, int32_t enabled);
SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_set_audio_restore(slopfab_request*, float mix);

/* Draft H3 sampling followed by latent upscaling and full-resolution sampling.
 * Zero step clears the draft, including draft LoRAs. Set both sizes to zero
 * for automatic sizing. Null/empty paths select the main transformer and
 * default latent upscaler. Configure the split before adding draft LoRAs.
 * A new split replaces the prior settings, including its adapter list. */
SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_set_split_steps(
    slopfab_request*, int32_t step, int32_t width, int32_t height,
    const char* transformer_path, const char* upscaler_path);
SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_add_split_lora(
    slopfab_request*, const char* path, float strength);
/* Load a UTF-8 lead sheet after setting ACE Music or YuE2 music settings.
 * Set an empty path to clear ABC. Inline ABC also works in music JSON. */
SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_set_music_abc_file(
    slopfab_request*, const char* path);

/* Synchronous processing progress. Return nonzero to continue, zero to cancel.
 * The stage string is borrowed for the callback. Fraction is in [0,1] or -1
 * for an indeterminate stage. All progress callbacks are optional. */
typedef int (SLOPFAB_CALL *slopfab_media_progress_fn)(const char* stage, double fraction, void* user);

typedef struct slopfab_imagesr_options {
  const char* model_path;
  const char* vae_path; /* null/empty selects the default FLUX.1 VAE */
  int32_t scale;        /* 1, 2 or 4 */
  int32_t creativity;   /* 0..8 */
  int32_t tile_size;    /* even latent side, 16..128 */
  int32_t streaming;    /* 0 auto, 1 force streaming */
  int32_t device;
} slopfab_imagesr_options;
SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_set_imagesr_options(
    slopfab_request*, const slopfab_imagesr_options*);
/* Planar float RGB [3,frames,height,width] in [0,1]. Counts are floats, not
 * bytes. Supply output space for input_count * scale * scale floats. */
SLOPFAB_C_API int SLOPFAB_CALL slopfab_imagesr_upscale(
    const slopfab_imagesr_options*, int32_t backend, const float* input, size_t input_count,
    int32_t frames, int32_t height, int32_t width, float* output, size_t output_count,
    slopfab_media_progress_fn progress, void* user);

/* Since 1.58. Standalone audio processing uses immutable, DLL-owned buffers.
 * Pass interleaved mono/stereo float PCM. The view is borrowed until destroy.
 * Release each returned audio handle with slopfab_audio_destroy and each
 * allocated string with slopfab_free_string. On failure outputs are null.
 * Model operations are synchronous and share generation's busy guard. */
typedef struct slopfab_audio slopfab_audio;
typedef struct slopfab_audio_view {
  const float* samples;
  size_t frames;
  int32_t channels;
  int32_t sample_rate;
} slopfab_audio_view;
#define SLOPFAB_WAV_PCM16 1
#define SLOPFAB_WAV_PCM24 2
#define SLOPFAB_WAV_FLOAT32 3
SLOPFAB_C_API int SLOPFAB_CALL slopfab_audio_from_pcm(
    const slopfab_audio_view*, slopfab_audio** out);
SLOPFAB_C_API int SLOPFAB_CALL slopfab_audio_read_wav(const char* path, slopfab_audio** out);
SLOPFAB_C_API int SLOPFAB_CALL slopfab_audio_get_view(
    const slopfab_audio*, slopfab_audio_view* out);
SLOPFAB_C_API int SLOPFAB_CALL slopfab_audio_write_wav(
    const slopfab_audio*, const char* path, int32_t format);
SLOPFAB_C_API void SLOPFAB_CALL slopfab_audio_destroy(slopfab_audio*);
SLOPFAB_C_API int SLOPFAB_CALL slopfab_audio_mastering_templates(char** out_json);
SLOPFAB_C_API int SLOPFAB_CALL slopfab_audio_analyze(const slopfab_audio*, char** out_json);
/* Settings are a mastering template JSON object. Use {"base":"none"} for
 * manual editing, or a built-in base plus any overrides. Null/empty selects
 * universal. Restoration mix is 0..1, and requires 32 kHz when nonzero.
 * Request PCM, the JSON report (including resolved settings), or both. */
SLOPFAB_C_API int SLOPFAB_CALL slopfab_audio_process(
    const slopfab_audio*, const char* settings_json, float restore_mix,
    slopfab_audio** out, char** out_report_json, slopfab_media_progress_fn progress, void* user);

/* Speech and music analysis backends: "auto", "cpu", "cuda", "vulkan".
 * Use null for automatic selection. SheetSage2 returns ABC text and optionally
 * a JSON report with tempo, note and bar counts. Null heads selects the
 * standard SheetSage2-Refined directory adjacent to the encoder. */
SLOPFAB_C_API int SLOPFAB_CALL slopfab_audio_abc(
    const slopfab_audio*, const char* model, const char* heads, const char* backend,
    char** out_abc, char** out_report_json, slopfab_media_progress_fn progress, void* user);
typedef struct slopfab_whisper_options {
  const char* model;
  const char* backend;
  const char* variant;
  const char* language;
  const char* prompt;
  int32_t word_timestamps;
  int32_t no_previous_text;
  int32_t beam_size; /* zero defaults to 1 */
} slopfab_whisper_options;
/* Format is json (default), txt, srt or vtt. */
SLOPFAB_C_API int SLOPFAB_CALL slopfab_audio_transcribe(
    const slopfab_audio*, const slopfab_whisper_options*, const char* format, char** out_text,
    slopfab_media_progress_fn progress, void* user);
/* Four independently owned stereo 44.1 kHz stems. Destroy each once.
 * Segment is in seconds (0.05..7.8), overlap in [0,0.9]. CLI defaults 7.8/0.25. */
typedef struct slopfab_stems {
  slopfab_audio* drums;
  slopfab_audio* bass;
  slopfab_audio* other;
  slopfab_audio* vocals;
  const char* backend; /* static string */
} slopfab_stems;
SLOPFAB_C_API int SLOPFAB_CALL slopfab_audio_separate(
    const slopfab_audio*, const char* model, const char* backend, double segment, double overlap,
    slopfab_stems* out, slopfab_media_progress_fn progress, void* user);

/* Drama 3. Initialize with slopfab_drama3_defaults, then set the three paths.
 * Backend is auto, cuda or vulkan. References and strings need only remain
 * valid until the call returns. Text supports speaker tags and dialogue. */
typedef struct slopfab_voice_reference {
  const slopfab_audio* audio;
  const char* transcript;
} slopfab_voice_reference;
typedef struct slopfab_drama3_options {
  const char* model;
  const char* codec;
  const char* tokenizer;
  const char* backend;
  uint64_t seed;
  int32_t max_frames;
  int32_t top_k;
  float temperature;
  float top_p;
  int32_t vram_mib; /* Vulkan, zero for automatic */
  const slopfab_voice_reference* references;
  size_t reference_count;
} slopfab_drama3_options;
SLOPFAB_C_API int SLOPFAB_CALL slopfab_drama3_defaults(slopfab_drama3_options*);
/* Return 44.1 kHz mono speech and an optional report. For a dry run pass
 * null for out_audio and provide out_report_json to inspect the prompt. */
SLOPFAB_C_API int SLOPFAB_CALL slopfab_drama3_synthesize(
    const slopfab_drama3_options*, const char* text, slopfab_audio** out_audio,
    char** out_report_json, slopfab_media_progress_fn progress, void* user);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* SLOPFAB_CAPI_H */
