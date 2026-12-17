# H3 latent upscaling

The [Minimax H3 3D conv v1 upscaler](https://huggingface.co/LBH-123-AI/Minimax_h3_latent_Upscaler)
runs natively on CUDA and Vulkan. It enlarges normalized 24-channel video latents
after denoising and before loading the video VAE. Frame count and audio are preserved.
Python is not needed at runtime.

[Sol-H3-VAE](sol_h3_vae.md) can decode the enlarged latents on CUDA or Vulkan. Select it
with `--video-decoder` on generation requests, or pass its checkpoint as the
video VAE to `slopfab_latent_upscale_decode_file_start` when decoding an archive.

Place `minimax_h3_latent_upscaler_3d_conv_v1_fp16.safetensors` in `weights/`, then run:

```sh
slopfab video generate --prompt "A cat in warm lamplight" --resolution 512x512 --frames 22 --latent-upscale --out video.mp4
```

This denoises at 512×512 and decodes at 1024×1024. The default scale is 2;
`--latent-upscale-scale 1.5` enables the stage with another scale in [1,4].
Output dimensions round to the nearest multiple of 32 pixels, with ties to even,
matching the reference node's default alignment. An unchanged size is a no-op.

Use `--latent-upscale-model FILE` to enable the stage with another local checkpoint
path. F16, BF16 and F32 safetensors of the exact 3D conv v1 architecture are accepted.
Weights are validated before generation; they are never downloaded automatically.
Inference uses FP32 weights, activations and accumulation, including when loading
the FP16 checkpoint. This costs more memory than the reference node's FP16 mode.

The default follows the [reference implementation](https://github.com/LBH-123-AI/Comfyui_Minimax_h3_latent_Upscaler/blob/main/nodes/minimax_h3_latent_upscaler_3d.py):
clips longer than 32 latent frames use temporal segments with replicated context
and overlap blending. Group normalization depends on each segment, so this is an
approximation to processing the complete clip. `--latent-upscale-no-chunking`
processes the full clip with greater memory use. Spatial tiling is not applied.
Allocation and device-limit failures are reported; no backend fallback occurs.

When enabled on a generation request, saved latents (`--save-latents`,
`--dump-latents` and the C++ `on_latents` hook)
retain the original diffusion resolution. Continuation joins the original latents
before upscaling the cumulative clip for decoding. This stage performs learned
upscaling only; it does not add a second diffusion/refinement pass. The model author
recommends refinement when additional high-resolution detail is needed.

Pixel upscalers remain available independently: `--upscale-method realesrgan`
or `seedvr2` processes the decoded, already enlarged frames. Image editing rejects
latent upscaling because it cannot preserve original pixels outside the edit box.
The standalone `upscale` command accepts decoded media, not H3 latents.

## Split steps (experimental)

Use `--split-step N` to run the first N video updates at a smaller resolution.
The remaining updates run at the final `--resolution`. This example runs 16
updates at 864x480 with Singularity and four at 2560x1440 with base Ref2VA.
Replace the draft checkpoint path with your local file.

```sh
slopfab video generate --model h3 \
  --prompt "A red vintage sports car speeds along a coastal road. The camera tracks alongside it." \
  --transformer weights/transformer/minimax_h3_ref2va_pruned_int8_convrot.safetensors \
  --split-transformer weights/transformer/Minimax-h3_Singularity_ref2va_Pruned_v1.3_int8.safetensors \
  --text-encoder weights/text_encoder/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors \
  --vae weights/vae/minimax_h3_video_vae_fp16.safetensors \
  --audio-vae weights/vae/minimax_h3_audio_vae_fp32.safetensors \
  --frames 22 --steps 20 --schedule beta --split-step 16 \
  --resolution 2560x1440 --seed 424242 --out output/split.y4m
```

Add `--dry-run` to inspect the two canvases, update counts and switch sigma.
The final model, its adapters and the usual sampling overrides determine one
schedule. Choose N between 1 and the realized video update count minus one.
Fixed grids and beta deduplication can change that count. An earlier switch
leaves more high-resolution updates and usually adds more noise.

* The draft defaults to a 480-pixel short edge at the target aspect ratio,
  rounded to multiples of 32. Override it with `--split-resolution WxH`.
  Each axis can grow by 1–4x and at least one must grow. Keep the two aspect
  ratios close to avoid stretching.
* Omit `--split-transformer` to use the main H3 transformer twice. By default
  both passes also use the main LoRAs. Specifying a draft transformer or any
  `--split-lora FILE` gives the draft its own adapter list. For example,
  `--split-lora weights/loras/minimax_h3_turbo_v4_step600_ema.safetensors`
  applies Turbo only during the draft. Repeat for more adapters and set each
  weight with `--split-lora-strength N`. Both models share prompt conditioning
  and must support any supplied references.
* The switch uses the 3D conv v1 checkpoint above. Use `--split-upscaler FILE`
  for another path. CUDA keeps the H3 transformer across the switch when
  both stages use the same checkpoint and ordered LoRA list with matching
  strengths. It frees the draft sequence and checks VRAM for the larger canvas.
  Different weights and Vulkan runs load the final transformer after upscaling.
  Saved latents contain the final high-resolution video and completed audio.

At the last draft evaluation, the sampler recovers the clean video estimate
`x0 = x + sigma_current * velocity`. It enlarges that estimate in normalized
latent space and starts the next evaluation from
`(1 - sigma_next) * upscale(x0) + sigma_next * fresh_noise`. The draw is
seeded and independent of the initial noise. Audio advances normally on its
own grid. Its packed rows pass through the switch unchanged, including with
`--audio-steps`. Later joint predictions can still change the finished audio.

This prototype supports Euler and re-noising on CUDA and Vulkan through the
CLI and C++ `GenerateRequest::split`. Use fresh H3 video generation without
timeline anchors, continuation, approximate caches, LCS, specialized model
recipes or post-denoise latent upscaling. The 2K canvas exceeds H3's trained
area. A 22-frame CUDA run completed at 2560x1440 on an RTX 5090. Longer clips
can require substantially more memory, and quality at this size is experimental.

## Upscaling existing archives and retained latents (C API 1.42)

Use `upscale-latents` to create an enlarged **latent archive**, without generating
another clip or decoding pixels:

```sh
slopfab video upscale-latents --input joined.safetensors --out joined-2x.safetensors --scale 2
slopfab video upscale-latents --input joined.safetensors --out joined-1.5x.safetensors --scale 1.5 --inference-backend vulkan
```

Inputs must be completed `h3-av-v1` archives written by `--save-latents` or the
DLL's `slopfab_generation_save_latents`, not diagnostic dumps. `--model FILE`
selects another local 3D conv v1 checkpoint; the default path is the one above.
`--no-chunking` disables temporal chunking. Scale remains in [1,4], and dimensions
round to multiples of 32. A rounded identity size leaves video unchanged and does
not load the checkpoint. Output is saved atomically; its parent directory must exist.

The output contains enlarged packed video latents and updated width/height.
Audio is copied byte-for-byte, and frame count, FPS, H3 normalization and model
provenance are preserved. It can be loaded as a continuation, ending anchor or
bridge source at the new resolution. Both sources of a bridge must have matching
canvases. Subsequent diffusion at that higher resolution requires more GPU memory.
This operation performs no diffusion refinement and does not guarantee new detail.

The DLL accepts either an archive or a retained generation and returns a new,
automatically retained, latent-only generation handle:

```c
slopfab_generation* enlarged = NULL;
int status = slopfab_latent_upscale_generation_start(
    source_generation, "weights/minimax_h3_latent_upscaler_3d_conv_v1_fp16.safetensors",
    2.0f, 1, SLOPFAB_INFERENCE_CUDA, progress_callback, userdata, &enlarged);
/* On successful start, use generation_wait/status/error/cancel as usual. */
/* After wait returns SLOPFAB_OK: */
slopfab_generation_save_latents(enlarged, "joined-2x.safetensors");
slopfab_request_set_continuation_generation(next_request, enlarged, 22);
slopfab_generation_destroy(enlarged);
```

Check every return status. The file equivalent is
`slopfab_latent_upscale_file_start(source_path, checkpoint, scale, chunking,
backend, callback, userdata, &enlarged)`. Archive inputs are loaded before start
returns; source handles/files can then be destroyed/deleted. The checkpoint must
remain available until the worker loads it. The original source snapshot is not
modified. Progress uses `STARTING`, `UPSCALING`, and `FINISHED`. Upscaling shares
the generation API's single-operation busy guard. `generation_output` rejects
these handles because no video pixels or audio samples were decoded.

C++ callers can use `upscale_latent_clip` for the same owning archive transformation.
Since C API 1.43, `slopfab_latent_upscale_decode_file_start` also accepts video and
optional audio VAE paths. It upscales and decodes in one asynchronous operation,
without diffusion or muxing. Read the samples with `generation_output` and save
the retained enlarged archive with `generation_save_latents`. The source stays
unchanged; an enlarged archive can be upscaled again. Cancellation covers both
upscaling and decoding.

The existing `upscale_latents` buffer API remains available. To decode the enlarged
video archive separately into a video-only Y4M file:

```sh
slopfab video decode --latent joined-2x.safetensors --vae weights/vae/minimax_h3_video_vae_fp16.safetensors --out joined-2x.y4m
```

The `decode` command reads video archive geometry automatically and does not
decode its audio. Its archive input requires video; one-frame still archives can
be upscaled and saved but are not accepted by this decoder command.

Real-checkpoint coverage for both APIs, audio preservation, continuation planning,
progress, cancellation/recovery, CLI agreement and decoding:

```sh
python tools/latent_archive_upscale_smoke.py build/Release/slopfab.dll . cuda
python tools/latent_archive_upscale_smoke.py build/Release/slopfab.dll . vulkan --frames 124
```

## Buffer API and reference validation

C++ callers use `RunOptions::latent_upscale_model_path` and `latent_upscale`, or
`upscale_latents` from `slopfab/latent_upscale.h` for normalized `[24,T,H,W]` buffers.
The function applies and reverses the companion node's additional channel
normalization internally. The checkpoint expects this even though H3 sampler
latents are already normalized; omitting it produces colored tile artifacts.
Pass sampler latents, not raw VAE latents. The initial implementation omitted
this transform; this has been corrected.
The C API (1.24) exposes:

```c
slopfab_request_set_latent_upscaler(request,
    "weights/minimax_h3_latent_upscaler_3d_conv_v1_fp16.safetensors", 2.0f, 1);
```

An empty path disables the stage. Progress/cancellation uses
`SLOPFAB_STAGE_UPSCALING` before `SLOPFAB_STAGE_VIDEO_DECODE`.

For numerical regression tests, generate golden data with PyTorch and safetensors:

```sh
python tools/latent_upscale_reference.py /path/to/minimax_h3_latent_upscaler_3d.py weights/minimax_h3_latent_upscaler_3d_conv_v1_fp16.safetensors build/latent-upscale-golden.safetensors --chunked
```

Set `SLOPFAB_LATENT_UPSCALE_MODEL` and `SLOPFAB_LATENT_UPSCALE_GOLDEN` to absolute
paths, then run `ctest --test-dir build -C Release -R latent_upscale --output-on-failure`.
The real-checkpoint tests compare identity, still, fractional-scale video, chunked
and whole-clip video against the upstream FP32 node's `execute` method, including
its normalization, on each compiled backend. Regenerate older fixtures: bare-network
fixtures are rejected. To also test saved generation latents at production sizes,
append `--packed-latents FILE --latent-resolution 32x32` (for a 512x512 generation)
to the fixture command. This checks layout and CUDA convolution chunk boundaries.
Model weights are
licensed separately (Apache-2.0) and are not distributed with slopfab.
