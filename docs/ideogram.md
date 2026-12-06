# Ideogram 4.6 (experimental)

Native CUDA and portable Vulkan text-to-image generation, reference-image editing,
and masked compositing using the supplied Ideogram 4.6 checkpoint. No Python runtime
is needed for generation.

This is a compatibility implementation based on the
[Ideogram 4 source](https://github.com/ideogram-oss/ideogram4) and the local 4.6 README
and tensor shapes. The unreleased 4.6 pipeline has not been available for comparison.
The V4 Turbo logit-normal schedule, latent statistics and text formatting are inherited;
reference patch order, indicator embeddings and image position IDs are inferred.
These assumptions may affect image quality and editing fidelity. This does not claim
parity with the official `V4_6_TURBO_12` preset.

## Weights

```text
weights/transformer/ideogram_4.6_bf16.safetensors
weights/qwen3-vl-8b-instruct.safetensors
weights/vae/flux2-vae.safetensors
```

`--model ideogram4.6` discovers these files under configured `weight_paths` (for example,
`slopfab settings set weight_paths D:\Projects\slopfab\weights`). Explicit
`--transformer`, `--text-encoder` and `--vae` paths also work. Explicit transformer paths are detected
by tensor structure. The Comfy fused QKV layout and a single consolidated Diffusers
transformer file are supported; sharded transformer directories are not.

Qwen3-VL-8B-Instruct floating-point weights are required. The 32B MiniMax encoder
cannot substitute: its 5,120-wide states do not match the transformer's 13 × 4,096
input. The embedded Qwen tokenizer is used by default. Layers 0, 3, 6, 9, 12, 15, 18,
21, 24, 27, 30, 33 and 35 are captured after their blocks, interleaved by channel then
layer. Precomputed `prompt_embedding` tensors must be `[tokens,53248]` in that order.

The FLUX.2 VAE is used for both encoding and decoding. Its packed channels and batch
normalization statistics are converted to and from Ideogram's layout and statistics.

## CLI

```sh
slopfab image generate --model ideogram4.6 --prompt "A blue ceramic vase on a wooden table" --resolution 1024x1024 --seed 42 --out vase.png
slopfab image generate --model ideogram4.6 --prompt "Change the vase to red; keep the table and background unchanged" --reference-image vase.png --out edited.png
slopfab image generate --model ideogram4.6 --prompt "Put the object from image 1 in the scene from image 2" --reference-image object.png --reference-image scene.png --resolution 1024x1024 --out combined.png
```

Plain instructions and structured JSON captions are passed unchanged inside the
Qwen chat template. No magic-prompt service or LoRA is applied. The default is 12
Euler updates with one conditional prediction per step, guidance 1, and no negative
prompt. Explicit `--steps` is supported. Noise uses slopfab's seeded RNG and is not
bit-identical to PyTorch's generator.

Output dimensions are multiples of 16 with sides 256..8192, aspect ratio at most
6:1, and area at most 4096 × 4096. Without explicit dimensions, text-to-image defaults
to 1024 × 1024; editing uses the first reference's dimensions, internally padding to
the 16-pixel lattice and cropping the output. Reference images retain their own
aspect ratios and are resized to multiples of 32 with a total budget of 20,480
4×4 latent-patch tokens. The full source remains available as reference conditioning
when a final compositing mask is supplied.

For Vulkan add `--inference-backend vulkan --vulkan-arithmetic portable`. The
256-wide transformer attention heads use tiled attention rather than the H3 fused
128-wide kernel; large canvases can be slow. Weights stream by layer when needed.

## C API

Set family `ideogram4.6` (or leave it empty for checkpoint detection), the transformer,
text encoder and video VAE paths, and `flash2` attention mode. No audio VAE is required.
Both CUDA and Vulkan are available; Vulkan requires portable arithmetic.

Use the ordinary reference-image list for multiple references, or
`slopfab_request_set_image_edit_rgb24` / `slopfab_request_set_image_edit_path` for
a single edit source. Rectangle and byte-mask selections composite the result with
the source: coverage zero preserves pixels exactly, and intermediate values blend.
Edit strength below 1 mixes encoded source latents with noise and uses a suffix of
the schedule. References cannot be combined with the single-source mask API.

Outputs contain one RGB frame and no audio. Cancellation is checked between text
and transformer blocks and between pipeline stages. H3 adapters, caches, video
conditioning, outpaint, latent archives, upscaling and preview decoders are rejected.
`--dump-latents` writes `image_latents` in Ideogram's `[H/16,W/16,128]` layout.

## Validation tools

`tests/test_ideogram.cpp` covers the inherited schedule, latent conversion, reference
packing, position axes, dimensions, reference budgets and unsupported options.

```sh
python tools/ideogram_generation_smoke.py --library build/Release/slopfab.dll --text-only
python tools/ideogram_generation_smoke.py --library build/Release/slopfab.dll
python tools/ideogram_generation_smoke.py --library build/Release/slopfab.dll --backend vulkan
python tools/ideogram_reference.py --probe build/Release/slopfab_ideogramprobe.exe --model weights/transformer/ideogram_4.6_bf16.safetensors
```

The C API smoke checks real inference, finite pixels, exact preservation outside a
mask, output ownership and cancellation. The reference tool requires PyTorch,
safetensors and a local checkout of the upstream source; it compares native
transformer arithmetic against upstream V4 blocks. `--reference` exercises the
provisional reference extension, and `--probe slopfab_ideogramprobe_vulkan` selects
Vulkan. These comparisons cannot establish parity with unreleased 4.6 editing code.

Upstream latent statistics are Apache-2.0; the license is included in
`third_party/ideogram/LICENSE`. Model weights retain their separate licenses.

Validation on the supplied weights produced a blue vase and a red recolor that
visually retained the vase shape, table and background at 512x512 in 12 steps.
A two-reference run placed both colored vases side by side. Four-step masked-edit
smoke tests passed on CUDA and Vulkan, including exact preservation outside the
mask and cancellation.
The small full-transformer fixture measured 3.71% relative L2 on CUDA and 3.09%
on Vulkan against upstream PyTorch blocks (4% tolerance). This measures BF16
arithmetic agreement under the stated compatibility assumptions.

A subsequent 2048x2048 evaluation generated 20 standalone images, three
single-generation multi-reference compositions, and two independent 20-edit
chains. **Long-chain preservation failed with this experimental implementation.**
The sneaker chain developed recursive miniature copies from edit 6 and severe
texture corruption by edit 15. The interior chain accumulated corrupted textures
and lost objects; its final frame-change instruction framed the entire scene
instead of changing the existing wall artwork's frame. The multi-reference
portrait also added a duplicate face, while the poster and product compositions
were coherent. These are semantic failures despite finite pixels and passing
arithmetic checks. Those batches used unit-stride reference positions, before
the reference-grid correction below, so they do not establish limitations of
the model or of the corrected implementation.

Reference tokens cover 4x4 VAE pixels while output tokens cover 2x2. Their spatial
rotary coordinates now advance by two output-patch units per reference patch.
The previous unit stride compressed the reference's position range into the
upper-left quarter of the output. Same-prompt, same-seed comparisons removed an
inset portrait in the Einstein ice-cream edit and a duplicate airship/ground-station
copy in a two-reference composition. The grid-alignment regression test checks
matching physical positions and separate image-plane identities. The arithmetic
fixture also uses the corrected scale; it is still an inferred 4.6 extension of
the older upstream blocks. These two visual comparisons do not validate long
edit chains or prove full parity with the unreleased pipeline.

The corrected 151-token fixture measured 2.05% relative L2 on CUDA against the
PyTorch blocks, within the existing 4% tolerance. The 1,520 filtered Ideogram unit
checks passed, including physical reference/output-grid alignment.

## CUDA performance

Measured on the RTX 5090 with the same BF16 weights, prompt/seed, 2048x2048
output and four denoising steps per comparison (single runs, including cold
model loading). The edit used one 2048x2048 reference.

| Workload | Denoising before / after | End-to-end before / after | Peak device MiB before / after |
| --- | --- | --- | --- |
| Text to image | 37.86 / 28.26 s | 55.41 / 44.83 s | 22,406 / 21,969 |
| Reference edit | 110.29 / 47.42 s | 134.39 / 67.22 s | 22,635 / 22,510 |

VRAM is sampled using nvidia-smi and includes the desktop/driver, so small changes
are noisy. The dominant allocation remains the unchanged BF16 transformer.
The saved output comparisons measured mean absolute pixel differences of
0.25% (generation) and 0.16% (edit) on a normalized 0..1 scale. These short
benchmarks measure performance/regression behavior, not final 12-step quality.

Wide (256-channel) image attention batches heads into bounded query tiles instead
of submitting a separate QK/softmax/PV sequence for every head. Scores remain FP32
and probabilities remain BF16; this does not introduce sparse attention or change
the sampler. Scratch is capped at 384 MiB for supported Ideogram shapes, with
balanced head groups when a whole set of heads does not fit. Sequences shorter
than 128 queries retain the original arithmetic path.

The transformer reuses temporary buffers on its default CUDA stream. The FFN
runs in chunks of at most 4,096 rows and applies its activation in place. Dead
Q/K/V tensors are released before the FFN, and head normalization no longer
copies its input to reshape it. Image/reference indicator vectors broadcast on
the GPU, avoiding 576 MiB of expanded host indicator arrays for a 2048-square
output. Text/reference projections and position tables are prepared once per
generation. The residency estimate now accounts for the output and reference
token counts, rather than always reserving 6 GiB. Lower-memory residency choices
are estimates; the measured device was a 32 GiB RTX 5090.

The VAE still uses FP32 convolutions and the text encoder still streams its
weights. A fused 256-wide attention kernel and reducing repeated model uploads
between separate jobs remain opportunities. The present wide-attention path
still writes tiled scores/probabilities to device memory.

`tools/ideogram_benchmark.py` runs a saved batch job independently of the batch
queue and records stage timings plus sampled whole-device VRAM/utilization:

```sh
python tools/ideogram_benchmark.py --job path/to/image.job.json --tag candidate
python tools/ideogram_reference.py --probe build/Release/slopfab_ideogramprobe.exe --model weights/transformer/ideogram_4.6_bf16.safetensors --latent-side 12 --reference --work build/ideogram-reference-large
```

Use the same job with `--library` pointing at baseline and candidate DLLs, on an
otherwise idle GPU. Outputs live in `build/ideogram-perf` by default. PNGs can
differ slightly because batched/chunked GEMMs choose different accumulation
orders. The larger upstream fixture exercises the batched path and measured
2.47% relative L2 with reference conditioning, within the existing 4% tolerance.
