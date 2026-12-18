# Ideogram 4.6 (experimental)

Native CUDA and portable Vulkan text-to-image generation, reference-image editing,
and masked compositing using the supplied Ideogram 4.6 checkpoint. No Python runtime
is needed for generation.

Offline prompting guides are embedded in the CLI: run
`slopfab prompts get ideogram4.6 image` or replace `image` with `layout`, `edit`,
or `multi-reference`. `slopfab prompts select --model ideogram4.6` chooses a guide
from the supplied reference/edit/layout selectors. See [prompting](prompting.md#ideogram-46-captions)
for caption schemas and ordered reference bindings.

The schedule, reference positions and edit chat formatting now follow the official
Ideogram 4.6 dev source (`Ideogram-4.6-dev-code`, revision `fc2bfce`). The
`V4_6_TURBO_12` preset uses mu 1.25, std 2.25 and resolution alpha 0.25.
Reference positions continue after text, with unit spatial stride and a gap
between images; only output image positions start at 65536. The transformer
equations, latent statistics and reference patch layout match the official code.
This is not bit-identical inference: RNG, VAE precision, image sizing/resampling,
text limits and weight-loading support still differ from the Python pipeline.

## Repeated-edit comparison (2026-12-07)

Audited against official source `fc2bfce479b662ba3e314f35d54929fec4289ce1`.
The refreshed sneaker sequence already uses the corrected schedule, edit chat
template, reference coordinates and default snapback. Its most recent rerun uses
`D:/Projects/ideogram_4.6/ideogram-4.6_vae.safetensors`. The 2048-square PNG outputs
are fed into the next edit; preview JPEGs are not used as references.
All 461 native transformer tensors are byte-identical to the corresponding
local consolidated Diffusers checkpoint tensors after concatenating Q/K/V and
renaming the attention output projection.

The initial component probes, before the CUDA precision change described below,
measured these differences. They do not establish which differences explain the
visible 20-edit degradation:

| Component | Measured comparison | Interpretation |
| --- | --- | --- |
| VAE encoding | Native vs official FP32: 0.000243% relative L2; vs official BF16: 1.6892% | Native implements the FP32 math closely, but differs from the default reference precision. |
| VAE decoding, identical latent | Native vs official FP32: 0.0000254 RGB8 levels mean absolute error; vs BF16: 0.1287 levels, maximum 2 | This test does not show a large decoding error. |
| Five encode/decode cycles | Error against starting image: native 2.2263, official FP32 2.2273, official BF16 2.5372 RGB8 levels | Switching to BF16 is not demonstrated to reduce reconstruction drift. |
| Qwen edit features | 6.0447% relative L2 overall; 10.7915% at the last captured layer; all 56 token IDs match | Text arithmetic is a measurable parity gap, despite matching formatting, taps and tokenizer output. |
| Image transformer, identical conditioning | 0.8322% relative L2 at model time 0.375; 3.2783% at 0.98 | Late denoising differs more in this fixture. |
| Native Qwen plus native transformer | 0.8391% relative L2 at time 0.375 vs reference Qwen plus reference transformer | The larger text-feature error does not translate directly into equally large velocity error. |

These are CUDA component tests on the first sneaker recoloring prompt and a
256-square bicubic reduction of its source image. Transformer inputs interpolate
that image's latent with fixed noise; they are not saved states from a full
sampling trajectory. They do **not** establish end-to-end equivalence or quantify
quality loss in the full 2048-square chain. Transformers SDPA vs eager also
differs (0.4108% across captured features and 2.0307% at the last tap), but less
than the native-vs-SDPA text comparison in this case.

Other behavior differences remain:

- Native implicit reference sizing rounds the output canvas up to 16 and crops;
  official sizing snaps down to 32 and bicubic-resizes the result back. Native
  reference resizing uses Lanczos, whereas official encoding uses bicubic.
  This can misalign repeated edits of arbitrary-sized images, but does not
  explain the tested 2048-square chain, where no resize occurs.
- The official CLI enables image-aware magic-prompt expansion by default.
  Slopfab sends the supplied edit instruction directly. Compare with the official
  CLI's `--no-magic-prompt`, or supply the same expanded instruction to both.
  Direct calls to the official Python pipeline do not automatically expand it.
- Native RNG differs from PyTorch: matching integer seeds does not match initial
  noise. A paired numerical comparison needs shared noise tensors.
- Native CUDA image attention now uses a fused 256-wide kernel with BF16 P/V;
  reference SDPA has different intermediate arithmetic. Text attention uses
  native tiled online softmax. Neither component is numerically identical to
  the reference.

Snapback uses the immediately preceding reference, just as upstream does. It
restores low-change regions; it does not identify whether a large change is an
intended edit or an artifact. Existing artifacts are therefore carried forward,
and changes inside the detected edit region are retained. The earlier independent
snapback oracle comparison had at most one RGB8 level of difference in its
nontrivial fixtures. There is no evidence here of a missing snapback call.

The shared FLUX.2 VAE and the downloaded Ideogram VAE have the same 249 learned
tensors after converting the former to the latter's dtype. Their two batch-norm
statistics tensors differ, but Ideogram's conversion reverses that normalization
before applying its own statistics. The official encoder/decoder do not use
those batch-norm statistics. A different VAE filename alone is not evidence of
different learned VAE weights.

Reproduce the component checks with CUDA PyTorch, safetensors, Pillow, numpy,
einops and (for text) Transformers with Qwen3-VL support:

```powershell
python tools/ideogram_vae_reference.py --probe build/Release/slopfab_ideogramprobe.exe --model path/to/ideogram-4.6_vae.safetensors --image path/to/source.png
python tools/ideogram_text_reference.py --probe build/Release/slopfab_ideogramprobe.exe --model weights/qwen3-vl-8b-instruct.safetensors --prompt path/to/edit-prompt.txt
python tools/ideogram_reference.py --probe build/Release/slopfab_ideogramprobe.exe --model weights/transformer/ideogram_4.6_bf16.safetensors --fixture path/to/real-input.safetensors --device cuda
```

The fixture accepts square `latent[H,W,128]`, `prompt_embedding[T,53248]`,
`time[1]` and optional `reference[h,w,512]` / `reference_2[h,w,512]` tensors.
Local results are in `build/ideogram-vae-reference/report.json`,
`build/ideogram-text-reference/report.json`, `build/ideogram-real-mid/` and
`build/ideogram-real-late/`.

### Operation trace and CUDA reduction precision

The follow-up compared each operation at Qwen layers 0, 3, 4, 5, 6 and 35 with
identical inputs. The trace calls the production text block; enabling captures
was verified to leave the original prompt embeddings bit-identical.

The largest isolated differences were linear projections (roughly 0.2--0.3%),
not attention softmax (roughly 0.004--0.008%). cuBLAS's default math mode allows
partial reductions to be rounded to BF16. PyTorch also enables BF16 reduced
precision reductions by default, but its kernel choices differ. Comparing the
same BF16 inputs and weights with FP32 products isolated this effect. For
example, layer 5's native Q projection differed from FP32 by 0.2138%; disabling
reduced precision reductions lowered that to 0.0076%.

The apparent layer-6 jump is concentrated in the first chat token. Smaller
upstream changes are amplified by the gated MLP. In channel 5723, the default
reference computes a rounded product of `75.5 * 82 = 6176`, whereas the native
precision-hardened run computes `78 * 84 = 6560`. The complete gated activation
differs by 6.15% and carries through the down projection. With identical gate
and up-projection inputs, the activation implementations match exactly. In the
original comparison, the first token accounts for 99.999% of the squared
feature error at layer 6. This is a large outlier activation, not evidence that
all text tokens or image pixels have 6% error.

Ideogram's CUDA text encoder and image transformer now set
`CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION`. Parameters and activations
remain BF16; partial GEMM reductions stay FP32. This setting is scoped to
Ideogram runtime instances. Other model families and VAE computation retain
their existing behavior. Vulkan has no cuBLAS setting and retains its existing
arithmetic.

The comparison must account for the reference's precision setting:

| Text-feature comparison | Relative L2 |
| --- | --- |
| Original native vs default PyTorch | 6.0447% |
| Updated native vs default PyTorch | 6.0468% |
| Default PyTorch vs PyTorch with FP32 partial reductions | 5.7186% |
| Original native vs PyTorch with FP32 partial reductions | 0.4122% |
| Updated native vs PyTorch with FP32 partial reductions | 0.3188% |

Thus most of the initial 6% discrepancy comes from reference backend precision,
not from a large native text-encoding error. The native change improves measured
accumulation accuracy; it does not make outputs bit-identical to default
PyTorch, and it has not been shown to fix cumulative image corruption. The
updated late-time image-transformer fixture differs from default PyTorch by
3.1058% and from the reference with FP32 partial reductions by 2.9260%.
On a second edit prompt (silver eyelets), native text-feature error against the
reference with FP32 partial reductions improves from 0.3266% to 0.2685%.

For reproducible diagnosis, use:

```powershell
python tools/ideogram_text_reference.py --probe build/Release/slopfab_ideogramprobe.exe --model weights/qwen3-vl-8b-instruct.safetensors --prompt path/to/edit-prompt.txt --trace --precise-gemm --fp32-projections
```

`--trace` saves native and reference stages and reports both propagated and
identical-input errors. `--precise-gemm` disables reduced BF16 reductions in
PyTorch; omit it to compare with upstream defaults. `--fp32-projections` checks
linear operations against FP32 products of the same BF16 inputs and weights,
with TF32 disabled for those products. The image-transformer reference tool
also accepts `--precise-gemm`. `ideogramprobe text-block` accepts a saved
`hidden[tokens,4096]` tensor and `layer[1]` index to replay an individual block.

Local trace reports are in `build/ideogram-text-trace/` (original native),
`build/ideogram-text-default-trace/` (updated native vs default reference),
`build/ideogram-text-precision-final/` (updated native vs reference with FP32
partial reductions), and `build/ideogram-real-late-precise/`.

Validation after the change: 3,639 Ideogram checks and 9,425 snapback checks pass.
Real C API masked-edit generation, exact mask preservation, output validation
and cancellation pass on both CUDA and Vulkan. The CUDA late-time transformer
comparison passes the existing 4% threshold. Release CLI, DLL and both component
probes were rebuilt. These checks do not replace a full cumulative-image quality
comparison.

### Full edit trajectories with shared noise (2026-12-08)

`tools/ideogram_edit_parity.py` compares complete CUDA edit chains against the
supplied official Python pipeline. Both runners start from the same saved image,
receive identical Gaussian noise tensors and raw instructions, and then feed
their own PNG output into their next edit. The interior test uses 12 steps,
snapback enabled, no magic-prompt expansion, and the same three instructions:
olive sofa, round walnut table, rust cushions. Native inference uses the precision
change above; official inference retains its default BF16 reduction setting and
BF16 VAE. Native VAE remains FP32.

| Size | Edit | Final RGB8 MAE | Before snapback RGB8 MAE | Changed-region RGB8 MAE |
| --- | --- | --- | --- | --- |
| 1024 | 1 | 0.1090 | 0.2122 | 0.3748 |
| 1024 | 2 | 0.4828 | 0.6722 | 5.5220 |
| 1024 | 3 | 0.5206 | 0.7283 | 1.4624 |
| 2048 | 1 | 0.0712 | 0.1911 | 0.3176 |
| 2048 | 2 | 0.1118 | 0.2730 | 0.7023 |
| 2048 | 3 | 0.1414 | 0.3210 | 2.7719 |

RGB8 errors use the 0--255 scale. The changed region is the union of pixels
where either runner changes any channel by at least 8 levels relative to its
own preceding image. Whole-image averages alone can conceal local differences:
the third 2048 edit changes 1.13% of pixels under this definition, and its maximum
inter-run channel difference is 129. The final latent relative L2 differences
at 2048 are 1.5805%, 4.2768%, and 4.7770%. These do not imply the same percentage
error in the decoded image.

The saved gallery's failed table edit was also replayed directly in official
Python with the exact preceding gallery PNG and Slopfab noise. Official Python
reproduces the same partial change: a rounded tabletop retaining the original
slab legs. Its final image differs from the saved production output by only
0.02163 RGB8 levels on average (maximum 15). The gallery DLL and current native
DLL have identical SHA-256 hashes. This replay checks the actual production
output as well as the separate sampling probe.

A late-chain replay starts from the saved thirteenth gallery image and runs
instructions 14--16 in official Python, each time using its own previous output
and the original Slopfab noise. Against the saved production images, RGB8 MAE is
0.06175, 0.09447, and 0.10735. Both implementations largely fail to change the room
to evening lighting. Changed-region MAE is 3.7189, 11.3852, and 1.8134; the tiny
candle region has larger local differences (maximum channel error 247), despite
the small whole-image average. This tests accumulation over three late edits;
it does not test how Python would have reached edit 13 from the initial image.

Changing only the first official 2048 edit's noise from Torch's sample to
Slopfab's sample changes the result by 7.2213 RGB8 levels on average, despite
using the same integer seed. Thus the seed mapping is consequential for this
specific sequence. It is not evidence that Slopfab's RNG has worse statistical
quality or that all reported degradation is caused by RNG. The paired tests
do not establish equivalence over the full 20-edit chain, Vulkan, different
image sizes, or a reference runner with magic-prompt expansion enabled.

The harness uses the official transformer, VAE, sampling loop, input preparation
and snapback. Qwen features are cached from the actual reference text encoder
on the causal text prefix, rather than rerunning the entire padded sequence;
this preserves causal semantics but can change floating-point kernel rounding.
Only the initial random draw is replaced to supply shared noise. No model
weights or inference equations are changed. This is a controlled comparison
of the supplied Python implementation, not a comparison with the hosted service.

In particular, this does not exercise the default CLI's image-aware Qwen LoRA
magic-prompt expansion. Upstream `run_inference.py` passes the expanded structured
instruction caption to the pipeline, not the original instruction. Its console
prints `Expanded caption:`; that exact text, or `--no-magic-prompt`, is needed to
compare prompt behavior with Slopfab. Expansion is a confirmed behavior difference,
but its contribution to the user's better reference result has not been measured.

Run the phases as separate processes to release GPU memory between runners:

```powershell
python tools/ideogram_edit_parity.py prepare --plan path/to/plan.json --work build/edit-parity --side 2048 --edits 3
python tools/ideogram_edit_parity.py native --plan path/to/plan.json --work build/edit-parity --side 2048 --edits 3
python tools/ideogram_edit_parity.py official --plan path/to/plan.json --work build/edit-parity --side 2048 --edits 3
python tools/ideogram_edit_parity.py compare --plan path/to/plan.json --work build/edit-parity --side 2048 --edits 3
```

To extend a completed three-edit run to ten edits, repeat `prepare`, `native`
and `official` with `--edits 10 --start-edit 4`, then run `compare --edits 10`.
Continuation validates the existing settings, starting image, previous prompts
and schedule, preserves the original noise tensor, and starts each runner from
its own saved third image. The settings file retains the preceding run's metadata.

The plan's first job supplies the existing starting PNG and model paths; the
following jobs supply edit instructions. Dependencies include CUDA PyTorch,
Transformers with Qwen3-VL support, safetensors, einops, Pillow, numpy, and OpenCV
for official snapback. To replay Slopfab noise, use
`slopfab_ideogramprobe noise SEED INPUT_SHAPE OUTPUT` with a safetensors input
containing a correctly shaped `latent`, then pass `--noise-file OUTPUT` to
`prepare`. The `sample` probe accepts `latent`, `prompt_embedding`, optional
references, and `times[steps+1]`, and saves every Euler update.

Local images, contact sheets, per-step metrics, settings and logs are under
`build/ideogram-chain-parity/1024/`, `build/ideogram-chain-parity/2048/`, and
`build/ideogram-chain-parity/problem-table/`; the late replay is under
`build/ideogram-chain-parity/late-chain/`. These checks have not identified
an additional production inference fix; the changes add reproducible diagnostics.

### Ten-edit continuation and generation times

The 2048-square paired run was extended through edit 10, resuming each runner
from its own third image. The original 35 artifacts, including earlier images,
trajectories and shared noise, remain byte-identical. All 20 final PNGs validate
at 2048 x 2048. The extension adds artwork, brass lamp, striped rug, plant, books,
vase and flowers, with unchanged settings and no magic-prompt expansion.

| Edit | Final RGB8 MAE | Before snapback RGB8 MAE | Changed-region RGB8 MAE |
| --- | --- | --- | --- |
| 4 | 0.1761 | 0.3593 | 0.7176 |
| 5 | 0.1938 | 0.3872 | 1.4332 |
| 6 | 0.3949 | 0.5439 | 2.5597 |
| 7 | 0.5289 | 0.7478 | 5.5108 |
| 8 | 0.5522 | 0.7889 | 4.6559 |
| 9 | 0.5708 | 0.8118 | 4.8520 |
| 10 | 0.5842 | 0.8389 | 3.5612 |

Final latent relative L2 reaches 7.514%, while the decoded results remain
visually similar. The complete comparison and metrics are in
`build/ideogram-chain-parity/2048/comparison.jpg` and `report.json`; smaller sheets
are `comparison-0-5.jpg`, `comparison-6-10.jpg`, and `comparison-final.jpg`.

Timings below cover the same edits 5--10, excluding first-edit startup effects,
on an RTX 5090 with a 450 W power limit and driver 621.01. Both runners use 12
steps, snapback, and cached text features. Prompt encoding is excluded.

| Runner | Mean total per edit | Observed range | Mean sampling stage |
| --- | --- | --- | --- |
| Slopfab C++ | 134.9 s | 106.9--150.9 s | 123.1 s |
| Official Python | 95.3 s | 94.7--96.0 s | 79.7 s |

Slopfab takes 1.415 times as long in this diagnostic harness. These are not
optimized production benchmarks: Slopfab launches component subprocesses and
reloads their models, while Python retains its image transformer and VAE. Both
totals include encoding, decoding, snapback and diagnostic artifact IO. Native
sampling-stage time includes transformer loading and output serialization;
Python sampling time includes trajectory capture with resident weights. Python
also has a one-time initialization cost of 14.7 seconds, reported separately.

Timing was requested while native generation was already running, so its values
are reconstructed from consecutive artifact write times. Official timing uses
`perf_counter` and CUDA synchronization. The updated harness records timers for
both runners on future runs in `RUNNER/timings-START-END.json`.
Per-edit measurements for edits 4--10 and their scope are saved in
`build/ideogram-chain-parity/2048/timing-comparison.csv` and `timing-report.json`.

### Sampling bottleneck (2026-12-09)

Profiling the saved 2048 edit-10 input separates startup from recurring work.
Setup takes 0.580 seconds, the first prediction takes 18.287 seconds, and
predictions 2--12 average 9.729 seconds. Weights load lazily during the first
prediction, so its roughly 8.6-second excess includes weight loading and warmup;
it is not a direct measurement of loading alone.

| Slopfab phase | Seconds per warmed prediction | Share |
| --- | --- | --- |
| Attention core | 7.474 | 76.8% |
| Feed-forward layers | 1.399 | 14.4% |
| Attention input projections, normalization and rotary | 0.633 | 6.5% |
| Attention output projection, normalization and residual | 0.203 | 2.1% |
| Embedding and final projection | 0.015 | 0.2% |

The main bottleneck is the CUDA attention implementation. Ideogram's 256-wide
heads bypass Slopfab's fused kernel, which supports only widths 64 and 128.
`moss::Runtime::attend` instead processes 128 query rows at a time, issuing
separate QK GEMMs, softmax kernels and PV GEMMs. For this fixture's 20,527 tokens
and 18 heads, that is 161 query tiles and 483 QK/softmax/PV submissions per layer,
repeated across 34 layers and 12 predictions. FP32 scores and BF16 probabilities
are materialized in GPU memory between these operations.

The official PyTorch operator trace identifies
`aten::_scaled_dot_product_efficient_attention` and its fused CUTLASS kernel.
An isolated official block with the same sequence length and real checkpoint
weights takes 114.5 ms in attention, versus 219.8 ms per layer averaged over the
native full-model run. The isolated benchmark uses synthetic BF16 hidden states;
it establishes operator costs rather than image parity or an exact full-run
speedup. Native attention alone consumes about 89.7 seconds over 12 warmed
predictions, already exceeding the earlier complete Python sampling measurement.

Full-pipeline Python event profiling produced variable sampling totals of 94.7
and 110.4 seconds, versus 79.7 seconds in the earlier unprofiled measurements.
Those instrumented totals are not used to estimate a precise speedup. Both runs
preserve the original raw/final image bytes. The isolated block benchmark and
native warmed-step profile identify the expensive attention path; the eventual
production improvement must be measured after replacing it.

The stricter accumulation setting is not the primary cause. Allowing BF16 partial
reductions in the native diagnostic probe gives 9.802 seconds per warmed
prediction and 7.526 seconds in attention: no speed improvement in this run.
In the isolated official block, disabling reduced-precision reductions changes
172.1 ms to 173.9 ms, about 1%. Its FFN takes 32.6 ms for the full sequence and
35.2 ms with native-sized 4096-row chunks, a much smaller cost than attention.

This profiling identified fused, memory-efficient attention supporting
256-wide heads as the optimization target, implemented below. The profiling
instrumentation itself does not alter inference math. The profiled native run's
13 trajectory tensors are bit-identical to
the saved run, and the profiled official raw/final PNGs also match. CUDA and
Vulkan probe builds pass; stage instrumentation is inactive by default.

Reproduce the native profile with `SLOPFAB_PROFILE=1` and the existing `sample`
probe. It reports stages for predictions after the first. The additional
`SLOPFAB_PROFILE_BF16_REDUCTIONS=1` override is diagnostic-only, requires profiling,
and applies only inside the probe. For official full-pipeline stage times, add
`--profile-stages` to the parity harness's `official` phase. An isolated official
block benchmark is available as `tools/ideogram_block_profile.py --model MODEL
--fixture INPUT --work OUTPUT`. Local logs, operator traces and reports are under
`build/ideogram-sampling-profile/`.

### Fused 256-wide CUDA attention

Ideogram's non-causal self-attention now uses the fused kernel, including short
sequences. Cross-attention and explicitly requested FP32 probabilities retain
their existing paths. The public fused attention plan also supports 256-wide
grouped-query, banded, and compact-query execution.

The wide variant uses 128 query rows and 32 key rows per tile. Half of each
query is cached in registers; the other half uses XOR-swizzled shared memory
to avoid spilling the larger output accumulator. Scores, online softmax state
and output accumulation stay FP32. P/V stay BF16, preserving BF16's value range.
The existing 64/128-wide FP16 P/V contract is unchanged. No external attention
scratch buffer is needed.

CUDA 12.8 compiler checks report zero spills for all variants. On SM120a, the
wide kernel uses 230 registers unbanded and 224 banded, with 67,072 bytes of
shared memory; SM86 uses 244/246 registers. All four 64/128-wide kernel SASS
instruction streams are identical to the pre-change build. Dynamic shared-memory
opt-in is tracked per thread and current device.

Synthetic validation passes 490 checks, with one pre-existing hardware-specific
exact-attention test skipped. Coverage includes an independent dense CPU oracle,
ragged tiles, grouped heads, band masks, compact query buffers and canaries,
BF16 values outside FP16 range, production runtime dispatch, and existing narrow
attention paths. The initial three-prediction 2048 probe measures 3.75 seconds
per warmed prediction (previously 9.73), with 1.57 seconds in attention
(previously 7.47). These short-run timings are supplemented by the repeated-edit
validation below.

The full ten-edit 2048-square chain was regenerated from the original starting
image, with the same noise and cached prompts, each time feeding the new runner's
own preceding output into its next edit. Mean timings over edits 5--10 are:

| Runner | Sampling stage | Total per edit |
| --- | --- | --- |
| Previous Slopfab | 123.1 s | 134.9 s |
| Fused 256-wide Slopfab | 58.5 s | 67.1 s |
| Saved official Python run | 79.7 s | 95.3 s |

This is a 2.11x sampling-stage and 2.01x total speedup in the same diagnostic
harness on the RTX 5090 at 450 W. Text features are cached; native totals include
model loading, VAE work, snapback and artifact IO. The Python numbers retain the
resident-model timing scope documented above.

The final RGB8 MAE against official Python is 0.61779, versus 0.58419 with the
previous kernel. Before snapback it is 0.87866 versus 0.83894; changed-region MAE
is 3.8039 versus 3.5612. Final latent relative L2 is 7.947% versus 7.514%. The
results remain visually close in this sequence but are not bit-identical.
All 20 output PNGs validate at 2048 x 2048. Compute Sanitizer reports zero
memory errors across 35 checks of the wide kernel, including large BF16 values
and masked/grouped-head cases.

Release CLI, shared library, CUDA probe and Vulkan probe builds pass. Public C
API smoke tests pass for masked edits and text-to-image generation, including
pixel validation, exact preservation outside the edit mask, and cancellation.

Artifacts are under `build/ideogram-wide/`, including compiler/SASS reports,
test logs and the full comparison run in `chain2048/`. The original comparison
directory remains available for baseline measurements. Per-edit errors and
timings are in `comparison.csv`; `summary.json` records the aggregate results.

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

CUDA and Vulkan also load these mixed-precision transformers directly. Use
`--transformer` to select a specific checkpoint when several are installed.

```powershell
slopfab image generate --model ideogram4.6 --transformer weights/Ideogram-4.6-dev_transformer_w4a8.safetensors --prompt "A blue ceramic vase on a wooden table" --seed 42 --out vase-w4.png
slopfab image generate --model ideogram4.6 --transformer weights/Ideogram-4.6-dev_transformer_w6a8.safetensors --prompt "A blue ceramic vase on a wooden table" --seed 42 --out vase-w6.png
```

Discovery checks `ideogram_4.6` first, then `Ideogram-4.6-dev_transformer`
under the weight roots and their `transformer` folders. The dev exports keep
the first and last blocks' attention and feed-forward projections in INT8.
Blocks 1 through 32 use packed W4A8 or W6A8 with ConvRot-256 and per-row
activation quantization. No conversion or quantization flag is needed.
The same Qwen encoder, VAE and 12-step schedule apply to both variants.

Transformer and Qwen3-VL-8B-Instruct projections accept floating-point weights or
Comfy INT8 ConvRot on CUDA and Vulkan. INT8 matrices require `int8_tensorwise`
metadata and one finite, nonnegative F32 scale per output row; ConvRot groups
are 4, 16, 64 or 256. Mixed floating-point and INT8 projections are supported.
Embeddings, normalization tensors, biases and VAE weights remain floating point.
The 32B MiniMax encoder
cannot substitute: its 5,120-wide states do not match the transformer's 13 × 4,096
input. The embedded Qwen tokenizer is used by default. Layers 0, 3, 6, 9, 12, 15, 18,
21, 24, 27, 30, 33 and 35 are captured after their blocks, interleaved by channel then
layer. Precomputed `prompt_embedding` tensors must be `[tokens,53248]` in that order.

Use `tools/ideogram_generation_smoke.py --library path/to/slopfab.dll
--transformer path/to/ideogram_4.6_int8_convrot.safetensors
--text-encoder path/to/qwen3vl_8b_int8_convrot.safetensors --backend cuda`
to exercise quantized generation, masked compositing and cancellation. The same
check accepts `--backend vulkan` and defaults to 12 steps.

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

The assistant generation prefix is included for text-to-image and omitted when
references are present. Precomputed prompt embeddings must use that same template.

Snapback is enabled by default for same-size edits: it restores unchanged pixels
from the first reference, with change threshold 15, Gaussian sigma 8, feather 60,
and Lab shade matching. Pass `--no-snapback` for raw edits (useful for subtle
global restyling). Explicit masks are composited after snapback. `--snapback`
also enables this postprocessing for Fibo 2 and H3-based still-image editing;
those models default to off. Different-size references, text-only generation,
video and outpainting do not receive snapback. This is native CPU postprocessing
shared by CUDA and Vulkan, with no Python or OpenCV runtime dependency.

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

`slopfab_request_set_image_snapback(request, enable)` accepts 1 (on), 0 (off),
or -1 (restore the model default), including for other supported image editors.

Outputs contain one RGB frame and no audio. Cancellation is checked between text
and transformer blocks and between pipeline stages. H3 adapters, caches, video
conditioning, outpaint, latent archives, upscaling and preview decoders are rejected.
`--dump-latents` writes `image_latents` in Ideogram's `[H/16,W/16,128]` layout.

## Validation tools

`tests/test_ideogram.cpp` covers the official schedule and chat templates, latent
conversion, reference packing/positions, dimensions, budgets and unsupported
options. `tests/test_snapback.cpp` covers drift restoration, changed-region
preservation, model defaults, explicit masks, lattice padding and outpaint exclusion.

```sh
python tools/ideogram_generation_smoke.py --library build/Release/slopfab.dll --text-only
python tools/ideogram_generation_smoke.py --library build/Release/slopfab.dll
python tools/ideogram_generation_smoke.py --library build/Release/slopfab.dll --backend vulkan
python tools/ideogram_reference.py --probe build/Release/slopfab_ideogramprobe.exe --model weights/transformer/ideogram_4.6_bf16.safetensors
python tools/w4a8_reference.py --probe build/Release/slopfab_ideogramprobe.exe --model weights/Ideogram-4.6-dev_transformer_w4a8.safetensors
python tools/ideogram_reference.py --probe build/Release/slopfab_ideogramprobe.exe --model weights/Ideogram-4.6-dev_transformer_w6a8.safetensors --device cuda --precise-gemm
python tools/ideogram_snapback_reference.py --probe build/Release/slopfab_ideogramprobe.exe
```

The C API smoke checks real inference, finite pixels, exact preservation outside a
mask, output ownership and cancellation. The reference tool requires PyTorch,
safetensors and the official source at `../Ideogram-4.6-dev-code/src/ideogram4`
(override with `--source`). It compares native arithmetic against official 4.6
blocks. `--reference` exercises two references using the official pipeline's
position function; `--probe slopfab_ideogramprobe_vulkan` selects Vulkan.
The default 12x12 latent fixture exercises the wide-attention path and retains
the 4% relative-L2 tolerance. The old 4x4 fixture is unusually BF16-sensitive:
official CPU and CUDA themselves differed by 5.46% with two references, so it
is not the default parity gate. The updated 154-token fixture measured 1.39%
relative L2 on native CUDA and 1.59% on Vulkan against official CUDA with two
reference images.

For the mixed dev exports, `w4a8_reference.py` compares the five packed projections
in block 1 with PyTorch INT8 equations. Use the Ideogram probe for the desired
backend. The full transformer comparison uses the upstream blocks with PyTorch
implementations of the quantized projections. On an RTX 5090, both formats and
both backends measured under 1.9% relative L2 on a saved 256-square edit input.
All 20 projection checks passed the 1e-5 relative RMS limit.

The W4A8 synthetic two-reference case is sensitive to attention rounding.
With `--device cuda --precise-gemm --reference`, the default PyTorch attention
comparison exceeded 4% (7.05% on CUDA and 7.52% on Vulkan). Adding `--math-sdpa`
changed PyTorch's own prediction by 7.64% and gave 3.73% and 3.79% respectively
against the same native outputs. The comparison threshold stays at 4%.

The snapback comparison uses NumPy, Pillow and OpenCV and imports the official
`snapback.py` directly. Native analytic Lab conversion can differ from OpenCV's
lookup tables by small RGB8 rounding amounts; unchanged pixels remain exact.
The six comparison cases passed, with maximum error one RGB8 level and mean
error at most 0.115 levels; identical images and low-drift cases were exact.
Four-step 256x256 masked-edit C API smoke tests passed on CUDA and Vulkan with
snapback enabled, checking finite pixels, exact mask preservation and cancellation.

Upstream latent statistics and snapback are Apache-2.0; the license is included in
`third_party/ideogram/LICENSE`. Model weights retain their separate licenses.

The following historical evaluations predate the official 4.6 corrections and
snapback. They describe the earlier compatibility implementation.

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

An intermediate change doubled the reference spatial stride and improved two
visual examples. The official source subsequently disproved that inferred layout:
reference coordinates use unit stride near text, not the output's 65536 plane.
The physical-grid-alignment regression test has been replaced with official
position checks. Those earlier comparisons do not validate the current pipeline.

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

The CUDA text encoder streams Qwen weights through two GPU slots and reuses
temporary buffers across layers. It writes the 13 selected hidden states
directly into the BF16 conditioning tensor on the GPU. This avoids copying
each state to the CPU and uploading the interleaved result.

On Windows with an RTX 5090, a 2,061-token prompt, BF16 Qwen and a W4A8
transformer, conditioning took 3.65 and 3.72 seconds in two runs with warm
file caches. The previous build took 8.59 seconds between those runs. All
three 256-square, 12-step C API generations produced identical RGB bytes.
Cold file reads can add time. Each job still loads the encoder weights.

The VAE still uses FP32 convolutions. A fused 256-wide attention kernel and
reducing repeated model uploads between separate jobs remain opportunities.
The present wide-attention path still writes tiled scores/probabilities to
device memory.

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
