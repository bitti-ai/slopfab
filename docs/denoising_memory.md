# CUDA denoising memory

The CUDA transformer defaults to 2,048-row projection/FFN chunks. Flash2 also
uses compact query and attention-output buffers. These changes apply to all
supported transformer checkpoints, including Animate, without filename checks.

## Progress and measurement

The CUDA and Vulkan generation paths notify `kDenoising` **before** starting
their first denoiser evaluation. That entry event has `step=-1` and a populated
`total_steps`. Subsequent events keep their existing zero-based completed-step
index. Cancellation at entry stops before the first evaluation.

Set `SLOPFAB_PROFILE=1` before starting the application to print immediate,
flushed CUDA memory/timing boundaries for:

- `transformer.weights`: checkpoint upload and adapter loading;
- `transformer.text`: text projection and token refiner;
- `transformer.sequence`: geometry and denoising workspace allocation;
- `denoising.forward`: each actual transformer evaluation.

Each boundary reports device-wide used/free GiB. An exception prints a
`failed` boundary, so the last log remains useful when allocation fails.
These are samples, **not exact allocation peaks**, and include other GPU
processes. Sampling adds no explicit synchronization. Sequence preparation
also prints token counts, chunk size, Q/output and K/V sizes, and old/new
workspace reservations before allocation.

## DirectStorage on Windows

Windows x64 builds automatically try DirectStorage for eligible H3 and
Qwen weights on CUDA and Vulkan, and for the [MOSS](moss.md) and
[Fibo](fibo2.md) diffusion transformers on Vulkan. This applies to
file-backed safetensors checkpoints larger than 64 MiB.
Set `SLOPFAB_PROFILE=1` to see transfer counts or the reason for falling
back. Set `SLOPFAB_DIRECTSTORAGE=0` to use the original uploaders.
Setting it to `1` enables diagnostics and still permits fallback.

DirectStorage writes checkpoint bytes into D3D12 heaps shared with the
selected GPU. No checkpoint conversion is required. Borrowed overlays,
adapter merges, reordered QKV data and blocks held in pinned RAM use the
existing uploaders. Linux builds do not depend on DirectStorage.

- **H3 Qwen3-VL on CUDA** loads the INT8 ConvRot or NVFP4 decoder layers
  into one resident allocation or two alternating streaming buffers. Each
  streaming buffer is refilled only after CUDA finishes reading it. A failed
  read switches the encoder to CUDA uploads and retries the affected layer
  or resident load. Successful reads avoid pinning the full checkpoint.
- **H3 Qwen3-VL on Vulkan** imports eligible attention and feed-forward
  matrices and large NVFP4 block scales as each layer runs. Small norms
  and converted scales use staging. Both backends gather only the requested
  token embedding rows on the CPU. The separate H3 vision tower keeps its
  existing upload path.
- **Other Qwen text encoders** for MOSS, Fibo, Krea, Ideogram and ClipProj
  can import unmodified projection weights on CUDA and Vulkan. CUDA caches
  individual allocations of at least 1 MiB alongside the other layer weights.
  Converted host tensors still use CUDA copies.
- **CUDA H3 diffusion** imports a single heap. The generation loader releases its
  file mapping before submitting reads. A failed transfer discards the
  partial arena and retries the checkpoint with CUDA staging.
- **Vulkan H3** imports projection data and large auxiliary buffers through
  `VK_KHR_external_memory_win32`. The driver must support importing D3D12
  heaps. Each eligible range is at least 1 MiB and a multiple of four bytes.
  Other ranges use staging. On import or read failure, the pool switches
  to staging for the rest of its lifetime.
- **Vulkan MOSS and Fibo** read projection tiles in their checkpoint
  format. The existing Vulkan shader expands INT8 codes with their per-row
  scales into BF16 for matrix multiplication. Blocks are still released
  as the model advances, so repeated evaluations can read weights again.

The loader shares a verified DirectStorage file handle across reads from
the same mapping. Text encoders retain the mapping for metadata and CPU conversions.
Windows can suspend BypassIO while a file is mapped. Performance depends
on the drive, driver and file cache. The Vulkan transfer count is printed
when the buffer pool is released and includes repeated reads.

### Build and verification

CMake fetches the checksum-pinned Microsoft.Direct3D.DirectStorage 1.4.0
NuGet package on Windows CUDA or Vulkan builds and embeds `dstorage.dll` and
`dstoragecore.dll` in both `slopfab.exe` and `slopfab.dll`. The portable
archive and native installation need no separate DirectStorage files.
Offline builds can set
`SLOPFAB_DIRECTSTORAGE_ROOT` to the extracted SDK directory. If the
download is unavailable, the build continues without DirectStorage.
Use `-DSLOPFAB_ENABLE_DIRECTSTORAGE=OFF` to skip the SDK entirely.

On the first eligible upload, Slopfab extracts the runtime to
`%LOCALAPPDATA%\slopfab\directstorage\<hash>\`. The hash identifies the
embedded DLL pair, so the CLI and C API share the cache. Each process
checks the cached files against the embedded bytes before loading them
and replaces missing or damaged files. If extraction or loading fails,
Slopfab uses staged uploads. Setting `SLOPFAB_DIRECTSTORAGE=0` skips
extraction entirely.

Run `ctest --test-dir build -C Release -R directstorage --output-on-failure`
after building the applicable `slopfab_directstorage_tests`,
`slopfab_vulkan_directstorage_tests` and `slopfab_directstorage_fixture`
targets. The fixture uses Python to test cache reuse, repair, concurrent
starts and fallback without a GPU. The Vulkan test compares
INT8 matrix slices against staged weights after closing the checkpoint.
The CUDA integration case crosses
the 4 GiB destination boundary and skips when less than 8 GiB is free.

To compare a real H3 Qwen checkpoint with DirectStorage enabled, disabled
and forced to fall back, run the following from the repository root.
Use `--mode streaming`, `--mode resident` or `--mode vulkan` to select a
single mode. The resident check requires enough VRAM for all 50 layers.

```powershell
python tests/test_direct_storage_text.py build/Release/slopfab.exe weights/text_encoder/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors
```
To compare a real H3 checkpoint, run the CUDA test executable with the checkpoint
path as its argument and `SLOPFAB_ARENA_HASH=1`, once per upload mode. Compare
the two arena hashes and confirm the DirectStorage byte count. Disable
hashing for timing runs because it reads the entire arena back to the CPU.

## What changes

Projection, FFN and final normalization scratch is bounded by the row chunk,
including inside the text refiner. Sequence preparation resizes its scratch
arena before allocating the sequence buffers, releasing an oversized refiner
or previous-request reservation. The arena stays fixed during denoising.

For Flash2, each block first builds full K/V from the original hidden state.
It then projects, normalizes and rotates one Q chunk, attends against all K/V,
and immediately projects the attention output back into that chunk's hidden
rows. Later queries read disjoint hidden rows, so the original computation is
preserved. Frame bands use each chunk's global query offset.

At 150,000 tokens and 7,168 attention channels, compact Q/output saves
**3.951 GiB** compared with full Q/output. The 8,192-to-2,048 row-chunk change
saves roughly another **1 GiB** of scratch for the production INT8 ConvRot
architecture. These are allocation estimates, not a promise that every
10-second geometry fits: weights, adapters, K/V, hidden state and optional
block-cache buffers still occupy VRAM.

## Controls and backend coverage

- Flash2 defaults to compact queries in both the refiner and main transformer.
- Exact, Sage2, Sol and blocked main attention retain full Q/output buffers.
  Their row-wise scratch still uses the smaller chunks.
- Full-tensor diagnostic capture retains full Q/output for its capture contract.
- Vulkan receives the progress fix; these allocator/kernel changes are CUDA-only.
- `SLOPFAB_DIT_FULL_QUERIES=1` restores full Q/output for comparisons while
  retaining the smaller row scratch.
- C++ callers can use `Transformer::set_row_chunk(rows)` and
  `set_query_chunking(enabled)` before preparation. Compact queries require a
  row chunk divisible by Flash2's query-tile size (currently 128); other sizes
  retain full Q/output. `workspace_bytes()` reports the actual reservation.

## Automatic block offloading

CUDA generation plans weight residency before uploading the transformer. If
the weights and estimated working memory fit, all blocks stay resident.
Otherwise it selects the shortest suffix of main transformer blocks that fits
the budget, accounting for **both** alternating GPU transfer slots. Streaming
one or two similarly sized blocks usually provides no net saving because the
slots occupy that space too.

The estimate reserves the larger of text preparation and denoising memory,
including the requested block cache, LoRA scratch, conservative ConvRot scratch,
and **1 GiB of safety headroom**. Available space comes from current device-wide
free memory. This is a load-time estimate, not a hard allocator limit; another
process allocating VRAM afterward can still cause an OOM.

Selected attention/FFN weights, norms, quantization metadata and LoRA factors
are converted once into owned, pinned CPU storage. They are never first loaded
as a complete GPU model. Input/output projections, the token refiner, and AdaLN
timestep-conditioning weights remain resident; AdaLN is evaluated across all
blocks before the block loop. No checkpoint is rewritten or requantized.

A separate CUDA stream prefetches the next selected block while the current
block computes. Events prevent transfer slots from being overwritten before
their previous users finish. Logical adapter keys remain distinct even when
blocks share a GPU address. Streaming also works across repeated evaluations
and block-cache skips; CPU staging outlives the original checkpoint mapping.

### Budget controls

Automatic selection is enabled for the normal CUDA generator. Optional process
environment variables must be set before launching the application:

| Variable | Behavior |
| --- | --- |
| `SLOPFAB_DIT_VRAM_GIB=22` | Plan for at most 22 GiB total device usage, including existing allocations. |
| `SLOPFAB_DIT_OFFLOAD_BLOCKS=12` | Stream the last 12 blocks, still checking the memory budget. |
| `SLOPFAB_DIT_OFFLOAD_BLOCKS=0` | Require fully resident weights; fail early if they exceed the budget. |

An `offload` log line reports the selected half-open block range, GPU weight
and adapter bytes (including transfer slots), pinned CPU bytes and working-memory
reserve. `SLOPFAB_PROFILE=1` also reports `offload.wait` in the step timeline.
If even the fully streamed plan cannot fit, reduce the sequence geometry or
raise the configured budget; streaming cannot remove activation memory.

Low-level C++ callers pass `TransformerLoadOptions` to `Transformer::load`,
including the intended `layout` and whether block caching will be enabled.
Set attention mode and chunk options before loading so the estimate matches
execution. Reload to replan residency for a different geometry. The low-level
default without a layout preserves resident loading. `offloaded_blocks()` and
`offloaded_host_bytes()` expose the selected residency. Full-tensor diagnostic
capture requires resident weights and rejects a streamed plan explicitly.
This feature currently applies to CUDA; Vulkan residency is unchanged.

## Validation

Focused CUDA tests compare compact and full-buffer attention bit for bit,
covering 64/128-wide heads, ragged sequence tails, frame-band offsets and
output-buffer guards. Transformer tests cover refiner output, RoPE, AdaLN,
repeated forwards, workspace shrinking and every Animate LoRA projection type.
Row-chunk comparisons allow BF16 rounding differences caused by GEMM shape.

`tools/reference_generation_smoke.py DLL REPOSITORY_ROOT` additionally asserts
the denoising entry event and completed-step sequence during a real DLL run.
An RTX 5090 comparison using the local Viggle INT8 ConvRot checkpoint and
distillation adapter produced **identical decoded video/audio bytes** with
4,874 packed rows and 2,048-row scratch in both runs:

| Query buffers | Workspace | Sampled denoising usage | One forward |
| --- | ---: | ---: | ---: |
| Full | 1.033 GiB | 23.928 GiB | 1.541 s |
| Compact | 0.957 GiB | 23.854 GiB | 1.569 s |

Timings are single-run observations. This small run exercises the integration;
it does not establish memory requirements or throughput for a user's full clip.
The existing CPU-reference comparison retains 11 documented deferred checks; the
exact-attention integration test skipped on the installed driver/runtime tuple.

### Offloading validation

Planner tests include transfer-buffer costs, uneven block sizes and budgets
that cannot fit. CUDA comparisons use six blocks with adapters on every
attention/FFN projection, stream one/five/all blocks, repeat evaluations and
sequence preparation, exercise block-cache skips, release source checkpoints
before execution and verify cleanup. Outputs match resident execution bit for bit.

With `SLOPFAB_DIT_VRAM_GIB=22`, the same real Animate/LoRA smoke case above
selected blocks **[41,50)**: 3.455 GiB of pinned CPU storage and two GPU slots
totaling 0.768 GiB. Sampled denoising usage dropped from **23.854 to 21.110 GiB**.
Decoded video and audio bytes were identical. One forward took 1.664 seconds
versus the earlier resident observation of 1.569 seconds; these single-run
measurements do not predict full-clip throughput. Regression checks passed:
21,289 CPU, 209 C API and the selected CUDA suites, with the same existing
deferred checks and exact-mode skip described above.
