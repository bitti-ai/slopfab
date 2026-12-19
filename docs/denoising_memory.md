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

- `transformer.weights`: shared weights, adapter preparation and layer memory reservation;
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

Windows x64 builds can use DirectStorage for eligible CUDA layer streams,
Vulkan H3 and Qwen weights, and the [MOSS](moss.md) and [Fibo](fibo2.md)
diffusion transformers on Vulkan. This applies to file-backed safetensors
checkpoints larger than 64 MiB.
Set `SLOPFAB_PROFILE=1` to see transfer counts or the reason for falling
back. Set `SLOPFAB_DIRECTSTORAGE=0` to use the original uploaders.
Setting it to `1` requests DirectStorage ahead of RAM for streamed CUDA
layers, enables diagnostics and still permits fallback.

Single-pass CUDA prompt layers use the file cache and chunked staging up
to the RAM budget. Excess layers can use DirectStorage through the same
two GPU slots. Forcing DirectStorage bypasses the RAM budget and background
producer. The submitting thread waits for each DirectStorage batch and can
overlap a successor read with GPU work already queued.

On initial CUDA H3 load, the planner subtracts the chosen weights,
transfer slots, replay buffers, activations and safety reserve from
available VRAM. While a DirectStorage queue holds a shared heap open,
CUDA can count the heap and its import separately. Automatic mode allows
for one extra copy of the layer heap sizes in that remaining budget.
It gives reusable slots priority and stages resident layers in chunks if
their import would exceed the budget. The shared weights can still use
DirectStorage independently. With profiling enabled, look for
`H3 DirectStorage preflight` when this changes the transfer path.
`SLOPFAB_DIRECTSTORAGE=1` bypasses this estimate for diagnostics.
The loader still retries actual allocation failures in automatic mode.

DirectStorage writes checkpoint bytes into D3D12 heaps shared with the
selected GPU. No checkpoint conversion is required. Detached overlay tensors,
adapter merges, CPU conversions and blocks held in pinned RAM use the
existing uploaders. Linux builds do not depend on DirectStorage.

- **H3 Qwen3-VL on CUDA** loads the INT8 ConvRot or NVFP4 decoder layers
  into one resident allocation or two alternating streaming buffers. Each
  streaming buffer is refilled only after CUDA finishes reading it. A failed
  read switches the encoder to CUDA uploads and retries the affected layer
  or resident load. Successful reads avoid pinning the full checkpoint.
- **H3 Qwen3-VL on Vulkan** imports eligible attention and feed-forward
  matrices and large NVFP4 block scales as each layer runs. Small norms
  and converted scales use staging. Both backends gather only the requested
  token embedding rows on the CPU. CUDA streams the vision tower separately
  and schedules its mergers with the blocks that use them.
- **Other Qwen text encoders** for MOSS, Fibo, Krea, Ideogram and ClipProj
  can import unmodified projection weights on CUDA and Vulkan. CUDA groups
  matrices and auxiliary tensors by layer. Converted host tensors still
  use CUDA copies.
- **CUDA H3 diffusion** can import separate heaps for shared weights,
  retained layers and up to two reusable slots. The stream retains a mapped
  view for fallback. If a retained read fails, the runtime waits for earlier
  readers, discards the affected heap and refills its slices on demand.
  A failed FIFO read retries just that slot. Subsequent reads use staging.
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
The streaming test also checks a mixed path with a 1 GiB RAM budget.
Use `--mode streaming`, `--mode resident` or `--mode vulkan` to select a
single mode. The resident check requires enough VRAM for all 50 layers.

```powershell
python tests/test_direct_storage_text.py build/Release/slopfab.exe weights/text_encoder/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors
```
To compare a real H3 checkpoint, run the CUDA test executable with the checkpoint
path as its argument and `SLOPFAB_ARENA_HASH=1`, once per upload mode. Compare
the two arena hashes and confirm the DirectStorage byte count. Disable
hashing for timing runs because it reads the entire arena back to the CPU.

### Reference activation streaming

CUDA H3 also uses the layer streamer to replay compressed conditioning rows
when `--reference-cache` is enabled. The [reference cache guide](reference_media.md#faster-sampling-with-large-h3-references)
covers RAM limits, temporary storage, DirectStorage and fallback.

## What changes

Projection, FFN and final normalization scratch is bounded by the row chunk,
including inside the text refiner. Sequence preparation resizes its scratch
arena before allocating the sequence buffers, releasing an oversized refiner
or previous-request reservation. The arena stays fixed during denoising.

The CUDA H3 planner and runtime share one region between the K/V pair,
the FFN projection and activation pair, and the two FP32 buffers for the
input and output heads. The region holds the largest of the three aligned
pairs. Each block consumes all K/V rows before using the FFN buffers, and
the heads run outside the block loop. Query and attention output remain
separate except for grouped Sage2. At 2,048 rows per chunk and the standard
H3 dimensions, sequences of at least 6,144 rows save 252 MiB.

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
- Exact, Sol and blocked main attention retain full Q/output buffers.
  Their row-wise scratch still uses the smaller chunks.
- Sage2 keeps full heads whenever the VRAM budget allows it. On supported
  H3 models it can automatically group heads as described below.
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

Input/output projections and AdaLN weights remain resident. With a planned
layout and a mapped checkpoint, ordinary BF16 refiner blocks and the final
refiner normalization share one temporary device slot. The loader retains
the file mapping to reload them for subsequent prompts. It budgets the slot
during text preparation and frees it once the prompt is cached. Refiner
adapters, interleaved QKV, conversions and full-arena diagnostics retain the
resident path. Streaming preserves the checkpoint format and precision.

### Automatic Sage2 head grouping

When full heads cannot fit even after weight offloading, CUDA H3 tries
successively smaller divisors of the head count on load and resume. For
56 heads it tries 28, 14, 8, 7, 4, 2 and 1. Each candidate includes the
requested geometry, linear and attention scratch, weight slots and safety
reserve. The largest fitting group wins. No extra setting is required.
`SLOPFAB_PROFILE=1` prints the selected head count and pinned output size.

Each group reads the original hidden state, projects its Q/K/V channels,
applies normalization and RoPE, then attends to the entire sequence.
Sage2 writes over Q after packing all inputs. The results are staged in
one pinned BF16 output tensor sized by packed rows × attention width,
reserved before the layer RAM cache. The GPU reassembles complete rows
before the output projection so all heads share the original activation
scales. The cost is extra projection passes and a round trip through RAM.

Grouping applies to dense, unbanded Sage2 with 128-wide heads. Q/K/V LoRA
adapters use the same head slices. Full-tensor capture requires full heads.
Grouped runs compute all reference rows and skip optional replay caching.
The loader never selects a different checkpoint or attention backend to fit.

### Reusing H3 weights

A matching CUDA split reuses the transformer automatically. For separate DLL
calls, set `slopfab_request_set_reuse_models(request, 1)` on each request and
use the same session, or use the default session for both. In C++ set
`RunOptions::reuse_models`. Counted CLI runs enable reuse automatically.
A separate process starts with an empty cache.

Each session holds one H3 transformer. A change to the checkpoint, ordered
LoRAs or strengths, model family, CUDA device, attention mode or loading
settings invalidates it. File identities include path, size and modification
time. Changing the seed, text or resolution allows weight reuse. Each pass
prepares its own text, sequence geometry, attention and sampling state.

Under VRAM pressure, conditioning, upscaling or decoding can reclaim resident
blocks from the end of the stack. CUDA allocations shrink one block at a time.
DirectStorage uses a shared heap and releases that allocation as a unit.
The streaming FIFO, pinned host copies, checkpoint mapping and predictor survive.
The next pass checks its workspace budget and refills missing blocks on demand.
A larger streamed suffix can require new
transfer slots. A FIFO hit avoids a transfer. A sequential pass over a suffix
larger than the FIFO can still evict every previous entry before reaching it.
If the new layout cannot be prepared with the cached allocations, the loader
can retry from scratch. Use `SLOPFAB_PROFILE=1` to see per-pass block uploads.

Call `slopfab_session_clear` to release an explicit session's cache, or
`slopfab_reused_models_clear` for the default session. Clear the session before
replacing weights in place. Vulkan and the Qwen and VAE stages keep their
existing lifetimes.

### Predictive layer streaming

CUDA reserves the planned VRAM capacity at load time. Inference can start
as soon as the inputs and first required layer are ready. Depending on the
stack, weight transfers overlap input preparation or the first forward.
Checkpoint validation, small metadata reads, adapter preparation and shared
H3 weights still precede the first layer.

Each layer that fits has a permanent slice of VRAM. A second pass reuses
those bytes. When all 50 H3 blocks fit, two dense passes need 50 block uploads.
When the last 12 blocks use two FIFO slots, the same passes need 62 uploads.
Layers skipped by the block cache need no upload until first use. Full-tensor
captures and whole-arena hashes retain the eager diagnostic path.

MiniMax H3 generation runs the Qwen language stack once per uncached prompt.
CUDA uses two alternating decoder slots for both text and multimodal prompts.
Together the slots hold about 0.51 GiB of NVFP4 weights or 0.91 GiB of
INT8 weights. These figures exclude activations, workspaces and vision.
The encoder skips the pinned layer cache and unloads before denoising.
Sessions can still reuse the finished prompt embedding.

A single reference image also uses two slots for the vision tower. Multiple
images or video frame pairs reuse the vision weights across passes, so the
tower keeps its normal retention plan for those requests. Standalone CUDA
encoders can still request automatic, resident or reusable streaming modes.
The default streaming text export uses the single-pass plan.

For an ascending CUDA encoder pass, a worker reads the checkpoint and queues
transfers into those two slots. It can submit both before the first block
runs. To reuse a slot, it waits until the consumer has recorded the last
kernel reading that slot. The copy stream waits on the recorded event. This
also applies to Ideogram, Fibo, Krea and ClipProj prompt layers. Cancelling
a pass stops the worker and joins it before the buffers are released.

When an entire stack fits, Ideogram, Fibo, Krea and MOSS can stage their
denoising layers while preparing the transformer inputs. MOSS also stages its
text encoder during tokenization. H3 can stage the resident reference encoder
and video and audio decoders during setup. These transfers use the original
VRAM reservation. DirectStorage retains its ordinary submission path. Look
for `background upload` with `SLOPFAB_PROFILE=1` to see which stacks qualify.

Fixed passes can supply the next layer directly. For other access patterns,
the scheduler trains a tiny CPU language model on the layer IDs
actually requested. It embeds the last two IDs in 16 dimensions
each, uses a separate embedding bank for cache reuse, and learns a softmax
output with one gradient update per observed transition. With 50 streamed
layers this takes 3,200 trainable floats. Training lasts for the lifetime
of the loaded model. No prompt data or training files are saved.

The first prediction starts at the beginning of the streamed range. A
sequential bias handles dense passes immediately. H3 redirects predictions
inside a known skipped span to its end. Qwen normally runs once per prompt
in fixed order. The model can only request a transfer. Execution checks
the requested ID on every access and loads it on a miss.

The offloaded suffix has two reusable slots in VRAM, or one for a single
block. After launching compute, the runtime prefetches one predicted
successor. It keeps the current reader's slot intact and refills the other
slot after its previous read and upload finish. This also applies when a
prediction misses or the current layer was already in a slot. LoRA offsets
resolve against the active slot even after a skip.

The runtime budgets RAM per stack. It leaves the greater of 1 GiB and 20%
of available memory free when planning. Windows uses the smaller of
available physical memory and commit headroom. Layers with permanent VRAM
slices do not need a second persistent copy. For the streamed layers,
the planner walks the execution order and takes each whole layer that
fits the remaining budget. A smaller later layer can fill a gap.

1. **RAM** — a separate worker packs reusable layers into pinned buffers
   while GPU uploads and compute proceed. An out-of-order demand takes
   priority after the current read. Completed layers stay cached until
   the stack is released. If pinning fails, already packed layers stay
   valid and the remaining layers use the available fallback. One-pass
   encoders instead request read-ahead into the OS file cache. These hints
   are advisory. A demand read can proceed immediately through staging.
2. **DirectStorage** — read eligible overflow ranges into shared GPU heaps on
   Windows. H3 keeps converted records and adapter factors in host memory.
   These upload separately. Interleaved QKV can be read in head slices.
3. **Chunked staging** — copy from the mapped file through at most two
   reusable 8 MiB pinned buffers per stream. The OS may cache file pages.
   This bound covers transfer scratch, excluding converted data and adapters.

On Windows, staged uploads and pinned RAM fills can read checkpoint ranges
directly into the pinned buffers. This avoids faulting every weight into the
process's mapped view. Windows MSVC builds split single-pass reads of 4 MiB
or more across up to four independent file handles. All reads finish before
the GPU copies that chunk. If a read fails, the loader copies the affected
range from the mapping.

On an RTX 5090 with warm file caches, a 26-token H3 video prompt using
NVFP4 Qwen took 2.21 and 2.61 seconds to condition, compared with 3.48
seconds in the previous build between those runs. All three 128×128,
22-frame, two-step runs produced identical saved latents, video and audio.
Cold loads still depend on drive throughput.

#### Background transfer measurements

The following Windows RTX 5090 timings compare the previous scheduler
(`84febbc6`) with background uploads and temporary buffer reuse. Each
number is a mean in seconds over two warm CLI runs per build, with seed 42,
two denoising steps and `SLOPFAB_PROFILE=1`. Conditioning spans the
conditioning and model-loading progress events. Total includes process
startup and output. The image tests used 512×512 PPM output and the video
test used 22 frames at 512×320. Ideogram used a synthetic 40-element layout.
The other prompts were short. All saved latents and output media matched
byte for byte across builds.

| Model | Conditioning before | Conditioning after | Total before | Total after |
| --- | ---: | ---: | ---: | ---: |
| MOSS Image INT8 | 2.108 | 1.628 | 4.518 | 3.220 |
| Fibo 2 Edit Turbo INT8 | 1.479 | 1.436 | 4.200 | 3.431 |
| Krea 2 Turbo INT8 | 1.479 | 1.374 | 4.367 | 3.748 |
| Ideogram 4.6 W4A8, BF16 Qwen | 2.449 | 2.381 | 5.528 | 5.216 |
| MiniMax H3 FL2VA W4A8, NVFP4 Qwen | 2.271 | 2.222 | 7.886 | 7.841 |

H3 video and audio decode together fell from 0.947 to 0.832 seconds.
The difference in total video time is within run-to-run variation. These
short runs emphasize startup costs. The first run after changing checkpoints
can take considerably longer, especially when weights must be read from disk.

#### Forced DirectStorage on Ideogram

The following measurements predate partial RAM prefetch. On Windows with
an RTX 5090, 64 GiB of RAM and a CT2000P3SSD8 NVMe drive, the default
loader was faster on repeat generations. These tests used
Ideogram 4.6 W4A8, BF16 Qwen3-VL-8B, a 40-element JSON scene prompt,
512×512 PPM output, two steps and seed 42. Each run launched a new process.
With `SLOPFAB_PROFILE=1`, the logs confirmed DirectStorage transfers for
Qwen, the transformer and the decoder when `SLOPFAB_DIRECTSTORAGE=1`.
The default runs left that variable unset.

| File state | Loader | Conditioning (s) | Process to exit (s) | Physical reads during conditioning (GiB) |
| --- | --- | ---: | ---: | ---: |
| Fresh copies, two first runs | Default | 6.02, 6.10 | 11.14, 11.30 | 12.97 |
| Fresh copies, two first runs | Forced | 5.23, 13.56 | 10.41, 33.67 | 12.97 |
| Repeat, mean of four | Default | 2.24 | 4.90 | <0.01 |
| Repeat, mean of four | Forced | 5.17 | 9.65 | 12.94 |

Fresh copies used unbuffered `robocopy /J` before timing. These trials
measured cold checkpoint reads without rebooting Windows. The physical
disk counter covers the entire drive. The first runs used separate copies
and varied considerably, including a 13.08 s delay before conditioning on
the second forced run. On the same two copies immediately after DirectStorage,
default conditioning still read 12.94 GiB and took 5.79 and 14.80 s.
This sample cannot establish a reliable cold-start advantage. Once Windows
cached the weights, forced transfers continued reading from disk. Latents
and output images matched byte for byte across all 14 runs.

#### Partial RAM prefetch checks

With the same Ideogram workload, `SLOPFAB_LAYER_VRAM_MIB=0` forced two
working slots and `SLOPFAB_LAYER_RAM_MIB=1536` allowed 4 of 36 Qwen layers
in the file-cache plan and 9 of 34 transformer layers in pinned RAM.
DirectStorage handled eligible overflow. Disabling it used chunked staging
for overflow. Removing the RAM cap allowed all 34 transformer layers to
stay pinned across steps. Latents and PPM bytes matched in all three cases.

With default budgets, four warm runs per build averaged 2.27 s conditioning
before the change and 2.37 s with read-ahead. Neither build needed physical
disk reads during warm conditioning. Cold measurements varied with drive
load and do not establish a speedup.

The pi-H3 overlay keeps a reference to its base mapping and copies detached
replacement records. Low-level callers can supply `TransformerLoadOptions::overlay_base`
for this behavior. A borrowed H3 checkpoint without a base mapping still
requires owned CPU copies of offloaded blocks and eager upload of retained blocks.

### Other CUDA model families

The same scheduler manages repeated transformer blocks and convolutional
stages. Each stack starts independently. A request can still need tokenization,
checkpoint checks, shared projections, normalization parameters, adapter
preparation and workspace allocation before the first block can run.

| Family | Streamed weights |
| --- | --- |
| Video and conditioning | H3 diffusion, Qwen3-VL text and vision, ClipProj student, keyframe and reference encoding, H3 video and audio VAEs, Sol-H3, pi-H3 and TAEH3 decoding |
| Image | MOSS, Fibo, Krea and Ideogram transformers, their Qwen stacks, image VAE stages and image refiners |
| Music | MiniMax Music3, ACE and YuE language, generation and audio decoding stacks |
| Upscaling | Real-ESRGAN, H3 latent upscaler, SeedVR2 restoration transformer and VAE |
| Speech | Whisper encoder and decoder layers |

Each loader still accepts its existing checkpoint formats. These include
FP32, FP16, BF16, FP8, INT8, W4A8, W6A8, NVFP4 and NF4 where supported.
Packed matrices travel with scales and lookup tables. Some layers need
converted weights. For example, CUDA can widen FP16 or BF16 to FP32 in
the destination slot using a 2 MiB device scratch buffer. Folded audio
convolutions can require a CPU conversion on first use or on a cache miss.

Ideogram, Fibo and Krea read each Qwen language layer once per encoder
instance. They use two GPU slots with bounded staging and skip the pinned
layer cache. Explicit `SLOPFAB_DIRECTSTORAGE=1` still requests DirectStorage.
MOSS can reuse the same encoder for a negative prompt and keeps the normal
retention plan.

For stacks outside the H3 diffusion and main Qwen text planners, the
default retention budget leaves the greater of 2 GiB and one third of
currently free VRAM for other work. [SeedVR2](seedvr2.md) also applies its
own cache budget. Working slots must fit even when retention is disabled.
Several stacks can coexist, and activation or temporary allocations can
still exhaust device memory. Retention ends when the runtime releases
the stack, for example when it finishes conditioning. CPU-only models,
CPU preprocessing and Vulkan keep their existing loading paths.

### Emulating smaller CUDA machines

Set `SLOPFAB_DEBUG_VRAM_MIB` and `SLOPFAB_DEBUG_RAM_MIB` before starting
Slopfab. Either variable can be omitted. Values are positive whole MiB.
For example, use these PowerShell settings for 6 GiB VRAM and 16 GiB RAM.

```powershell
$env:SLOPFAB_DEBUG_VRAM_MIB = '6144'
$env:SLOPFAB_DEBUG_RAM_MIB = '16384'
$env:SLOPFAB_PROFILE = '1'
```

Change VRAM to `16384` for the 16/16 case. To return to native memory
budgets, remove the two settings and restart the process.

```powershell
Remove-Item Env:SLOPFAB_DEBUG_VRAM_MIB, Env:SLOPFAB_DEBUG_RAM_MIB -ErrorAction SilentlyContinue
```

The CUDA planners subtract device usage reported by CUDA from the VRAM
ceiling. The host budget subtracts process private commit on Windows or
anonymous resident memory on Linux. Physical availability still bounds both
budgets. The normal activation reserves and layer cache limits still apply.
Profile lines marked `planner` show effective memory. Device inventory and
hardware counters continue reporting physical memory.

The debug checks also reject oversized Slopfab device and pinned buffer
requests and DirectStorage imports. They do not partition hardware or
restrict the OS file cache, library allocations, other applications, or
ordinary CPU allocations. The GPU and storage keep their native speed.
Vulkan is unaffected.

#### Ideogram memory comparison

On Windows with an RTX 5090 and 64 GiB RAM, Ideogram 4.6 W4A8 and BF16
Qwen3-VL-8B generated a 512×512 image from a 40-element JSON prompt at
seed 42 and 12 steps. After one warm-up, each row averages two new CLI
processes, with the second round in reverse order. Total time includes
startup and output. Peaks are maxima across both runs. VRAM is device-wide
NVML usage sampled every 25 ms, including about 2.34 GiB before launch.
RAM is the process peak working set and excludes the OS file cache.

| VRAM / RAM (GiB) | Conditioning | Denoising | Total | Peak VRAM | Peak RAM |
| --- | ---: | ---: | ---: | ---: | ---: |
| Native (32 / 64) | 2.40 s | 3.17 s | 7.36 s | 9.58 GiB | 1.19 GiB |
| 16 / 16 | 2.75 s | 3.22 s | 7.77 s | 9.58 GiB | 1.23 GiB |
| 6 / 16 | 2.80 s | 4.37 s | 8.87 s | 5.75 GiB | 5.58 GiB |

With 16 GiB of RAM, 33 of 36 Qwen layers fit the file-cache plan and the
other three used DirectStorage, reading 1.08 GiB during conditioning. At
6 GiB VRAM the transformer kept six layers resident and streamed 28 from
pinned RAM, for 342 uploads over 12 steps. Both larger configurations kept
all 34 layers resident. All seven PPM images and latent dumps matched byte
for byte.

#### MiniMax H3 five-second memory comparison

The same Windows RTX 5090 and 64 GiB host ran H3 FL2VA W4A8 with NVFP4
Qwen3-VL-32B, the FP16 video VAE and FP32 audio VAE. The airship prompt
used 15 tokens. At 512×320, 12 Euler updates and seed 42, H3 aligned a
five-second request to 124 frames at 24 fps. The timings cover that full
generation including audio and writing Y4M, WAV and latent files. Trimming
the preview to 120 frames and encoding MP4 happened separately.

These measurements preceded the H3 DirectStorage preflight change.
Each timing is the mean of two fresh processes in opposite run orders.
The initial native warm-up took 58.32 s and read 16.45 GiB from disk.
The table excludes it. All seven sets of video, audio and latents matched
byte for byte.

| VRAM / RAM (GiB) | Conditioning | Transformer load | Denoising | Video + audio decode | Total | Peak VRAM | Peak RAM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Native (32 / 64) | 2.15 s | 2.05 s | 11.81 s | 3.25 s | 19.65 s | 15.73 GiB | 2.05 GiB |
| 16 / 16 | 3.41 s | 3.31 s | 12.04 s | 3.26 s | 22.40 s | 15.53 GiB | 2.62 GiB |
| 6 / 16 | 2.70 s | 1.74 s | 14.65 s | 3.96 s | 23.43 s | 6.38 GiB | 12.19 GiB |

Both RAM-limited configurations planned 47 of 50 encoder layers in the
file cache and read 0.77 GiB through DirectStorage during conditioning.
Native kept all 50 transformer blocks in VRAM. Both 16 GiB runs retried
the initial full DirectStorage reservation and succeeded with 47 resident
blocks and 83 uploads. At 6 GiB, all 50 blocks streamed through two slots
from 10.11 GiB of pinned RAM, for 600 uploads. Denoising read less than
1 MiB from disk in each measured run.

Peak RAM is the process working set. Peak VRAM is device-wide NVML usage
sampled every 25 ms, including about 2.26 GiB at startup. CUDA and NVML
accounted for memory differently. CUDA reported 5.25 GiB during 6 GiB
video decoding and briefly reported 21.81 GiB during the failed 16 GiB
reservation. The debug budgets exercise scheduling and fallback on the
5090. They cannot establish fit or throughput on smaller physical cards.

#### H3 load retry cost at 16 GiB VRAM and 16 GiB RAM

The two original failed `transformer.weights` attempts took 2.275 s and
1.203 s. To measure the net cost, we repeated the same five-second request
in four pairs of fresh processes with warm file caches, reversing the
order in alternate pairs. All eight video, audio and latent SHA-256 hashes
matched the original outputs.

| Loader | Retries across four runs | Resident blocks | Uploads per run | Mean transformer load | Mean total | Mean peak VRAM | Mean peak RAM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Before preflight | 4 | 47 | 83 | 2.51 s | 20.94 s | 15.60 GiB | 2.62 GiB |
| With preflight | 0 | 50 | 50 | 1.77 s | 20.15 s | 15.80 GiB | 2.10 GiB |

The planner had 0.42 GiB spare after reserving 11.76 GiB for weights
and 2.26 GiB for activations and headroom. It staged the 10.11 GiB of
resident blocks in chunks and still used DirectStorage for shared weights.
The failed attempts averaged 1.21 s in this comparison. The replacement
path took longer than the old successful retry alone, so the net savings
were 0.74 s during load and 0.79 s overall.

#### MiniMax H3 at 15 seconds and 768p

Before sharing K/V and FFN space, the same airship prompt, checkpoints,
seed 42 and 12 Euler updates ran at
1344×768 with SageAttention 2. H3 aligned 360 requested frames to 362 at
24 fps. The packed sequence had 107,856 video rows, 1,206 audio rows and
15 text rows, with no references. The 109,077 rows required an 8.298 GiB
transformer workspace within a 10.620 GiB activation and headroom reserve.

Each profile ran once in a fresh process on the RTX 5090, in order of
increasing memory budget. Times include generation and writing the full
aligned video, audio and latents. The 15-second MP4 exports were trimmed
to 360 frames and encoded separately.

| VRAM / RAM (GiB) | Conditioning | Load | Denoising | Video + audio decode | Total | CUDA denoising peak | Resident blocks | Block uploads |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Native (32 / 64) | 2.21 s | 2.27 s | 530.18 s | 39.56 s | 575.42 s | 22.96 GiB | 50 | 50 |
| 16 / 16 | 2.79 s | 1.85 s | 527.53 s | 39.63 s | 573.07 s | 14.84 GiB | 8 | 512 |
| 6 / 16 | 2.93 s | Rejected | — | — | 4.03 s to stop | — | — | — |

Both completed runs produced identical video, audio and latents without
a load retry. SageAttention 2 took about 71% of denoising time in each.
The 0.4% difference in total time is too small to rank the profiles from
one run each. At 16 GiB the planner targeted 42 streamed layers for RAM.
The final pinned cache held 1,655 MiB. Denoising read under 1 MiB from
disk on this warm host.

Device-wide NVML peaks were 24.11 GiB native and 16.13 GiB emulated.
Both processes peaked at 5.89 GiB of working set. Private committed memory
reached 21.35 and 17.36 GiB respectively. The debug settings guide CUDA
allocation and caching decisions and do not cap Windows process commit.
The 6 GiB request stopped before weight allocation because the activation
reserve alone exceeded the budget, even with all blocks streamed.

#### Separate 6 GiB continuation run

The same prompt and 1344×768 canvas also ran with Flash2 compact queries,
an initial 22 frames and 20 continuations of 17 new frames each. Each
continuation locked five overlap frames. The 21 processes used 12 steps
per window and seeds 42 through 62. Each saved the joined latents, with
only the final process decoding all 362 frames. This changes the motion
and temporal context, so the timing is separate from the Sage2 comparison.

Summed process time was 669.40 s. CUDA peaked at 4.97 GiB during denoising
and 5.74 GiB during video decoding. NVML peaked at 6.89 GiB device-wide
and process working set peaked at 12.27 GiB. The final process used
`SLOPFAB_LAYER_VRAM_MIB=0` to stream decoder weights. The CUDA video
decoder estimated scratch space after weight allocation and processed
the 28 spatial tiles in groups of 17 and 11. Tile size, overlap, temporal
context and stitching were unchanged.

A separate decode of the native run's saved latents under the same 6/16
GiB limits used the default layer budget. It retained 16 decoder layers
and processed up to eight tiles at a time. The resulting Y4M and WAV
matched the native decode byte for byte.

#### SageAttention 2 under the 6 GiB budget

After enabling buffer reuse, the same 21-window recipe ran at 1344×768
with `--attention sage2`. Start with `--frames 22 --save-latents first.safetensors`.
Each extension uses `--continue-from` with the previous archive,
`--frames 17 --overlap-frames 5 --lock-overlap` and a new archive path.
The benchmark saved each joined archive before decode and decoded only
the last one. The final process streamed the decoder weights as above.

All 21 denoising profiles reported `attn.sage2`. Total process time was
537.93 s, compared with 669.40 s for the earlier Flash2 run. These are
single runs on different builds. CUDA peaked at 4.86 GiB in denoising and
5.74 GiB in decode. Device-wide NVML peaked at 6.99 GiB and the process
working set at 12.27 GiB. A separate 9,179-row continuation test reduced
the activation reserve from 2.440 to 2.194 GiB. Its video, audio and
latent hashes matched the pre-change 16 GiB Sage2 control.

The full 109,077-row request failed the 6 GiB preflight with all three
backends. Profiling through sequence preparation with a 16 GiB cap gave
the following sizes. The minimum weight footprint includes two transfer
slots with every main block streamed. The totals exclude existing device
usage, which was 1.56 GiB in the benchmark.

| Backend | Activation and safety reserve | Minimum weights and slots | Minimum combined |
| --- | ---: | ---: | ---: |
| Sage2 | 10.373 GiB | 2.059 GiB | 12.432 GiB |
| Sol | 8.673 GiB | 2.059 GiB | 10.732 GiB |
| Flash2 | 5.815 GiB | 2.059 GiB | 7.874 GiB |

#### Grouping Sage2 heads for the full 15-second sequence

The opt-in `h3_sage2_head_groups` benchmark runs all 56 heads over all
109,077 rows on an RTX 5090. It uses synthetic hidden states and the
checkpoint's first block for input RMSNorm, W4A8 Q/K/V projections and
per-head Q/K normalization. It omits timestep modulation, RoPE, the output
projection and the rest of the block.

The control allocates separate Q, K, V and output buffers. Each smaller
group projects just its own channels and writes the result over Q after
Sage2 packs its inputs. It copies each group to contiguous pinned RAM
and reassembles complete 7,168-channel rows on the GPU for the output
projection. That preserves the input to W4A8's row-wide quantization.
Staging takes 1.456 GiB of RAM. The test also keeps a separate host
reference for comparison.

Each timing is the median of three CUDA-event samples after one warm-up,
summed across all groups for one layer. The total is measured per pass
before taking the median. Buffer sizes count Q/K/V, separate output if
present and shared projection/Sage2 scratch. They exclude the input
hidden state, weights, normalization buffer and other generator allocations.

| Heads per group | Buffers (GiB) | QKV and norms (ms) | Sage2 (ms) | Store / reload (ms) | Total (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 56 | 8.011 | 83 | 602 | 0 / 0 | 686 |
| 28 | 3.277 | 85 | 590 | 34 / 45 | 754 |
| 14 | 1.639 | 116 | 584 | 33 / 44 | 778 |
| 8 | 0.936 | 146 | 587 | 33 / 44 | 810 |
| 7 | 0.819 | 161 | 579 | 34 / 44 | 819 |
| 4 | 0.468 | 226 | 595 | 33 / 46 | 899 |
| 2 | 0.234 | 380 | 627 | 34 / 47 | 1,087 |
| 1 | 0.117 | 709 | 652 | 35 / 50 | 1,446 |

Every reassembled BF16 attention output matched the full control bit for
bit (381 row-chunk checks). Under 6 GiB VRAM and 16 GiB RAM emulation,
14 heads was the largest group that fit this isolated test. All smaller
groups matched it (273 checks). Eight heads took 820 ms in that run.
Small groups repeatedly normalize, rotate and quantize the same input
rows. At eight heads, the native timing difference of 124 ms per layer
would add about 75 seconds over 50 layers and 12 steps if it held throughout.

**Estimated denoising budget.** The previous full-sequence profile used
1.563 GiB before loading. Fully streamed weights and two slots cost 2.059
GiB. Subtracting the 8.052 GiB workspace from the 10.373 GiB reserve leaves
2.321 GiB, including 1 GiB of safety headroom. These three amounts already
total 5.943 GiB. Keep the existing 2,048-row planner sizes and let Q also
hold the output for grouped attention. For a group with one BF16 tensor
of size Q, its estimated workspace is
`Q + max(2 × Q, 168 MiB) + 42 MiB + max(Sage2 scratch, 497 MiB)`.
The two maxima account for K/V sharing space with the feed-forward buffers
and for scratch shared with linear projections.

| Heads per group | With current fixed weights | If the text refiner is released |
| ---: | ---: | ---: |
| 14 | 7.62 GiB | 6.19 GiB |
| 8 | 7.09 GiB | 5.66 GiB |
| 7 | 7.02 GiB | 5.58 GiB |
| 4 | 6.78 GiB | 5.35 GiB |
| 1 | 6.66 GiB | 5.22 GiB |

The checkpoint contains 1,541,461,504 bytes of BF16 `token_refiner.*`
weights. Only `prepare_text` needs them and it synchronizes after caching
the refined text. The left column models the original fixed arena. The
right column estimates the effect of releasing the refiner. Eight heads is the largest
tested group projected to fit the W4A8 request.

To reproduce from the repository root in PowerShell, run the following
in a fresh process. Omit the checkpoint variable to isolate Sage2 with
deterministic synthetic Q/K/V. Set `SLOPFAB_DEBUG_VRAM_MIB=6144` and
`SLOPFAB_DEBUG_RAM_MIB=16384` before launching the executable for the
limited run.

```powershell
cmake --build build --config Release --target slopfab_kernel_tests
$env:SLOPFAB_RUN_BENCHMARKS = '1'
$env:SLOPFAB_TEST_CATEGORY = 'benchmark'
$env:SLOPFAB_TEST_FILTER = 'h3_sage2_head_groups'
$env:SLOPFAB_H3_W4A8_CHECKPOINT = 'weights/transformer/minimax_h3_fl2va_pruned-w4a8_convrot_pruned.safetensors'
build/Release/slopfab_kernel_tests.exe
```

#### Full-context FP8 generation with automatic head grouping

The RTX 5090 ran the same 15-second, 1344×768 airship request with
`fl2va_pruned_fp8_scaled.safetensors`, Sage2, seed 42 and 12 Euler steps.
Both runs processed all 109,077 packed rows together. The full-head
control used temporary refiner blocks before head grouping was enabled.
The low-memory run selected seven groups of eight heads automatically
and streamed all 50 main blocks through two slots.

| VRAM / RAM (GiB) | Heads per group | Workspace | CUDA denoising peak | CUDA video decode peak | Denoising | Wall time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Native (32 / 64) | 56 | 8.052 GiB | 30.358 GiB | 12.489 GiB | 634.14 s | 680.63 s |
| Emulated (6 / 16) | 8 | 1.096 GiB | 4.886 GiB | 5.708 GiB | 710.33 s | 758.78 s |

SHA-256 hashes matched for the latent archive, 362-frame Y4M and WAV.
The 6/16 run used 1.456 GiB of pinned output staging and ended with
8,820 MiB of pinned main-block weights. Its process working set peaked at
12.65 GiB and private commit at 14.77 GiB. NVML measured 7.15 GiB
device-wide including other allocations. The limits govern CUDA allocation
and planning on a larger card. Actual 6 GiB hardware remains untested.
These single runs include file output and exclude MP4 encoding.

An earlier grouped run produced different latents. On this GPU, cuBLAS
selected reduced-precision partial sums for narrower BF16 projections.
Disallowing reduced-precision reductions during grouped Q/K/V projection
matched the full-width FP8 control for both 2,048-row chunks and the
533-row tail. Other GEMM shapes and devices can still differ in rounding.

Separate checks through sequence preparation selected 56 heads for FP8
at 16/16 GiB and eight heads for FP8, INT8 ConvRot and W4A8 at 6/16 GiB.
Those checks stopped before the first denoising step.

#### SolAttention on the 6 GiB continuation

Sol uses less attention scratch than Sage2 on the long sequence. Both
keep full K/V and Q/output buffers, each pair occupying 2.913 GiB. On
the 9,179-row continuation the linear projections set the scratch size
for both backends. Both reserved 2.194 GiB for activations and headroom.

The same 22-frame starting archive, five-frame locked overlap, 17 new
frames, seed 42 and 12 updates ran once per setting on the RTX 5090
with 6/16 GiB emulation. The default Sol schedule used Flash2 for
the first ten updates and the first two layers of the final two updates.

| Attention setting | Sol calls out of 600 | Denoising | CUDA denoising peak |
| --- | ---: | ---: | ---: |
| `--attention sage2` | 0 | 18.53 s | 4.825 GiB |
| `--attention sol` | 96 | 28.10 s | 4.825 GiB |
| `--attention sol --sol-step-start 0 --sol-layer-start 0` | 600 | 48.43 s | 4.825 GiB |

#### Reference caching on the 6 GiB Sage2 continuations

The full text-to-video request has no reference rows to cache and still
failed preflight with `--reference-cache`. The five-frame overlap in each
continuation qualifies for [reference replay](reference_media.md#faster-sampling-with-large-h3-references).
We tested extensions 1, 10 and 20 twice each, keeping the previous archive
and seed fixed within each pair. The timings end after saving joined latents,
before decoding. Each cached window captured twice and replayed nine times.

| Mean per extension | Cache off | Cache on |
| --- | ---: | ---: |
| Denoising | 18.15 s | 16.78 s |
| Process time | 23.79 s | 22.38 s |
| Peak CUDA VRAM | 4.825 GiB | 4.837 GiB |
| Peak process working set | 12.25 GiB | 12.50 GiB |

The cache used 263–264 MiB of RAM. Both video and audio latents changed
in all three pairs. Extrapolating the 1.40 s mean saving to 20 extensions
suggests about 28 s saved, assuming similar timings throughout the chain.

### Budget controls

Automatic selection is enabled for the normal CUDA generator. Optional process
environment variables must be set before launching the application:

| Variable | Behavior |
| --- | --- |
| `SLOPFAB_LAYER_VRAM_MIB=0` | Use FIFO slots for the additional CUDA stacks. Positive values cap the retention budget per stack in MiB. H3 diffusion and the main Qwen text encoder keep their own residency controls. |
| `SLOPFAB_LAYER_RAM_MIB=0` | Skip layer read-ahead and bulk pinning. Positive values cap the RAM budget in MiB per stack. The OS can still cache ordinary reads. |
| `SLOPFAB_DIRECTSTORAGE=0` | Disable DirectStorage. Combine with a zero RAM cap to test chunked staging. |
| `SLOPFAB_PROFILE=1` | Report the transfer path and reserved slots. The `RAM prefetch` line shows planned layer count and bytes, cache type and overflow path. |
| `SLOPFAB_DIT_VRAM_GIB=22` | Plan for at most 22 GiB total device usage, including existing allocations. |
| `SLOPFAB_DIT_OFFLOAD_BLOCKS=12` | Stream the last 12 blocks, still checking the memory budget. |
| `SLOPFAB_DIT_OFFLOAD_BLOCKS=0` | Require fully resident weights; fail early if they exceed the budget. |

An `offload` log line reports the selected half-open block range, GPU weight
and adapter bytes (including transfer slots), initial pinned CPU bytes and working-memory
reserve. `SLOPFAB_PROFILE=1` also reports `offload.wait` in the step timeline.
If even the fully streamed plan cannot fit, reduce the sequence geometry or
raise the configured budget; streaming cannot remove activation memory.

Low-level C++ callers pass `TransformerLoadOptions` to `Transformer::load`,
including the intended `layout` and whether block caching will be enabled.
Set attention mode and chunk options before loading so the estimate matches
execution. Reload to replan residency for a different geometry. The low-level
default without a layout preserves resident loading. `offloaded_blocks()` and
`offloaded_host_bytes()` report the selected count and current pinned block bytes.
Lazy pinned copies start at zero and grow during the first pass. Full-tensor diagnostic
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
