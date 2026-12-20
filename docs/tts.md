# Drama 3 text to speech

Run `slopfab tts` to synthesize a mono, 44.1 kHz PCM16 WAV with
[Fish Audio Drama 3](https://huggingface.co/fishaudio/drama-3).

```powershell
slopfab tts --text "Hello there. The weather is beautiful today." --out hello.wav --seed 42
slopfab tts --backend vulkan --text-file scene.txt --out scene.wav
```

A single quoted argument also works. The default destination is `speech.wav`.
Use `--overwrite` to replace an existing file. Slopfab writes the completed WAV
to a temporary file before publishing it. Use `--agent` for JSON progress and
a result containing the output path, seed, frame count, duration and truncation flag.

## Local setup

Choose `--backend vulkan` or `--backend cuda`. The default, `--backend auto`,
prefers a visible CUDA device in a build with both backends. A Vulkan-only
build runs without CUDA. A dry run skips GPU probing and reports the preferred
compiled backend. Use `slopfab system capabilities` to see the compiled list
under `tts.backends`.

Vulkan runs the speech transformer, reference encoder and waveform decoder
on the GPU. It requires timeline semaphores, 256-thread compute groups and a
storage buffer range of at least 128 MiB. Longer clips and references can
require larger storage ranges. The kernels unpack BF16 and FP8 weights into
FP32 arithmetic and do not require native FP8 support. Hardware testing so
far covers an RTX 5090. Floating-point differences can change sampled speech,
especially at nonzero temperature.

The native CLI loads the consolidated
FP8 expert and BF16 dense export and its matching codec from a configured
weight directory or `./weights`. The two [converted checkpoints](https://huggingface.co/PedroMarinhoDev/Drama-3-ComfyUI/tree/main)
and Fish Audio's tokenizer use these local filenames.

| File | Override |
| --- | --- |
| `drama3_fp8experts_bf16.safetensors` | `--transformer FILE` |
| `drama3_codec.safetensors` | `--codec FILE` |
| `drama3_tokenizer.json` | `--tokenizer FILE` |

If you already have both checkpoints, download the [official tokenizer](https://huggingface.co/fishaudio/drama-3/blob/78e5ab79e49aa9a25abe8799eff2c4d73a1c3216/tokenizer.json)
once. This PowerShell example runs from a directory containing `weights`.

```powershell
Invoke-WebRequest -Uri "https://huggingface.co/fishaudio/drama-3/resolve/78e5ab79e49aa9a25abe8799eff2c4d73a1c3216/tokenizer.json" -OutFile weights/drama3_tokenizer.json
Get-FileHash weights/drama3_tokenizer.json -Algorithm SHA256
slopfab tts --text "Hello there." --dry-run
```

The tokenizer SHA-256 is `0e9b9db76b2f0389b04b6ef057a2ac3b89100b7e96f2dd7034d19580a09654d6`.
The dry run checks checkpoint headers and tokenizes the script without running
inference. No Python runtime, separate server or network access is needed for synthesis.
The CLI reads the consolidated weights directly. Original sharded and GGUF
checkpoints are unsupported. Review the [Fish Audio license](https://huggingface.co/fishaudio/drama-3/blob/main/LICENSE)
before using the model.

## Running with limited memory

The 35.9 GiB transformer file contains BF16 dense weights and FP8 experts.
The codec adds about 1.5 GiB. Keep both files on a fast local SSD.
Both backends plan weight streaming automatically. Leave room for the
display, driver and other applications. On Vulkan, use `--vram-mib` to lower
the transformer planning budget when sharing a GPU. The value includes
reserved headroom and cannot increase the physical heap. It is a planning
limit, so driver allocations and the separate codec stage can use additional
memory. Supplying this option with `auto` selects Vulkan in a dual build.

```powershell
slopfab tts --backend vulkan --vram-mib 6144 --text "Hello there." --seed 42 --max-frames 160 --out hello.wav
```

- The model reserves its attention and recurrent state before deciding how
  many layers fit. Shorter scripts, references and frame limits leave more
  space for weights. Lowering `--max-frames` can truncate long takes.
- Vulkan keeps dense weights in their checkpoint precision and streams
  overflow through a reusable buffer. It reads embedding rows on demand
  and caches up to 8 GiB of recently used expert weights. When a full
  pass cannot fit in the cache, it keeps just one eight-expert route.
- CUDA uses its shared dense loader. It overlaps resident uploads with
  inference, caches offloaded layers in bounded pinned RAM and alternates
  between two GPU transfer buffers. Overflow uses DirectStorage where
  available or staged file reads. Only the needed token and tower embedding
  rows are copied.
- Each of the 40 backbone layers routes to eight experts. Slopfab reads
  their FP8 projections directly into bounded staging buffers. It allocates
  24 MiB for one route and grows a GPU cache for recently used experts if
  space permits. The operating system can reclaim cached file data.
- The codec and speech network run in separate stages. The Vulkan codec
  loads only the active encoder or decoder weights. Both backends decode
  in windows with overlap to preserve causal history.

Small GPUs can require up to 960 MiB of expert reads per prompt row or
generated frame, plus dense layer transfers. File cache hits reduce physical
disk reads. Streaming preserves the original weight precision and sampling
settings, but generation can be considerably slower than real time.

For CUDA diagnostics, set `SLOPFAB_PROFILE=1` to print the layer plan. In the
final `--agent` result, `dense_device_bytes` and `expert_device_bytes` report
the dense layer and expert allocations only. They exclude the sequence state,
shared tables, driver and codec. `expert_cache_hits` and `expert_reads` count
individual routed experts. The CUDA controls `SLOPFAB_LAYER_VRAM_MIB` and
`SLOPFAB_LAYER_RAM_MIB` controls limit dense layer retention and host caching.

## Implementation and verification

The prompt format and sampler follow Fish Audio's
[Fish Omni implementation](https://github.com/fishaudio/fish-speech/tree/main/fish_speech/models/text2semantic/fish_omni).
The tensor layout follows the [Drama 3 consolidated export](https://github.com/PedroMarinhoDev/ComfyUI-Drama3).
For an offline end-to-end check, run
`python tests/test_tts_integration.py EXE WEIGHTS [WHISPER_MODEL] --backend vulkan`.
Use `--backend cuda` to test CUDA. The test generates a clip, reuses it
as a voice reference and optionally
checks both spoken sentences with a local Whisper model. Append
`--low-memory` to run with Slopfab's 6144 MiB VRAM and 16384 MiB RAM debug
ceilings. These exercise allocation planning on a larger machine. They do
not limit the operating system's file cache or simulate SSD throughput.

The build embeds pinned SPIR-V, so users do not need a shader compiler.
To regenerate the two Drama 3 shaders, run glslang 16.5.0 from the repository root.

```powershell
glslang -V --target-env vulkan1.1 src/drama3/model.comp -o src/drama3/model.comp.spv
glslang -V --target-env vulkan1.1 src/drama3/codec.comp -o src/drama3/codec.comp.spv
```

Update `src/drama3/shaders.sha256` with the SHA-256 digests of the two LF-normalized
sources followed by their binaries, in the order shown. The codec also uses
the existing tiled FP32 matrix multiplication shader from `src/demucs`.

## Scripts and voices

Use UTF-8 for scripts. Put speaker tags and cues where they should take effect.

```text
<|speaker:0|> Did you lock the front door?
<|speaker:1|> [laughs] Yes, I checked it twice!
```

An untagged script starts with speaker 0. You can use speaker indices 0 to 15.
To guide the voice, supply a clear WAV and the words spoken in that clip.
Only use recordings you have permission to use.

```powershell
slopfab tts --text "Please remember your umbrella." --reference hello.wav --reference-text "Hello there. The weather is beautiful today." --out reminder.wav
```

Repeat the reference and transcript pair for additional voices. Untagged
transcripts are assigned speaker numbers in input order starting at 0.
Each reference can be up to 30 seconds. Slopfab mixes and resamples it
automatically. Voice similarity and delivery can vary across seeds.

## Sampling and limits

- `--seed N` fixes the random seed. Omit it or use `-1` for a new seed.
- `--temperature`, `--top-k` and `--top-p` default to 1, 30 and 0.9.
- One invocation generates one take. The combined script, template and
  reference audio must fit in 8192 prompt rows. Use `--dry-run` to check the count.
- Generation stops at the model's end token or `--max-frames`. The default
  2048 frames allow about 95 seconds. Each frame spans 2048 samples.
  If a take is cut short, raise the ceiling up to 8192 or split the script.
  There is no automatic script chunking or streaming playback.
