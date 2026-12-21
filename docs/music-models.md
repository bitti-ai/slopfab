# Music generation

After rendering a song, use `slopfab audio master song.wav --template universal`
to create a separate 24-bit master. See [song mastering and manual editing](mastering.md)
for templates, EQ, dynamics, stereo width, true-peak limiting and loudness targets.

## WAV to ABC

Use `audio abc` to transcribe a song into an editable lead sheet. The command
prints ABC to stdout. Add `--out` to save a UTF-8 file and `--overwrite` to
replace an existing score.

```powershell
slopfab audio abc song.wav --out song.abc
slopfab audio generate --model ace_music_v1_flash --prompt "Acoustic folk instrumental" --abc-file song.abc --duration 30 --out folk.wav
slopfab audio generate --model yue2 --prompt "Jazz piano trio" --abc-file song.abc --duration 30 --out jazz.wav
```

The score guides composition. Set the desired output duration separately.
Use full planning (the default) for either composer. YuE2 also accepts
`--music-planning melody`. Choose either `--abc-file` or the inline `abc`
setting. To reuse a saved composition, run `audio render` with its archive.

### Weights

Slopfab looks in configured weight directories and then `./weights`. If you
already have `weights/sheetsage2_bf16.safetensors`, keep it as the encoder
and download the four [Refined heads](https://huggingface.co/anime-song/SheetSage2-Refined/tree/5e9c494941b8c0bb322d9f17f365a6f886d5e562/heads)
once with the Hugging Face CLI.

```powershell
hf download anime-song/SheetSage2-Refined heads/beat-v7u.safetensors heads/melody-m4.safetensors heads/multi-v2.safetensors heads/chord-detail-c3.safetensors --revision 5e9c494941b8c0bb322d9f17f365a6f886d5e562 --local-dir weights/SheetSage2-Refined
```

For a fresh install, include `sheetsage2/model.safetensors` in the same
download command to get the bundled encoder. To select a different location,
pass `--model FILE` for the encoder and `--heads DIRECTORY` for the folder
containing the four head files. Inference runs locally without Python or
network access. The [upstream project](https://github.com/anime-song/SheetSage2-Refined#license)
licenses its code under MIT and the weights under **CC BY-NC 4.0** for
noncommercial use.

### What the score contains

Slopfab mixes the WAV to mono at 24 kHz. Use `--backend auto` (default),
`cuda`, `vulkan` or `cpu` for the encoder and dense projections. Audio
preprocessing, recurrent state updates and notation run on the CPU.

Slopfab uses the Refined frame predictions for beat timing, melody, chord
quality and key. It estimates one key for the song, chooses chords on the
beat and quantizes one melody to sixteenth notes. The score can include
pickups, rests, ties and changes in time signature or tempo. Check pitches,
octaves and beat subdivisions before reuse, particularly for dense mixes
or short clips. This mode omits lyrics, section labels and individual
instrument parts. Use `audio transcribe` for words.

## Compose once and render to WAV

With `audio generate`, pass `--dump-latents` and omit `--out` to stop after
composition. This skips flow sampling and waveform decoding. Supply both
options to produce a WAV and a replayable archive in one run. Without
`--dump-latents`, the usual WAV output still applies.

These commands assume your checkpoints are in a configured weight directory.
Use `--transformer FILE` to specify the checkpoint for either command.

```powershell
slopfab audio generate --model ace_music_v1_flash --prompt "Warm folk pop, acoustic guitar and soft vocals" --lyrics "[Verse] Morning light across the sea" --duration 30 --seed 42 --dump-latents song.safetensors
slopfab audio render --composition song.safetensors --out ace.wav
slopfab audio render --composition song.safetensors --renderer yue2 --out yue.wav
slopfab audio render --composition song.safetensors --renderer yue2 --seed 123 --steps 16 --out variation.wav
```

`audio render` defaults to the original composer and saved seed. Use
`--renderer` or its alias `--model` to select another model. Supply only the
renderer weights. The archive provides the prompt, lyrics, planning data and
actual frame count at 25 Hz. Omit prompt and duration flags. `--seed -1`
randomizes the rendering noise. Flow settings use the renderer's defaults, so
repeat any custom `--steps` and `--music-settings` flow options to reproduce a
previous run. `--dry-run` shows the composer, renderer and duration.
Use `--dump-latents` on render to save a new archive alongside the WAV.

| Composer | Available renderers | Archive content |
| --- | --- | --- |
| ACE Music v1 Flash | ACE or YuE2 | Music codes, ACE metadata plan and ABC score |
| YuE2 | YuE2 or ACE (experimental) | Music codes and original ABC token IDs |
| MiniMax Music3 | MiniMax Music3 | Hidden states, about 3.1 MiB per second |

ACE and YuE2 can each compose and render on CUDA or portable Vulkan. The
archive is portable between backends. Select the backend separately for
each command. This example composes with YuE2 and renders with ACE on Vulkan.

```powershell
$vk = @("--inference-backend", "vulkan", "--vulkan-arithmetic", "portable")
slopfab audio generate @vk --model yue2 --prompt "Warm instrumental piano" --music-duration 10 --dump-latents piano.safetensors
slopfab audio render @vk --composition piano.safetensors --renderer ace_music_v1_flash --out piano.wav
```

The same flags work in the other direction. Fresh compositions can differ
between backends at the same seed. Reusing an archive fixes the music codes.

ACE and YuE2 use the same range of music codes. Slopfab converts the
vocabulary offset and reruns the chosen renderer's conditioning, flow and
decoder. YuE2 renders ACE codes with planning off. In the other direction,
ACE uses the saved caption and its defaults for unavailable musical metadata.
The two renderers can interpret a composition differently. MiniMax needs the
text encoder to compose and the flow transformer and audio VAE to render.

Archives include the prompt and lyrics in readable metadata. Older diagnostic
dumps lack these inputs and cannot be replayed. A composition-only archive has
no diffusion latents. A full dump includes those tensors for inspection.
ACE and YuE2 edits also use them to preserve the opening.

### DLL and C API 1.56

Set up a request with the usual model paths, prompt, music settings and seed.
For Vulkan, set these options on both the composition request and any render
request that should run on Vulkan.

```c
slopfab_request_set_inference_backend(request, SLOPFAB_INFERENCE_VULKAN);
slopfab_request_set_vulkan_arithmetic(request, SLOPFAB_VULKAN_ARITHMETIC_PORTABLE);
```

Call the following before `slopfab_generation_start` to compose only.

```c
slopfab_request_set_music_dump(request, "song.safetensors", 1);
```

Wait for success. This mode returns no samples. Pass `0` instead of `1` to
save the archive and receive audio. An empty path with `0` disables the dump.

For replay, create a fresh request and select the renderer checkpoint. The
composition setter reads and validates the archive immediately. The request
keeps a snapshot, so the file can be closed or moved before inference.

```c
slopfab_request_set_model_path(render, SLOPFAB_MODEL_TRANSFORMER, yue_checkpoint);
slopfab_request_set_music_composition(render, "song.safetensors");
slopfab_generation_start(render, NULL, NULL, &generation);
if (slopfab_generation_wait(generation, -1) == SLOPFAB_OK)
    slopfab_generation_save_wav(generation, "yue.wav");
```

Check each return code in production. `slopfab_generation_output` also exposes
the samples in memory. Save the WAV before releasing samples or destroying
the generation. Both DLL file outputs replace existing files. Clear the
composition input with an empty path to resume normal generation.

## ACE Music v1 Flash

Use the single-file INT8 ConvRot bundle on CUDA or portable Vulkan. It includes
the language model, both text encoders, tokenizers, flow transformer and
spectral decoder. The CLI and DLL run locally without Python. No additional
weights are needed.

From the repository root on Windows, generate a song or an instrumental with
the supplied checkpoint.

```powershell
$ace = "weights/ace_music_v1_flash_int8_convrot.safetensors"
build/Release/slopfab.exe audio generate --transformer $ace --prompt "Acoustic folk pop with a clear female lead, gentle guitar and light percussion" --lyrics "[Verse] By the window in the morning I can see the river shine" --music-duration 30 --seed 147 --out folk.wav
build/Release/slopfab.exe audio generate --transformer $ace --prompt "Instrumental jazz trio with bright piano, walking bass and brushed snare" --music-planning off --music-duration 12 --seed 42 --out trio.wav
```

If `weight_paths` includes the bundle directory, use `--model ace_music_v1_flash`
in place of `--transformer $ace`. Discovery searches each configured root and
its `transformer` subdirectory. With the DLL, set `SLOPFAB_MODEL_TRANSFORMER`
to the file and select `ace_music_v1_flash` or leave the family empty. Use
`slopfab_request_set_music_settings` for the same JSON controls as the CLI.

- Put musical style and vocal delivery in `--prompt`. Put sung lines and section
  labels in `--lyrics`. Empty or section-only lyrics request an instrumental.
- The language model generates metadata, then music codes. Full planning
  (the default) also generates an ABC score. `--music-planning off` skips that
  score. To provide a score, use `--abc-file FILE` or the `abc` string in
  `--music-settings` with full planning. `abc_max_tokens` sets the generated score budget (32 to 4096).
- The music code sampler accepts `temperature` (1), `top_p` (0.95), `top_k`
  (0 selects 100) and `repetition_penalty` (1.2). Temperature zero chooses
  the highest scoring music code. The metadata and score stages use their own
  sampling settings. The native seed sequence differs from PyTorch.
- Duration defaults to 30 seconds, up to 300. The CLI rounds the ceiling up
  to a 25 Hz frame boundary. The model may stop earlier. Each code yields
  1920 stereo frames at 48 kHz. `--steps` defaults to 16 midpoint intervals
  with two flow evaluations each. The decoder uses overlapping 128-code chunks.
- Conditioning progress counts metadata, score and music tokens. Its budget
  shrinks as each stage finishes. Denoising progress counts midpoint intervals.
  With `--out`, `--dump-latents FILE` saves `audio_latents` shaped `[frames,128]`, raw
  `semantic_tokens` and the generated plan and score in `ace.plan` and
  `ace.abc` metadata.
- Reference audio, continuation, melody-only planning, alternate
  samplers and guidance overrides are unsupported. The tested checkpoint is
  the ComfyUI bundle. Separate upstream model directories are unsupported.

### Retake an ACE Music ending

Save an archive alongside the first WAV. Then pick a point in the song and
give the new take a separate output name. As in the
[ACE Music retake workflow](https://github.com/ACE-Music/ACE-Music-V1-Flash/blob/main/docs/CLI.md),
the model keeps the opening and writes a new ending with a fresh seed.

```powershell
$ace = "weights/ace_music_v1_flash_int8_convrot.safetensors"
slopfab audio generate --transformer $ace --prompt "Warm acoustic piano trio, brushed drums, gentle bass" --duration 30 --seed 42 --out song.wav --dump-latents song.safetensors
slopfab audio retake --transformer $ace --composition song.safetensors --at 12 --seed 43 --out take2.wav --dump-latents take2.safetensors
```

- Use the slopfab ACE composition archive as input. A WAV alone lacks the
  plan and music codes. The saved caption, lyrics, score and duration ceiling
  carry over. Omit `--seed` for a random take.
- `--at` is in seconds and rounds down to an even 25 Hz frame. For example,
  `--at 5` keeps 124 frames (4.96 seconds). Use `--dry-run` to check the cut.
  The cut must be within the saved audio and leave room for new codes.
  Zero regenerates all codes. The model may end the song early.
- ACE locks the opening latents, restores the decoded samples before the cut
  and crossfades after it for up to 10.24 seconds. Use the same backend and
  checkpoint for sample-identical decoding. A full retake dump stores the
  source samples through the fade so you can replay or retake it independently.
  Repeat custom `--steps` on replay.
- For a composition-only source, ACE first renders the original codes using
  the archived seed and the chosen flow steps. If you request only
  `--dump-latents` on the retake, it saves the new composition without running
  flow or decoding. This keeps the opening codes only. Supply both `--out`
  and `--dump-latents` to preserve the audio edit for replay.

With the C API, load the ACE checkpoint and composition as for replay, then
set the cut before starting generation. Use a fresh request or replace the
settings with `{}` to return to ordinary replay.

```c
slopfab_request_set_music_composition(request, "song.safetensors");
slopfab_request_set_music_settings(request, "{\"retake_at\":12}");
slopfab_request_set_seed(request, 43);
slopfab_request_set_music_dump(request, "take2.safetensors", 0);
```

Run `python tools/music_generation_smoke.py --library build/Release/slopfab.dll --family retake --steps 2`
to check the audio prefix, changed ending and independent replay with local
weights. Add `--backend vulkan` to check Vulkan.

### ACE conditioning performance

On CUDA, before the first token, ACE parses the vocabulary while uploading the tied
embedding table, initial state and language model layers. The first run also
initializes CUDA kernels.
The language model then generates one token at a time. Each token depends on
the previous sample, so GPU utilization can vary throughout conditioning.
The smoke tool reports `seconds_to_first_token` from the start of conditioning
and `seconds_conditioning` for the whole stage.

When the prepared language model fits in VRAM, ACE records the recurrent layers
as eight CUDA graphs per generation phase. The attention layers still use the
live prefix length. Offloaded layers keep the ordinary execution path. Set
`SLOPFAB_PROFILE=1` to see whether capture succeeded or
`SLOPFAB_ACE_NO_GRAPHS=1` to compare with replay disabled. The prompt and
lyric encoders stream once. Waveform decoding reuses temporary buffers across
channels and chunks when at least 4 GiB is free at decoder startup.

ACE knows the language model's layer order in advance. It visits layers 0
through 15, then 8 through 23. When the stack fits in VRAM, a background
worker uploads each layer once and makes it available as soon as its transfer
finishes. Inference waits only for the layer it needs. With offloading, ACE
passes the exact next layer to the two-slot scheduler, including the jump
from 15 back to 8. Other models can still use the online layer predictor.

Once the metadata plan is ready, the CPU tokenizes the renderer's prompt and
lyrics while the language model generates the score and music codes. A
composition-only request skips this work. After releasing the language model,
ACE can load flow weights during text encoding and later load decoder weights
while splitting the first stereo chunk. Early reservations are skipped when
the memory budget cannot accommodate the stack and its prepared weights.

The initial CUDA graph and decoder changes on an RTX 5090 under Windows averaged
the following times. Both builds used the INT8 ConvRot bundle, the prompt
`Warm instrumental piano trio with brushed drums and acoustic bass`, seed 42,
30 seconds, full planning and 16 midpoint steps. The WAV and composition
archive, including the latents, matched byte for byte across all four runs.

| Measurement | Before | After |
| --- | ---: | ---: |
| Conditioning | 16.13 s | 12.33 s |
| Waveform decoding | 3.98 s | 2.73 s |
| CLI wall time | 22.96 s | 17.20 s |

In a separate comparison of background loading against the preceding build
with CUDA graphs, the same 30-second CLI job averaged 17.01 s before and
16.56 s after, with two runs per build in opposite orders. All four WAVs
and archives matched. In the DLL smoke test with a 0.2-second clip, planning
off and two steps, time to the first token averaged 0.53 s before and 0.36 s
after across three warm runs per build. The first run in each process took
1.07 s and 0.87 s respectively to reach that token.

To compare token scores with and without graph replay on the local bundle,
run the checkpoint test from the repository root.

```powershell
$env:SLOPFAB_ACE_CHECKPOINT = (Resolve-Path $ace).Path
$env:SLOPFAB_TEST_CATEGORY = "checkpoint"
$env:SLOPFAB_TEST_FILTER = "ace_music_recurrent"
build/Release/slopfab_kernel_tests.exe
Remove-Item Env:SLOPFAB_TEST_CATEGORY, Env:SLOPFAB_TEST_FILTER, Env:SLOPFAB_ACE_CHECKPOINT
```

For development, check the DLL with local weights and compare the CUDA stages
against PyTorch. The reference tool requires a local checkout of
[ACE Music v1 Flash](https://github.com/ACE-Music/ACE-Music-V1-Flash), PyTorch,
safetensors and the `slopfab_musicprobe` target.

```powershell
python tools/music_generation_smoke.py --library build/Release/slopfab.dll --family ace_music_v1_flash --duration .2 --steps 2 --cancel-stages
python tools/ace_music_reference.py --model $ace --probe build/Release/slopfab_musicprobe.exe --source ref/ace --out build/ace-ref
```

## YuE2 and MiniMax Music3

Native CUDA and Vulkan music generation is available in the CLI and C API 1.38. YuE2 supports lyric and style conditioning with optional ABC planning. MiniMax Music3 supports caption and lyric conditioning with autoregressive acoustic codes, flow synthesis and overlapping audio windows. Both return stereo audio without a Python runtime or an online service.

## Checkpoints

The supplied single-file Comfy INT8 ConvRot checkpoints are supported directly:

```text
weights/yue2_3b_int8_convrot.safetensors
weights/minimax_music3_dit_int8_convrot.safetensors
weights/minimax_music3_dav.safetensors
weights/text_encoder/minimax_music3_text_encoder_pruned_int8_convrot.safetensors
```

YuE2 contains its tokenizer, autoregressive and flow transformers, and audio decoder in one bundle. MiniMax requires all three files. The pruned MiniMax language model was downloaded to Downloads, verified against SHA256 `010b7416d2336a08c711bc22ee65849c9623069ddb7d89bec011a75699e52014`, and moved to the text encoder folder.

The CLI discovers these files under configured weight roots and their `transformer/`, `text_encoder/` and `vae/` subdirectories. Explicit paths use `--transformer`, `--text-encoder` and `--audio-vae`. The family can also be inferred from an explicit transformer. Raw Hugging Face sharded directories and unfused Diffusers layouts are not supported checkpoint inputs. The music implementation does not download weights at runtime.

## Generate audio

From the repository root on Windows:

```powershell
build/Release/slopfab.exe audio generate --model yue2 --prompt "Warm piano ballad with a gentle female vocal" --lyrics "[verse] Morning light across the sea" --music-duration 30 --seed 42 --out yue2.wav
build/Release/slopfab.exe audio generate --model yue2 --prompt "Gentle instrumental piano and strings" --music-planning off --music-duration 8 --seed 42 --out piano.wav
build/Release/slopfab.exe audio generate --model minimax_music3 --prompt "Warm piano ballad with a gentle female vocal" --lyrics "[verse] Morning light across the sea" --music-duration 30 --seed 42 --out music3.wav
```

For Vulkan, add `--inference-backend vulkan --vulkan-arithmetic portable` to either model's command:

```powershell
build/Release/slopfab.exe audio generate --model yue2 --inference-backend vulkan --vulkan-arithmetic portable --prompt "Gentle instrumental piano and strings" --music-planning off --music-duration 8 --seed 42 --out yue-vulkan.wav
build/Release/slopfab.exe audio generate --model minimax_music3 --inference-backend vulkan --vulkan-arithmetic portable --prompt "Gentle instrumental piano with warm strings" --music-duration 12 --seed 42 --out music3-vulkan.wav
```

Vulkan executes every neural stage, including autoregressive generation, flow synthesis and waveform decoding. It does not call CUDA. Builds with `-DSLOPFAB_ENABLE_CUDA=OFF` support all three music models. Vulkan music requires portable arithmetic; exact arithmetic is rejected because cross-backend bit parity is not guaranteed. Music selects fixed attention kernels internally, so leave `--attention` unset.

`--prompt` is the style/caption, and `--lyrics` supplies lyrics. Duration defaults to 30 seconds, accepts `(0,300]`, and limits generated acoustic frames: the model may emit EOS earlier. It is rounded up to acoustic frames at 25 Hz. YuE2 returns native 48 kHz audio; the supplied MiniMax DAV returns native 44.1 kHz audio. Codec framing and window crops can make the final WAV duration differ slightly from the requested limit. MiniMax's model card describes a 32 kHz service output; slopfab preserves this checkpoint's 44.1 kHz decoder output without resampling.

`--steps` controls flow integration, independently of the autoregressive frame budget. Defaults are 32 midpoint steps for YuE2 and 30 Euler steps per MiniMax window. MiniMax uses windows of up to 200 acoustic frames, advances by 100 frames, carries the preceding latent context and crops decoded overlaps. Long requests therefore involve multiple flow windows.

### Extend or retake a YuE2 song

Save a YuE2 composition with `--dump-latents`. Use `audio extend` to keep
the whole song and add music at the end. **Duration is the total ceiling**
including the original song. To add up to 15 seconds to a 30-second song,
request 45 seconds. The ceiling must exceed the saved code length and can
be at most 300 seconds. The model can stop early.

```powershell
$yue = "weights/yue2_3b_int8_convrot.safetensors"
slopfab audio generate --transformer $yue --prompt "Warm acoustic piano trio, gentle bass" --duration 30 --seed 42 --out song.wav --dump-latents song.safetensors
slopfab audio extend --transformer $yue --composition song.safetensors --duration 45 --seed 43 --out longer.wav --dump-latents longer.safetensors
slopfab audio retake --transformer $yue --composition longer.safetensors --at 24 --seed 44 --out alternate.wav
```

Use `audio retake --at SECONDS` to replace an ending. YuE2 rounds the cut
down to a 40 ms frame and crossfades after the cut. The saved duration
ceiling applies unless you pass `--duration`. Use `--dry-run` to check the
cut and ceiling. Both commands keep the prompt, lyrics, planning mode and
ABC tokens. They choose a random seed unless you supply one.

- Use a slopfab YuE2 archive. A WAV alone lacks the music codes.
  For a codes-only source, the renderer reconstructs the original audio with
  the saved seed and current flow settings. YuE2 trims 64 samples per
  channel at the end, so the WAV is slightly shorter than the code length.
- For repeatable results use the same checkpoint, backend, steps and
  `flow_sampler`. Both midpoint and DPM++ 2M support edits. A full edit
  archive can be replayed with `audio render` or used as the next input.
  With only `--dump-latents` and no `--out`, the command preserves the codes
  and skips audio rendering. Include both options to save the audio splice.
- In the C API, load the YuE2 checkpoint and call
  `slopfab_request_set_music_composition` as for replay. Pass
  `{"extend_to":45}`, `{"retake_at":24}` or both fields together to
  `slopfab_request_set_music_settings`. Replace the settings with `{}`
  for ordinary replay.

Run `python tools/music_generation_smoke.py --library build/Release/slopfab.dll --family extend --steps 2`
to check YuE2 retake, extension and independent replay with local weights.
Add `--backend vulkan --flow-sampler dpmpp_2m` to exercise the other backend and solver.

### Faster YuE2 flow (experimental)

Use six steps with DPM++ 2M on either CUDA or Vulkan:

```sh
slopfab audio generate --model yue2 --prompt "Warm piano ballad" --music-settings '{"flow_sampler":"dpmpp_2m"}' --steps 6 --music-duration 30 --seed 42 --out yue-fast.wav
```

This performs six flow predictions per chunk, versus 64 for the default 32-step
midpoint solver. Six midpoint steps are also available with just `--steps 6`.
The default remains 32 midpoint steps; selecting `flow_sampler` alone does not
change the step count. Use `"flow_sampler":"midpoint"` and `--steps 32` for a
baseline with the same prompt, lyrics, planning, duration and seed.

The new solver follows [ComfyUI's DPM++ 2M update](https://github.com/Comfy-Org/ComfyUI/blob/master/comfy/k_diffusion/sampling.py),
converting YuE2 velocity to denoised predictions as `x - sigma * velocity`.
It retains slopfab's uniform flow times from 1 to 0, integrates in FP32, and
resets prediction history at each chunk. Network operations and decoder inputs
remain BF16. The existing midpoint implementation is unchanged; it is not a
bit-for-bit implementation of ComfyUI's `dpm_2` sampler.

The prediction-count reduction is about 10.7x. Wall-clock gains depend on hardware,
chunk preparation and other stages; ABC planning, semantic token generation and
waveform decoding still take their usual time. The reported 16x ComfyUI speedup
and unchanged perceived quality are not guarantees for slopfab. Compare audio
before choosing this as an application default.

The same setting works through the existing C API, without new C ABI functions:

```c
slopfab_request_set_music_settings(request, "{\"flow_sampler\":\"dpmpp_2m\"}");
slopfab_request_set_steps(request, 6);
```

Include lyrics and other music options in that JSON when needed: the setter
replaces the complete music settings object. `--dry-run` reports the selected
solver and predictions per chunk. C API plan evaluation counts reflect the
solver; runtime denoising progress still counts completed iterations across
all actual chunks.

CPU regression trajectories are checked against ComfyUI's actual sampler in
float64/float32. Regenerate them with
`python tools/yue_sampler_reference.py --source PATH_TO_COMFYUI` (development
PyTorch required). These numerical checks do not measure perceptual audio quality.

## Music controls

`--music-settings` accepts a JSON object. Individual `--lyrics`, `--music-duration` and `--music-planning` options are also available. For multiline lyrics or externally supplied ABC, JSON avoids shell newline escaping.

| Setting | Default and meaning |
| --- | --- |
| `lyrics` | Empty string; lyric text with optional section tags |
| `duration` | 30 seconds; positive, at most 300 |
| `planning` | YuE2 `full`, `melody` or `off`; full includes chords in ABC |
| `abc` | YuE2 external ABC; requires full or melody planning and bypasses ABC generation |
| `abc_max_tokens` | YuE2 planning budget, 4096; range 32–4096 |
| `temperature` | YuE2 1; zero selects greedy sampling |
| `top_p` | YuE2 0.95; positive, at most 1 |
| `top_k` | Zero selects YuE2 100 or MiniMax 50; MiniMax maximum 1024 |
| `repetition_penalty` | YuE2 1.2; at least 1 |
| `semantic_guidance` | Zero selects YuE2 1 for ABC planning, 1.01 with planning off, or MiniMax 1.5; explicit values must be at least 1 |
| `flow_guidance` | MiniMax only; zero selects 1.7; 1 disables the conditional/unconditional difference |
| `flow_sampler` | `default`; YuE2 also accepts `midpoint` or `dpmpp_2m`; MiniMax requires `default` and uses Euler |

MiniMax uses top-k sampling and rejects nondefault YuE2-only controls. Unknown JSON keys and invalid ranges are rejected. Seeded generation is reproducible on the same native backend; seeds are not equivalent to PyTorch RNG seeds. User text is tokenized as ordinary text so literal special-token spellings cannot inject protocol controls. YuE2 includes NFC normalization and the checkpoint's whole-token merge behavior.

## DLL integration

Use `dist/windows/slopfab.dll` with the matching `capi.h`. The existing C ABI remains compatible.

1. Set `SLOPFAB_MODEL_TRANSFORMER` to the YuE2 bundle or MiniMax flow checkpoint with `slopfab_request_set_model_path`. MiniMax additionally needs `SLOPFAB_MODEL_TEXT_ENCODER` and `SLOPFAB_MODEL_AUDIO_VAE`.
2. Set family `yue2` or `minimax_music3`, or leave it empty for checkpoint detection. Unlike the CLI, the C API requires explicit model paths.
3. Set the caption with `slopfab_request_set_prompt` and music controls with `slopfab_request_set_music_settings(request, json)`. The JSON setter replaces all music settings; a rejected call leaves the previous settings intact.
4. Select CUDA or select `SLOPFAB_INFERENCE_VULKAN` with `slopfab_request_set_inference_backend`. For Vulkan, also call `slopfab_request_set_vulkan_arithmetic(request, SLOPFAB_VULKAN_ARITHMETIC_PORTABLE)`. Leave attention unset or explicitly select `flash2`; music resolves this default even in Vulkan-only builds. Music chooses its own kernels internally, including FP32 softmax/PV for the MiniMax flow transformer.
5. Start and wait using the existing generation API. Read the existing output structure: video is empty, audio is interleaved stereo float data, and `audio_sample_rate` reports the native rate. Copy audio before destroying the generation handle.

Progress and cancellation are checked between transformer blocks and pipeline stages. Model memory is released between MiniMax AR, flow and decoding stages. The layer planner budgets for both the original resident stack and any expanded weights it caches. Real generation was tested on an RTX 5090 with 32 GB VRAM. Smaller GPUs have not been characterized.

YuE2 reports `TRANSFORMER_LOAD` before loading its bundle. During `CONDITIONING`,
`step` is the zero-based index of the last completed ABC or semantic token, with
`-1` before the first token. `total_steps` is the combined token budget and shrinks
if generation ends early at EOS. During `DENOISING`, the same fields count completed
flow iterations across all chunks, without resetting between chunks. Each midpoint
iteration includes two model predictions; DPM++ 2M includes one. Use the callback's `total_steps`, rather
than the plan's model-evaluation estimate, for the progress denominator.

MiniMax Music3 follows the same convention. It reports `TRANSFORMER_LOAD` before
loading its autoregressive model, then counts completed acoustic frames during
`CONDITIONING`, excluding the initial priming prediction. The frame budget shrinks
if EOS arrives early. `DENOISING` counts completed Euler iterations across all
overlapping windows, with a total based on the actual generated frame count.

For conditioning or denoising in either model, display `100.0 * (step + 1) / total_steps` when
`total_steps > 0`. This is progress within the current phase. Block heartbeats can
repeat the same values while work is in flight; they preserve responsive
cancellation and do not represent additional completed steps. Existing callback
structures and function signatures are unchanged.

## CUDA performance

### YuE2 and MiniMax Music3 startup

Both models start uploading autoregressive layers during CPU tokenization.
Inference can use each layer as soon as its transfer completes. YuE2 repairs
the embedded tokenizer's split pattern without rebuilding the vocabulary
JSON and stages flow weights during its final prompt and code pass. For a
saved composition it allocates the autoregressive cache first. MiniMax starts
loading the depth decoder during the second prompt pass and stages flow
weights while preparing acoustic conditioning. Both start loading audio
decoder blocks while preparing the first tile.

The background uploader requires a fully resident stack. When only the INT8
stack fits, it can reuse the original weights and their descriptors without
keeping a second BF16 copy. Offloaded stacks use the known next layer with
the existing two-slot scheduler. Set `SLOPFAB_PROFILE=1` to see which stacks
use background uploads.

On Windows with an RTX 5090 and INT8 ConvRot checkpoints, the following are
mean seconds across four warm runs per build, alternating build order across
two pairs of processes. The C API smoke test used `Warm instrumental piano`,
seed 42, one second of audio, four flow steps and YuE2 planning off. First
output measures from the starting callback through the first completed YuE2
token or MiniMax acoustic frame. Total includes decoding. The raw audio
matched byte for byte. The short clips emphasize startup costs.

| Model | First output before | First output after | Total before | Total after |
| --- | ---: | ---: | ---: | ---: |
| YuE2 | 0.781 | 0.340 | 2.084 | 1.583 |
| MiniMax Music3 | 1.256 | 1.114 | 3.818 | 3.416 |

Run the following twice per build in opposite order, keeping the last two
records for each model per process. Compare `seconds_start_to_first_output`
and `seconds_total` in the timing files.

```powershell
python tools/music_generation_smoke.py --library build/Release/slopfab.dll --duration 1 --steps 4 --repeats 3 --timings-json timings.json
```

### Attention and temporary buffers

CUDA music reuses temporary activation and attention buffers within each autoregressive stage and flow window/chunk. Buffers are scoped to a generation stage, use the runtime's default stream, and are released before the next stage; checkpoint weights keep their existing lifetime. MiniMax also collects each frame's eight hidden vectors on the GPU before a single download. Single-token attention batches query heads across the KV heads, reducing MiniMax's per-layer attention submissions from 96 to 9 and YuE2's from 48 to 5. Prefill and FP32 flow attention retain their existing kernels.

Batched GEMMs retain BF16 inputs/probabilities and FP32 accumulation but can reorder sums. Generated audio can therefore differ from older builds with the same seed. Repeatability within a build remains tested. Synthetic attention checks compare both the previous per-head path and an independent CPU reference, including partially filled KV caches.

Measured on an RTX 5090 under Windows on 2026-10-26, using the supplied INT8 ConvRot checkpoints, caption `Warm instrumental piano`, seed 42, and two serial C API generations per build. Values are mean seconds, including model preparation in the reported stages. MiniMax uses a 12-second ceiling and 30 steps per overlapping window; YuE2 uses an 8-second ceiling, 32 steps and planning off.

| Model / stage | Before | After | Speedup |
| --- | ---: | ---: | ---: |
| MiniMax conditioning | 39.34 | 18.80 | 2.09x |
| MiniMax flow | 49.66 | 29.27 | 1.70x |
| MiniMax total | 90.23 | 49.31 | 1.83x |
| YuE2 conditioning | 9.36 | 4.43 | 2.11x |
| YuE2 flow | 6.73 | 2.80 | 2.40x |
| YuE2 total | 17.27 | 8.40 | 2.06x |

Both builds produced 529408 stereo frames for MiniMax and 383936 for YuE2. Repeated runs of the optimized build produced byte-identical audio. Buffer pooling alone also preserved MiniMax's previous audio exactly; batched attention changes rounding as described above. Benchmark JSON, raw audio and logs are retained locally under `build/music-perf/`.

Validation passed 69 CUDA runtime checks, the unit/music CLI/C API/embedded-tokenizer suites, an 8-second YuE2 run with full planning capped at 128 ABC tokens and all 32 flow steps, and cancellation within both conditioning and flow followed by successful recovery. MiniMax's shared hidden-vector collection also passed repeated Vulkan audio and active-cancellation checks.

To measure each stage with local checkpoints, the smoke harness accepts longer durations, flow steps and optional YuE2 planning. It reports per-run timing JSON while checking finite audio, same-seed repeatability and cancellation:

```powershell
python tools/music_generation_smoke.py --library build/Release/slopfab.dll --family minimax_music3 --duration 12 --steps 30 --timings-json build/music-perf/minimax.json
python tools/music_generation_smoke.py --library build/Release/slopfab.dll --family yue2 --duration 8 --steps 32 --timings-json build/music-perf/yue.json
python tools/music_generation_smoke.py --library build/Release/slopfab.dll --family yue2 --duration 8 --steps 6 --flow-sampler dpmpp_2m --timings-json build/music-perf/yue-fast.json
python tools/music_generation_smoke.py --library build/Release/slopfab.dll --cancel-stages
```

The harness defaults to YuE2 planning off; add `--planning full --abc-max-tokens 128` for a bounded planning test. `--cancel-stages` additionally cancels after several transformer blocks in conditioning and flow, then verifies that a fresh generation succeeds. Compare timings with no competing GPU jobs and account for the first run's initialization costs.

## Limits and diagnostics

Music requires CUDA or a Vulkan device with 16-bit storage, shader int64, timeline semaphores, 256-thread workgroups and the required FP32 arithmetic features. Cooperative BF16 matrix multiplication is used when supported; other devices use the portable scalar GEMM path. Hardware validation so far covers an RTX 5090, not AMD or Intel GPUs. Refmods, LoRA, reference audio, video/image controls, H3 sampling schedules/caches, precomputed prompt embeddings, upscaling and continuation/bridge controls are unsupported. MiniMax text is limited to 5000 tokens and the combined AR context to 10240 tokens. YuE2 uses its 24576-token context with flow chunking.

With WAV output, `--dump-latents` also saves FP32 values of the BF16 flow result. YuE2 `audio_latents` has shape `[acoustic_frames,64]` and `semantic_tokens` records YuE2 vocabulary IDs. MiniMax saves `audio_chunk_0`, `audio_chunk_1`, etc., each `[flow_latent_frames,128]`. MiniMax latent frame counts are `floor(acoustic_frames * 441 / 128)` per window.

## Validation

Portable music and C API tests cover settings, rejected controls, audio geometry, step counts and overlapping windows. Development tools exercise local checkpoints:

```powershell
python tools/music_generation_smoke.py --library dist/windows/slopfab.dll
python tools/music_generation_smoke.py --library dist/windows/slopfab.dll --backend vulkan --repeats 5
```

The Windows release passed all nine selected unit, C API, tokenizer, shader-control and CLI regression suites, including music CLI defaults. Both models passed DLL audio delivery, same-seed byte-for-byte repeatability and cancellation checks. Real CLI runs include YuE2 full ABC planning with 32 flow steps and an 8-second frame budget, and MiniMax with a 12-second frame budget, two overlapping windows and 30 flow steps per window. Example WAVs and logs are under `build/music-support/`.

`tools/yue_reference.py`, `tools/yue_tokenizer_reference.py` and `tools/minimax_music_reference.py` provide independent PyTorch equation, tokenizer and upstream codec comparisons using `slopfab_musicprobe`. They require development dependencies and upstream decoder source paths; production inference does not.

CUDA relative RMS errors against independent reference implementations on fixed fixtures:

| Stage | YuE2 | MiniMax Music3 |
| --- | --- | --- |
| Global autoregressive transformer | 0.414% | 1.171% |
| Local codebook transformer | Not applicable | 1.082% |
| Acoustic conditioning projection | Not applicable | Exact for equivalent GEMM convolution |
| Flow transformer, single prediction | 1.294% | See full-window validation below |
| Waveform decoder | 0.000333% | 0.000202% |

Convolution comparisons use equivalent GEMM equations; cuDNN may accumulate products in a different order. These checks validate implementation arithmetic and are not perceptual music-quality benchmarks.

### MiniMax positional precision correction

The initial `music3-piano.wav` contained garbled audio. The original BF16 rotary phase calculation merged adjacent positions beyond 256, corrupting full music windows. The earlier short synthetic fixtures did not cross that precision boundary. Rotary phases and Fourier timestep features now evaluate in FP32 before narrowing their sine/cosine outputs. Transformer matrix operations remain BF16.

The corrected 12-second sample is `build/music-support/music3-piano-fixed.wav`. The original filename also receives the corrected audio; `music3-piano-before-fix.wav` preserves the faulty sample for comparison. The replacement uses the same caption, seed and 30 steps per window.

Validation now includes a complete 200-frame window (689 audio latent rows plus the timestep token), all 30 sampling steps, real piano conditioning, and identical starting noise. The corrected production sampler output differs by 2.635% relative RMS from the upstream FP16 flow implementation, with cosine similarity 0.999663. Upstream BF16 with prematurely rounded phases differed from FP16 by 65.5%; preserving phase precision reduced this to 2.8%. A teacher-forced 301-frame trajectory also matches the upstream Qwen3 global model within 1.52% and the upstream local decoder within 0.61% relative RMS.

`tools/minimax_upstream_ar.py` checks the recorded autoregressive trajectory. `tools/minimax_upstream_flow.py --dtype fp16 --check-native` checks the complete sampling window against the upstream module; use `--help` for required local checkpoint, source and fixture paths. `slopfab_musicprobe mm-render DIT HIDDEN OUTPUT.wav VAE` replays captured conditioning through the production sampler and decoder, including overlapping windows. The portable positional test covers the 256/257 and 512/513 boundaries. The CLI test also verifies that music selects its required default attention mode.

### Vulkan validation

To check both directions with local ACE and YuE2 weights, run the DLL replay
smoke test. It composes without flow or decoding, opens each archive in a fresh
request, removes the file and verifies that the other model can render the
snapshot to a 48 kHz stereo WAV.

```powershell
python tools/music_generation_smoke.py --library build/Release/slopfab.dll --family replay --backend vulkan --duration .2 --steps 2
```

On an RTX 5090, the CLI and DLL produced byte-identical Vulkan WAVs in both
directions for five-code test clips. For a fixed 130-code ACE composition
with two midpoint steps, Vulkan and CUDA differed by 1.53% relative RMS in
the flow latents and 3.35% in the PCM output. This sample spans two decoder
windows. Vulkan uses up to 128 codes per window, reducing that size when
the device's storage-buffer range requires it.

The CUDA-disabled CLI completed YuE2 with 200 semantic frames and all 32 midpoint steps, producing `build/music-support/yue-vulkan-piano.wav` (383936 stereo frames at 48 kHz). It also completed fresh MiniMax autoregressive generation for 300 acoustic frames and two overlapping 30-step flow windows, producing `build/music-support/music3-vulkan-piano.wav` (529408 stereo frames at 44.1 kHz). These are separate outputs from the existing CUDA examples.

The full MiniMax sampling fixture uses the same captured piano conditioning and starting noise as CUDA. Across all 30 steps and 689 latent rows, Vulkan differs from CUDA by **1.318% relative RMS**, with cosine similarity **0.999913**. Relative to the upstream FP16 reference, the error is **2.717%**, cosine **0.999641**. This fixture crosses the positional precision boundaries that caused the earlier distorted sample. On the short fixed YuE2 fixture, flow prediction differs from CUDA by 3.593% relative RMS and the audio decoder matches exactly. The MiniMax decoder differs from the upstream fixture by 0.000187% relative RMS. Seeded trajectories can diverge across backends when near-tied token probabilities change.

`slopfab_musicprobe_vulkan` accepts the same modes and fixtures as `slopfab_musicprobe`, including `mm-sample` for full-window comparisons and `mm-render` for production replay through overlap handling and waveform decoding. GPU regressions cover YuE's rounded inverse RMS, grouped-query attention with 256-wide heads and partially filled KV caches, and fused bias before BF16 rounding on full and tail GEMM tiles. The C API smoke harness checks both backends for geometry, finite samples, seeded repeatability and cancellation.

CUDA and Vulkan share token sampling, prompt construction, flow integration, windowing and codec orchestration. Vulkan caches expanded BF16 matrices without retaining compressed GPU duplicates and tiles large vocabulary weights below storage-buffer limits. It currently waits for each music GPU operator before submitting the next. Repeated seeded tests exposed intermittent corruption in batched music execution; batching remains disabled until that path is reliable. This conservative submission path passed five consecutive generations for each model with byte-identical audio, plus cancellation checks. It adds CPU submission overhead. The shader sources and embedded SPIR-V binaries are checked by the build manifest. Cooperative pipelines explicitly enable their Vulkan memory-model and full-subgroup requirements. Shader-control tests check capability declarations and reject duplicate execution modes; GPU regressions also pass with synchronization and shader race validation enabled.

## Upstream references

- [YuE2 model and usage](https://huggingface.co/m-a-p/YuE2-3B)
- [MiniMax Music3 model and usage](https://huggingface.co/MiniMaxAI/MiniMax-Music3)
- [Comfy MiniMax Music3 checkpoints](https://huggingface.co/Comfy-Org/MiniMax-Music-3)
- [Comfy MiniMax model implementation](https://github.com/Comfy-Org/ComfyUI/tree/master/comfy/ldm/minimax_music)
