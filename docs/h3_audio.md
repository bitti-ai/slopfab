# H3 soundtrack refinement and restoration

These two experimental options work independently on music, sound effects,
ambience, dialogue and mixed soundtracks. Both default to off. Add them to
an existing H3 generation command for either Y4M plus WAV or standalone WAV.

```powershell
slopfab video generate --model h3 --prompt-file scene.txt `
  --transformer weights/transformer/MiniMax_H3_FL2VA_pruned_nvfp4.safetensors `
  --text-encoder weights/text_encoder/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors `
  --audio-vae weights/vae/minimax_h3_audio_vae_fp32.safetensors `
  --lora weights/pi_h3_2step_dwd_adapter_int8_convrot.safetensors `
  --resolution 864x480 --frames 107 --seed 42 `
  --audio-refine-steps 2 --audio-refine-strength 0.08 --audio-restore 0.5 `
  --out scene.y4m
```

For Turbo, use your usual Turbo LoRA, video VAE and sampling recipe. The audio
options are the same. To process an existing H3 WAV without loading a video
model, run the neural filter alone.

```powershell
slopfab audio edit scene.wav --audio-restore 0.5 --out restored.wav
```

## Separate audio transformer

Use `--audio-refine-transformer FILE` with `--audio-refine-steps` to load a
different checkpoint for just the second pass. Omit the path to reuse the
main `--transformer`. Both choices skip the first pass's LoRAs and pi-H3
adapter. With split sampling the default is the main checkpoint, even when
the draft used another model. The two transformers load sequentially on
CUDA and Vulkan.

For example, generate with NVFP4 and refine the dialogue with BF16.

```powershell
slopfab video generate --model h3 --prompt-file examples/h3_speech/prompt.txt `
  --transformer weights/transformer/minimax_h3_ref2va_pruned_nvfp4.safetensors `
  --text-encoder weights/text_encoder/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors `
  --audio-vae weights/vae/minimax_h3_audio_vae_fp32.safetensors `
  --resolution 64x64 --frames 107 --steps 8 --seed 42 `
  --audio-refine-transformer "$HOME/Downloads/minimax_h3_ref2va_pruned_bf16.safetensors" `
  --audio-refine-steps 2 --audio-refine-strength 0.08 --out voice.wav
```

Choose a standard pruned H3 FL2VA or Ref2VA checkpoint. Requests with
reference media need a Ref2VA refiner. The override applies at all strengths,
including a fresh soundtrack at strength 1. It leaves the prompt, video
latents and audio decoder unchanged. A missing override file fails generation.

### DLL and C++

C API 1.57 adds the following calls for an existing H3 request. Check each
return code for `SLOPFAB_OK`.

```c
slopfab_request_set_audio_refinement(request, 2, 0.08f, 1);
slopfab_request_set_model_path(request, SLOPFAB_MODEL_AUDIO_REFINE_TRANSFORMER,
                               "ref2va_bf16.safetensors");
```

The last refinement argument is the video context downsample factor. Pass an
empty path to restore the main checkpoint while keeping refinement enabled.
Setting the step count to zero disables refinement and clears the override.
`slopfab_plan.num_model_evaluations` includes the extra steps. In C++ set
`GenerateRequest::audio_refine_transformer_path` and `RunOptions::audio_refine_steps`.

## Choosing the settings

- **Latent refinement** uses `--audio-refine-steps` (1 to 64 additional
  evaluations). Start with two. The selected H3 transformer loads without LoRAs.
  Each evaluation still processes the video context, so cost rises with video
  resolution and duration. The first pass keeps its original sampling grid,
  including pi-H3's fixed grid. This differs from [independent audio steps](sampling_settings.md#independent-audio-steps-experimental),
  which change the joint sampling trajectory.
- **Strength** sets the fraction of fresh noise mixed into the finished audio
  latents. It requires refinement steps and accepts values above 0 up to 1.
  The default is 0.08. Higher values can alter timbre, transient detail, words
  or event timing. Check sync and compare with the same seed.
- **New soundtrack** uses `--audio-refine-steps 8 --audio-refine-strength 1`.
  The selected H3 refiner generates both channels from seeded noise with the completed
  video held fixed. This replaces the whole soundtrack, including its stereo
  difference. The refiner uses its on-disk weight precision.
  The original prompt and picture guide the new take, but voice identity,
  wording and lip synchronization can change. This runs during generation
  and needs the latent video context. An exported MP4 alone is insufficient.
- **Faster audio sampling** uses `--audio-refine-downsample N` with either
  refinement or a new soundtrack. The default is 1. The factor must divide
  both dimensions of the video patch grid (width and height divided by 32).
  For example, at 1344x768, add `--audio-refine-steps 30 --audio-refine-strength 1
  --audio-refine-downsample 3` to give the audio pass 448x256 video context.
  This averages 3x3 neighborhoods within each video latent frame. It keeps
  all frames, the full audio sequence and the original output picture, while
  reducing the video token count per audio step by nine. Fine movements
  such as lip closures can become harder for H3 to follow. Check sync.
- **Neural restoration** uses `--audio-restore` (0 to 1). Start at 0.5 for hiss.
  The CPU filter runs after audio decoding and before delivery. It works on
  32 kHz mono or stereo WAVs in `audio edit` and `audio master` before the other
  effects. Try less or turn it off if rain, cymbals or other textures soften.
  This filter attenuates noise. It cannot reconstruct missing sounds or undo
  clipping. It leaves the duration and sample rate unchanged.

## Implementation and limits

CUDA and Vulkan reuse the prompt and rebuild the sequence for the chosen
context resolution. During the second pass,
video is presented at the clean timestep and its scheduler updates are skipped.
The original video latents and pi-H3 pixel head features are retained.
Below strength 1, audio follows a linear Euler schedule from the requested
noise level down to zero. Only the common component of the predicted channel
corrections is applied. This keeps the original latent stereo difference,
though the nonlinear decoder can still change perceived width. At strength 1
the second pass uses the full shifted H3 audio schedule with Euler updates,
independent of the first pass's sampling grid. Latent dumps include the
second pass. The post-decode neural filter does not change the latent dump.

For an unaccelerated second pass, choose an original H3 refiner. Removing an adapter
cannot undo acceleration baked into a merged checkpoint. Refinement excludes
HyperFlow, FastH3 V2, compressed attention and multi-step PDD models, Animate,
Remake, Regenerate, bridge/continuation jobs and pinned soundtracks.
The C++ controls are `RunOptions::audio_refine_steps`, `audio_refine_strength`,
`audio_refine_downsample` and `audio_restore`.

The restoration model has 161 learned parameters. It uses local spectral
contrast and a single gain per time-frequency bin shared between channels.
The 512-point transform uses a 128-sample hop and overlapping chunks.
The embedded weights require no runtime download. To regenerate them using
procedural mixtures of pitched instruments, percussion, stereo textures
and colored noise, run `python tools/train_h3_restore.py` with NumPy and SciPy.

## Trial results

On an RTX 5090, four 256x160, 107-frame CUDA trials used pi-H3 and Turbo with
instrumental music, outdoor ambience and a mixed scene. Two extra steps took
2.6 to 3.0 seconds including the base model reload. A pi-H3 Vulkan trial took
13.8 seconds for the extra pass. These are small-canvas results. All five
outputs retained byte-identical video relative to their same-backend baselines.

A separate controlled check added white noise at about 20 dB signal-to-noise
ratio to the four original soundtracks. The neural filter improved that ratio
by 1.16 to 1.22 dB at half mix and 2.24 to 2.40 dB at full mix. The original
H3 soundtracks have no clean reference, so this measures removal of added
noise only. Listen to the unmodified and processed takes at matched loudness
before adopting either option for a project.
