# slopfab

Generate videos, images, music and speech through Claude Code, Codex, Hermes, Gemini CLI, OpenCode, GitHub Copilot CLI or your favourite agentic CLI. Supports local generation or remote generation over SSH. Runs natively on Windows and Linux with CUDA and Vulkan.

1. Extract the package.
2. Launch your favourite agent in that folder.
3. Tell it to use slopfab to generate video/image/music.

Ask your agent to create [mods](docs/mods.md): reusable workflows you can share with others for music videos, cinematic action sequences or animated short films.

[Documentation](docs/agent-cli.md) | [DLL media API](docs/dll_media.md)

[Changes since 0.3.1](docs/release-notes-unreleased.md) | [Release notes for 0.3.1](docs/release-notes-0.3.1.md)

Update to the latest GitHub release with `slopfab update`, or check availability
with `slopfab update --check`. Your weights, projects and settings are preserved.
Regular commands also check and install updates in the background once per UTC
day. Disable this with `slopfab settings set auto_update false`; inspect the last
attempt with `slopfab settings get last_update_check`.

## Models and capabilities

| Model | What it does |
| --- | --- |
| MiniMax H3 (FL2VA, Ref2VA, Singularity / v2) | Generates video with audio, [standalone WAV dialogue](examples/h3_speech/README.md), or still images. Ref2VA supports [native BF16 weights](docs/reference_media.md#native-bf16-ref2va) and image, video and audio references. Singularity variants use the Turbo LoRA. |
| [MiniMax H3 Hybrid DMAD-PDMD](docs/sampling_settings.md#hybrid-dmad-pdmd) | Fused FL2VA/Ref2VA video/audio generation with multimedia references; defaults to eight Euler steps. INT8 ConvRot and W6A8 exports use the existing H3 backends. |
| [pi-H3 DWD](docs/pi_h3.md) | Two- or four-step FL2VA adapters with direct pixel output, bypassing the video VAE decoder on CUDA and Vulkan. Optional [soundtrack refinement and restoration](docs/h3_audio.md). |
| [FastH3 V2](docs/fasth3_v2.md) / [FastH3 OmniRef](docs/omniref.md) | Eight-step H3 generation: V2 generates video/audio from text; OmniRef also accepts multimedia references. |
| [Viggle Remake](docs/viggle_remake.md) | Recasts characters or edits a scene from a source video, painted frames and a prompt; retains source audio. |
| [Krea 2](docs/krea2.md) (Turbo / Raw) | Text-to-image generation; Turbo is the default image model. |
| [MOSS Image](docs/moss.md) | Text-to-image generation with Qwen3.5 conditioning. |
| [P-H3 Image](docs/ph3_image.md) | Native eight-step text-to-image generation with the Qwen3-VL connector and image VAE. |
| [MiniMax-H3-Image](docs/h3_image.md) | Six-step image generation, reference editing and masked inpainting; experimental outpainting. Up to 16 reference pictures. |
| [Ideogram 4.6](docs/ideogram.md) | Native text-to-image generation, reference editing and masked compositing using the official 4.6 schedule and conditioning. |
| [Fibo 2.0](docs/fibo2.md) | Text-to-image generation and instruction-based image editing; Edit Turbo accepts up to four reference images. |
| [Fish Audio Drama 3](docs/tts.md) | Synthesizes speech and dialogue with optional voice references using `slopfab tts` on CUDA or Vulkan. |
| [Song mastering](docs/mastering.md) | Masters a finished mix with eight adaptive templates, manual effects, true-peak limiting and selectable integrated LUFS. Runs on the CPU. |
| [SheetSage2-Refined](docs/music-models.md#wav-to-abc) | Transcribes a song WAV into an ABC lead sheet for editing or reuse with ACE Music and YuE2. |
| [ACE Music v1 Flash](docs/music-models.md#ace-music-v1-flash) | Generates 48 kHz stereo songs or instrumentals from a caption, optional lyrics and an optional ABC score. [Retake](docs/music-models.md#retake-an-ace-music-ending) keeps the opening and regenerates the ending. Supports CUDA and Vulkan. |
| [YuE2 / MiniMax Music3](docs/music-models.md) | Generates stereo songs from style descriptions and lyrics, or instrumental music. YuE2 can [extend a song or retake an ending](docs/music-models.md#extend-or-retake-a-yue2-song). |
| [Kandinsky ImageSR 2.0](docs/upscaling.md#kandinsky-imagesr-20) | Prompt-free 1x enhancement and 2x or 4x upscaling on CUDA and Vulkan with streamed INT8 ConvRot weights. |
| [RealESRGAN x4plus](docs/upscaling.md) / [SeedVR2 3B](docs/seedvr2.md) | Image/video upscaling; SeedVR2 restores video in temporal segments. |
| [H3 latent upscaler](docs/latent_upscaling.md) | Enlarges H3 video before decoding, preserving frame count and audio. |
| [H3 split steps](docs/latent_upscaling.md#split-steps-experimental) | Establishes motion at 480p and finishes the same schedule at a larger resolution, optionally switching transformers. |
| [H3 Regenerate 2K](docs/regenerate_2k.md) | Refines a draft at up to 2560x1440 using the IC LoRA, Ref2VA and HyperFlow; 3, 4 or 8 steps. |
| [Sol-H3-VAE](docs/sol_h3_vae.md) / [TAEH3](docs/generation_previews.md) | Alternative H3 video decoding / lightweight generation previews. |
| Whisper (tiny through large, including large-v3-turbo) | Transcribes speech or song vocals, with subtitle export and optional word timestamps. |
| [HTDemucs](docs/separation.md) | Separates drums, bass, other instruments and vocals, or vocals and an instrumental track. Supports CUDA, Vulkan and CPU. |
| [SyncNet / S3FD](docs/syncnet.md) | Measures lip synchronization, with automatic face detection/tracking and per-face timing offsets. |

**Video:** Compatible H3 models support [multimedia references](docs/reference_media.md),
ending-image anchors, [long-form continuation and latent bridging](docs/continuation.md),
and [extending or bridging imported clips](docs/video-transitions.md). Optional
[LoRAs](docs/loras.md) include Turbo, TaoMate, LightX2V, DMAD, Pika and Hyperflow.
[Motions](docs/motions.md) adds scripted vector titles, graphics and overlays.
[Character Swap](docs/character-swap.md) combines an H3 Ref2VA source video with a replacement character image.
[Latent packing](docs/latent_packing.md) compresses saved latents about 9x, or a continuation chain far more, for moving them between machines.

**Image editing:** [H3 inpainting and outpainting](docs/inpainting.md) replace selected
content or expand the canvas, with edit strength and edge blending. Fibo supports
prompted edits and combining references. The CLI provides rectangular H3 edits;
the C API also supports brush, lasso and soft masks for H3/Fibo, preserving pixels
outside the selection.

## Model licensing

MiniMax H3 model weights are licensed separately under the MiniMax H3 COMMUNITY LICENSE AGREEMENT.

Fibo 2.0 is released under CC BY-NC 4.0 for non-commercial use. Commercial use is subject to an agreement with BRIA.

ACE Music v1 Flash weights use the [ACE Music v1 Flash Community License Agreement](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash/blob/main/LICENSE).

YuE2 uses CC BY-NC 4.0; MiniMax Music3 uses Apache 2.0.
