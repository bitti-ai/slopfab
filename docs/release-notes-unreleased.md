# slopfab 0.4.0 (unreleased)

## Changes since 0.3.1

- **Music.** Save and re-render ACE Music, YuE2 and MiniMax Music3 compositions.
  ACE and YuE2 can render each other’s songs and regenerate endings. YuE2 can
  extend songs. ACE now supports Vulkan.
- **Speech.** Fish Audio Drama 3 turns scripts into multi-speaker dialogue
  on CUDA and Vulkan, with optional voice samples for each speaker.
- **Audio tools.** Transcribe WAV melodies and chords into editable ABC notation
  or split a mix into vocals, drums, bass and other instruments.
- **Mastering.** Adjust EQ, compression and loudness manually or use eight
  presets that adapt to the mix.
- **H3 audio.** Export dialogue as WAV, refine or replace soundtracks without
  changing the video, or reduce hiss in 32 kHz WAVs.
- **H3 video.** Experimental split steps let you start at 480p and finish at
  2K in one run. Ref2VA can stream BF16 weights on CUDA and Vulkan to save VRAM.
- **Image upscaling.** Kandinsky ImageSR 2.0 restores detail at original size
  or upscales images by 2× or 4× on CUDA and Vulkan.
- **GPU memory.** CUDA preloads layers within the VRAM budget and can reuse H3
  weights across jobs in a session. Windows DirectStorage now loads Qwen weights.
- **H3 reference caching.** Reusing reference calculations on CUDA can speed up
  sampling but may change the picture or sound.
- **C API 1.58.** DLL clients can now re-render music, separate stems, refine
  soundtracks, split H3 generation steps and upscale images with ImageSR.
