# slopfab changes since [0.3.1](release-notes-0.3.1.md) (unreleased)

- **Music.** [Save and re-render compositions](music-models.md#compose-once-and-render-to-wav)
  with ACE Music, YuE2 and MiniMax Music3. ACE and YuE2 can swap renderers
  and regenerate song endings. YuE2 can also extend songs. ACE now runs on Vulkan.
- **Speech.** [Fish Audio Drama 3](tts.md) generates speech and dialogue with
  optional voice references on CUDA and Vulkan.
- **Audio tools.** [Transcribe WAVs to ABC lead sheets](music-models.md#wav-to-abc),
  [separate stems](separation.md) on CUDA or Vulkan, and [edit or master mixes](mastering.md)
  with eight adaptive presets.
- **H3 audio.** Export [standalone WAV dialogue](../examples/h3_speech/README.md),
  [refine or replace a soundtrack](h3_audio.md) while keeping the video fixed,
  or reduce hiss in existing 32 kHz WAVs.
- **H3 video.** Experimental [split steps](latent_upscaling.md#split-steps-experimental)
  let you draft at 480p and finish at 2K. [Ref2VA](reference_media.md#native-bf16-ref2va)
  can stream native BF16 weights on CUDA and Vulkan.
- **Image upscaling.** [Kandinsky ImageSR 2.0](upscaling.md#kandinsky-imagesr-20)
  enhances images at 1× or upscales them by 2× or 4× on CUDA and Vulkan.
- **GPU memory.** CUDA [prefetches layers](denoising_memory.md#predictive-layer-streaming)
  within the VRAM budget and can reuse H3 weights within a session. Windows
  [DirectStorage](denoising_memory.md#directstorage-on-windows) now covers Qwen.
  Optional [H3 reference caching](reference_media.md#faster-sampling-with-large-h3-references)
  on CUDA can speed up sampling but may change the result.
- **[C API 1.58](dll_media.md).** DLL clients can use the new audio tools,
  music workflows, H3 controls and ImageSR.
