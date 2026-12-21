# Slopfab media API for DLL clients

Use [slopfab/capi.h](../include/slopfab/capi.h) with `slopfab.dll` and the Windows import library `slopfab_c.lib`. The calls below are available together in C API 1.58.0. Use `slopfab_capi_version_string()` to identify the loaded DLL. Supply UTF-8 paths, text and JSON directly. The host can read a script or a custom template from a file and pass its contents.

## Generation requests

Configure a `slopfab_request` before `slopfab_generation_start`. Wait for completion before reading `slopfab_generation_output` or calling `slopfab_generation_save_wav`. Check each return code. For a failed synchronous call, read `slopfab_last_error()` on the calling thread.

| Task | Calls and behavior |
| --- | --- |
| Compose music with ACE Music or YuE2 | Select `ace_music_v1_flash` or `yue2` with `slopfab_request_set_model_family`. Set checkpoints with `slopfab_request_set_model_path`. Pass lyrics, duration, planning, sampler and guidance through `slopfab_request_set_music_settings`. Supply inline `abc` in the JSON or call `slopfab_request_set_music_abc_file` afterward. |
| Save or replay a composition | Call `slopfab_request_set_music_dump(request, path, 1)` for composition only. Pass `0` for composition and rendering. For replay, select the desired renderer family and weights on a new request and call `slopfab_request_set_music_composition`. The archive supplies the prompt and timing. |
| [Retake an ACE ending](music-models.md#retake-an-ace-music-ending) | Load the composition and ACE bundle as for replay. Pass `{"retake_at":12}` to `slopfab_request_set_music_settings` to keep the first 12 seconds. Set a seed for repeatability. |
| [Extend or retake YuE2](music-models.md#extend-or-retake-a-yue2-song) | Load a YuE2 composition and bundle as for replay. Pass `{"extend_to":60}` to `slopfab_request_set_music_settings` to continue up to 60 seconds total. Add `"retake_at":12` to keep just the opening 12 seconds. |
| Generate H3 dialogue or soundtracks | Use `slopfab_request_set_h3_audio_only(request, 1)` to skip video output. Set timing with `slopfab_request_set_frames` and sampling with `slopfab_request_set_steps`. H3 still samples video context. Encoding references may need a video VAE. |
| Refine H3 audio | `slopfab_request_set_audio_refinement` sets extra steps, strength and video downsampling. To override the base checkpoint, set `SLOPFAB_MODEL_AUDIO_REFINE_TRANSFORMER` with `slopfab_request_set_model_path`. Setting zero refinement steps clears the override. Use `slopfab_request_set_audio_restore` for a separate post-decode restoration mix from 0 to 1. |
| Sample a lower-resolution H3 draft | `slopfab_request_set_split_steps` sets the switch step, dimensions, optional draft transformer and latent upscaler. Add each draft adapter with `slopfab_request_add_split_lora` afterward. Setting a new split resets the draft adapters. |
| Select weights and manage memory | Native BF16 Ref2VA uses the regular transformer path. Choose CUDA or Vulkan with `slopfab_request_set_inference_backend`. `slopfab_request_set_reuse_models` controls session reuse. `slopfab_request_set_reference_cache` opts into approximate CUDA H3 reference replay. Streaming, prefetch and memory planning run in the shared engine. |
| Upscale with ImageSR | `slopfab_request_set_imagesr_options` configures generated output. For existing frames, call `slopfab_imagesr_upscale` with `SLOPFAB_INFERENCE_CUDA` or `SLOPFAB_INFERENCE_VULKAN`. Use planar float RGB in [0,1] ordered by channel, frame, row and column. Output capacity is at least `input_count * scale * scale` floats. Scales are 1, 2 and 4. |

## Standalone audio

`slopfab_audio_read_wav` loads WAV data. `slopfab_audio_from_pcm` copies an interleaved mono or stereo float buffer, including samples from a generation. `slopfab_audio_get_view` borrows a pointer valid until `slopfab_audio_destroy`. Each frame contains one sample per channel. WAV exports support PCM16, PCM24 and float32 and replace the destination only after a successful write.

| Task | Entry point |
| --- | --- |
| Meter a song or list presets | `slopfab_audio_analyze` and `slopfab_audio_mastering_templates` return JSON. |
| Master, edit or restore | `slopfab_audio_process` accepts a template JSON object. Set `"base":"none"` for manual editing. Controls are `gain`, `hpf`, `eq`, `comp`, `sat`, `width`, `reverb`, `limiter` and `lufs`. A nonzero neural restoration mix requires 32 kHz input. Request a report to inspect the effective settings and output levels. |
| Extract a lead sheet | `slopfab_audio_abc` runs SheetSage2-Refined and returns ABC text plus an optional tempo, notes and bars report. |
| Transcribe speech | `slopfab_audio_transcribe` runs Whisper with optional word timestamps, language, prompt, context and beam settings. Output formats are `json`, `txt`, `srt` and `vtt`. |
| Separate stems | `slopfab_audio_separate` runs HTDemucs. Use 7.8 seconds and 0.25 overlap for CLI defaults. Destroy each of the drums, bass, other and vocals handles independently. |
| Synthesize speech | Initialize `slopfab_drama3_options` with `slopfab_drama3_defaults`. Set the three model paths and optionally provide up to 16 audio/transcript pairs. Use `auto`, `cuda` or `vulkan`. For a dry run pass a null audio output and a valid report output. |

Standalone calls are synchronous. Run long calls off the UI thread. A progress callback can return zero to cancel. A concurrent model call can return `SLOPFAB_ERR_BUSY`. Free each allocated text or JSON result with `slopfab_free_string`.

## C examples

These functions return the DLL status so the caller can handle errors. The first uses the Universal template with a high-pass filter and a custom loudness target. The second writes 44.1 kHz mono speech.

```c
#include <slopfab/capi.h>

int master_song(const char *source, const char *destination) {
    slopfab_audio *input = NULL, *output = NULL;
    int rc = slopfab_audio_read_wav(source, &input);
    if (rc == SLOPFAB_OK)
        rc = slopfab_audio_process(input, "{\"base\":\"universal\",\"hpf\":35,\"lufs\":-14}",
                                   0.0f, &output, NULL, NULL, NULL);
    if (rc == SLOPFAB_OK)
        rc = slopfab_audio_write_wav(output, destination, SLOPFAB_WAV_PCM24);
    slopfab_audio_destroy(output);
    slopfab_audio_destroy(input);
    return rc;
}

int speak(const char *model, const char *codec, const char *tokenizer,
          const char *text, const char *destination) {
    slopfab_drama3_options options;
    slopfab_audio *audio = NULL;
    int rc = slopfab_drama3_defaults(&options);
    if (rc != SLOPFAB_OK) return rc;
    options.model = model;
    options.codec = codec;
    options.tokenizer = tokenizer;
    rc = slopfab_drama3_synthesize(&options, text, &audio, NULL, NULL, NULL);
    if (rc == SLOPFAB_OK)
        rc = slopfab_audio_write_wav(audio, destination, SLOPFAB_WAV_PCM16);
    slopfab_audio_destroy(audio);
    return rc;
}
```
