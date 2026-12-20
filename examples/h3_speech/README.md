# Generate dialogue with MiniMax H3

For a short spoken line, use a small canvas and send the H3 soundtrack directly
to a WAV file. Run this from the repository root with the indicated weights.
Replace the sentence inside `<d>[English] ...</d>` in [prompt.txt](prompt.txt)
and adjust the language, speaker and delivery as needed.

```powershell
slopfab video generate `
  --model h3 `
  --prompt-file examples/h3_speech/prompt.txt `
  --transformer weights/transformer/MiniMax_H3_FL2VA_pruned_nvfp4.safetensors `
  --text-encoder weights/text_encoder/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors `
  --audio-vae weights/vae/minimax_h3_audio_vae_fp32.safetensors `
  --resolution 64x64 `
  --frames 107 `
  --steps 8 `
  --seed 42 `
  --out voice.wav
```

H3 still predicts audio and video together. A WAV destination skips the video
decoder, including the pi-H3 pixel head, and writes only the native 32 kHz
stereo soundtrack. Text-only generation needs no video VAE. Visual conditioning
can still require an encoder. Use a `.y4m` destination for the usual video and
WAV pair. Changing the destination alone keeps the same generated audio.

The example gives about 4.45 seconds for the line, including pauses. The frame
count sets the available time. Long sentences may be cut off. Adjust
`--frames` or split the text, and check pronunciation by ear. A 64x64 canvas
and eight steps on plain FL2VA are experimental settings for speech. At this
size, loading a LoRA can take longer than the sampling time it saves. For
several takes of one line, add `--count 3` to reuse the models and increment
the seed. Use [Drama 3](../../docs/tts.md) for dedicated TTS with voice references.

## Clean up a solo voice

Try this on a pi-H3 or Turbo soundtrack if the voice sounds boomy or diffuse.
It also works on the WAV sidecar from a normal video run. Keep the original
for comparison.

```powershell
slopfab audio edit voice.wav --template examples/h3_speech/dialogue.json --format pcm16 --out clean.wav
slopfab audio edit voice.wav --lufs -18 --limiter -1 --format pcm16 --out comparison.wav
```

Both commands target -18 LUFS with a -1 dBTP ceiling. The [dialogue preset](dialogue.json)
also removes low rumble, cuts 2 dB at 240 Hz and adds 1.5 dB at 3.4 kHz.
It centers the voice by folding the stereo signal to mono in both channels.
Use `--width 100` to keep stereo ambience, or skip this processing for full
mixes. EQ cannot recover a missing word or fix a mispronunciation.

For Turbo, [independent audio steps](../../docs/sampling_settings.md#independent-audio-steps-experimental)
add transformer evaluations and may change the picture. They gave little
improvement in the test line. pi-H3 uses its fixed trained schedule.
