# Song mastering and manual editing

Use a finished mono or stereo WAV from Slopfab or your DAW. All three commands
run locally on the CPU and need no weights, GPU or external audio tools.

```powershell
slopfab audio analyze song.wav
slopfab audio master --list-templates
slopfab audio master song.wav --template natural --lufs -14 --dry-run
slopfab audio master song.wav --template natural --lufs -14 --out master.wav
```

`audio analyze` prints integrated LUFS, estimated true peak (dBTP), sample peak
and RMS. `audio master` and `audio edit` report both the input and the processed mix.
Use `--dry-run` to run the full chain and inspect the resolved settings without
writing a file. Compare versions at equal playback loudness to hear changes in
tone and dynamics.

## Choose a starting point

`audio master` defaults to Universal. Each template measures the mix first.
For example, a bass-heavy track gets less low-shelf boost, a dense mix gets a
milder compressor ratio, and a wide stereo recording gets less additional width.
Every built-in style starts with a -1 dBTP ceiling. Override the loudness of any
style with `--lufs`.

| Template | Default LUFS | Sound |
| --- | ---: | --- |
| `universal` | -14 | Subtle bass and treble correction with moderate compression |
| `fire` | -10 | Full low end, prominent mids and saturation |
| `clarity` | -14 | Open highs with gentle expansion above the threshold |
| `tape` | -13 | Warm saturation, softer highs and a slightly narrower image |
| `natural` | -16 | Light compression and minimal EQ |
| `spatial` | -15 | Diffuse reverb and a wider stereo field |
| `cinematic` | -16 | Strong saturation and broad dynamics |
| `punch` | -10 | Boosted lows and highs, with slow attack to preserve transients |

## Adjust the chain

`audio edit` starts with all stages bypassed. Both commands accept the same
settings. You can apply one effect, specify a full chain or override individual
stages of a template.

```powershell
slopfab audio edit mix.wav --hpf 28 --eq 300:-2:1.2 --eq high:9500:1 --out eq.wav
slopfab audio edit mix.wav --comp -18:2:25:150 --sat 3 --width 110 --limiter -1 --lufs -14
slopfab audio master mix.wav --template tape --sat 4 --comp off --lufs -15 --out warm.wav
```

Stages run in the order below regardless of flag order. Use `off` to bypass a
stage, for example `--lufs off` keeps the limiter active without normalizing.

| Control | Values and units |
| --- | --- |
| `--gain DB` | Input gain from -60 to +36 dB, before dynamics processing |
| `--hpf HZ` | Second-order high-pass filter from 5 to 2000 Hz |
| `--eq HZ:DB[:Q]` | Bell EQ with Q from 0.1 to 24, default 1. Use `low:HZ:DB` or `high:HZ:DB` for shelves. Frequencies range from 5 Hz to 49% of the sample rate. Gain ranges from -24 to +24 dB. Repeat for up to 32 bands. |
| `--comp DB:RATIO[:ATTACK:RELEASE]` | Linked soft-knee compressor. Threshold from -90 to 0 dBFS, ratio from 0.75 to 30. Ratios below 1 expand. Attack from 0.1 to 500 ms and release from 1 to 3000 ms, default 25 and 160 ms. |
| `--sat DB` | Saturation drive from 0 to 24 dB, processed at twice the input rate |
| `--reverb PERCENT` | Room mix from 0 to 50%. The tail ends at the original song boundary. |
| `--width PERCENT` | Mid/side width from 0 to 200%. 0 centers both channels and 100 preserves the original width. Mono input stays mono. |
| `--lufs LUFS` | Integrated loudness target from -36 to -5 LUFS. Also accepts `--target-lufs`. |
| `--limiter DBTP` | Stereo-linked peak ceiling from -24 to 0 dBTP with 5 ms lookahead |

## Save a template

Save the following as `warm.json`, then run
`slopfab audio master mix.wav --template warm.json --out warm.wav`.

```json
{
  "base": "tape",
  "hpf": 25,
  "eq": ["low:100:0.5", "320:-1:1.2", "high:9000:1"],
  "comp": "-18:1.6:20:160",
  "sat": 4,
  "width": 105,
  "limiter": -1,
  "lufs": -14
}
```

The base defaults to `universal`. Use `"base": "none"` for a fully manual chain.
The file overrides the adapted base, then CLI flags override the file. Each
override replaces that entire control, including the list of EQ bands. Use
`"eq": []` or `--eq off` to clear all bands.

To reuse the exact settings resolved for one mix, save the JSON object printed
by `--dry-run` or the final `data.settings` object from `--agent` as a template.
It uses `"base": "none"` to keep these settings fixed across songs. Normalization
still measures each song to calculate its gain.

## Levels and file handling

- Integrated loudness uses [BS.1770 K-weighting and gating](https://www.itu.int/dms_pubrec/itu-r/rec/bs/R-REC-BS.1770-5-202311-I!!PDF-E.pdf)
  with 400 ms windows and 100 ms hops. Silence, audio below the gate and clips
  shorter than 400 ms have no integrated reading. They get no automatic gain.
- Slopfab measures loudness after limiting and adjusts gain over up to six
  passes. The ceiling takes priority. A warning and `data.target_met=false`
  indicate a miss of more than 0.2 LU or an unavailable reading. An unmet
  target still produces the processed file. Without a target the field is null.
- True peaks use fourfold interpolation. The limiter reserves 0.3 dB below
  the selected ceiling to allow for differences between meters and output
  rounding. Measurements refer to the processed samples before WAV quantization.
- Input supports PCM16, PCM24, PCM32 and float32 WAV, including extensible
  headers, at 8 to 384 kHz with a 256 MiB per-chunk limit. The complete mix
  is processed in memory. Sample rate, frame count and channel count stay fixed.
- Mastering writes `song.mastered.wav` in PCM24 by default. Editing writes
  `song.edited.wav` in float32. Select `--format pcm16`, `pcm24` or `float32`.
  Integer export rejects sample clipping. Float32 preserves levels above
  full scale, so check the peaks before playback or conversion.
- `--out` sets the output path. Use `--overwrite` to replace an existing
  output file. The source WAV is protected even with this flag.
