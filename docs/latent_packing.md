# Packing H3 latents for transfer

`--save-latents` archives are large: 96 float32 values per token, about 22 MB for
an eight-second 1344x768 clip, and every archive of a continuation chain repeats
all the frames before it. `pack-latents` stores a set of archives in one compact
file and `unpack-latents` restores them, so latents can be moved to another
machine and decoded, upscaled or continued there.

```sh
slopfab video pack-latents --out take.h3z work/latents
slopfab video unpack-latents --input take.h3z --list
slopfab video unpack-latents --input take.h3z --out-dir restored
```

Inputs are `h3-av-v1` archives; a directory stands for the archives directly
inside it. Archives keep their file names, which must differ within a pack.
Restored archives have their original headers and are accepted wherever saved
latents are. Neither command needs a GPU or a model. Both use the CPU's threads:
the 514 MB example below packs in about 4 seconds and unpacks in about 1.5 on a
16-thread desktop.

## Choosing a quality

The default is lossy. `--quality` is the target PSNR, in dB, of the decoded video
measured against the decode of the original latents, not against any source
footage. Measured on three 1344x768 scenes with `minimax_h3_video_vae`:

| Option | One archive | Luma PSNR | Mean pixel difference (of 255) |
| --- | --- | --- | --- |
| `--lossless` | 1.3x | identical | 0 |
| `--quality 50` | 7.2-7.4x | 49.2-51.3 dB | 0.5 |
| `--quality 45` (default) | 8.8-9.1x | 44.8-47.2 dB | 0.8-0.9 |
| `--quality 40` | 11.2-11.8x | 40.2-42.6 dB | 1.4-1.6 |
| `--quality 35` | 15.4-16.4x | 35.0-37.9 dB | 2.2-3.1 |

Content moves the result by about 1.5 dB either way; fine texture such as water
and foliage is hardest. At 45 the difference is not visible in a side-by-side
frame comparison. Each step of 6 dB costs or saves one bit per latent value.
`--step N` sets the quantiser step directly instead; quality 45 is a step of
0.085. Packing reports the root mean square and maximum error of every archive's
video latents.

`--lossless` reproduces every tensor bit for bit, and the restored files are
byte-identical. It gains little because the low bits of sampled latents are
noise: generic compressors reach 1.1x on these files.

A pack of several archives is usually much smaller than these figures suggest.
Twelve archives from one project, 514 MB including a five-part continuation
chain, pack to 24 MB at the default quality and to 159 MB losslessly.

## What is stored

**Shared frames once.** Video latents are split into windows of five latent
frames, the 17-frame unit of the H3 timeline, and each distinct window is stored
once. Continuation writes cumulative archives whose earlier frames are
bit-identical, so a chain costs only its new frames. A clip's final two latent
frames form a short window of their own; when a continuation extends the clip
they become part of a full window and are stored again. Shared windows restore to
the same values in every archive that contains them.

**Transform coding.** Each window is transformed on its own: a 24x24 channel
weighting, a block DCT in space (the largest block size up to 12 that divides the
latent height and width), a DCT across the window's frames, and a channel
rotation per frame and band group fitted to the data and stored with it.
Coefficients are quantised uniformly and coded with a range coder whose scale
model is chosen per frame, band and channel, with a gain per block.

**Decoder weighting.** The H3 video VAE is far more sensitive to some latent
directions than others. Its decoder first denormalises and mixes the channels, and
the squared pixel error caused by the same latent error varies by about 70 times
between the most and least sensitive direction. The channel weighting is the
square root of that measured sensitivity, so the error is spread where the decoder
shows it least. This saves about 0.6 bits per value, 15% of the file, at equal
PSNR. A second, milder weighting per position in the window keeps the error even
across decoded frames. Pass `--no-decoder-weighting` for latents that will be
decoded by something other than `minimax_h3_video_vae` or a decoder trained to
match it; the error is then uniform in latent space.

**Audio.** Audio latents are under half a percent of an archive. They are stored
in blocks of 64 latents with the same sharing, quantised uniformly with
`--audio-step` (default 1/512, about 58 dB below the signal).

Values that cannot be quantised, which a valid archive never contains, are coded
exactly instead.

## Limits

- The quality figures were measured by decoding; continuation from unpacked lossy
  latents has not been measured. Use `--lossless` when the exact values matter.
- A lossy pack is not guaranteed to decode to the same floating point bits on
  every platform, because the inverse transform uses floating point. Any such
  difference is far below the quantisation error. The Windows (MSVC) and Linux
  (GCC) builds produced identical packs and identical restored archives when
  compared. Lossless packs are exact everywhere by construction.
- Long clips are coded in runs of about 33 million latent values, a little over
  45 seconds at 1344x768, to bound memory. An archive itself must still fit in memory.
- The decoder weighting was measured at 1344x768 on two scenes, whose results
  agree closely. It is a property of the VAE, not of the content, but other
  resolutions were not measured separately.
- Unpacking refuses to replace existing files unless `--overwrite` is given.
- Lossy packing is not idempotent: packing an unpacked archive again adds error.
  Keep the original archives, or a lossless pack, as the master copy.

## File format

All integers are little-endian.

| Bytes | Content |
| --- | --- |
| 4 | `H3LP` |
| 4 | version, currently 1 |
| 8 | directory size |
| 32 | SHA-256 of the directory |
| n | directory, UTF-8 JSON |
| ... | segment data |

The directory lists the archives (name, original safetensors header, geometry and
a segment/index pair for every window and audio block), the video and audio
segments (shape, coding, offset, size and SHA-256), the decoder weights and the
digest of the entropy tables. Every byte of a pack is covered by a digest, and a
damaged pack is refused. Archive names are checked to be plain file names before
anything is written.

The range coder's probability tables are part of the format and are built with
integer arithmetic only, so a pack written on Windows unpacks on Linux and the
reverse. `src/core/latent_pack_coder.h` describes the tables and
`tests/test_latent_pack.cpp` pins their digest.

## API

`slopfab/latent_pack.h` provides `pack_latents`, `inspect_latent_pack` and
`unpack_latents` with the same behaviour as the commands.
