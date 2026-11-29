# Saved latents and video continuation

Save normalized FP32 video and stereo audio latents while generating:

```sh
slopfab video generate --prompt "A camera follows a cyclist along a forest road" --frames 124 --out first.mp4 --save-latents first.safetensors
```

Continue from the archive:

```sh
slopfab video generate --continue-from first.safetensors --overlap-frames 22 --frames 119 --prompt "The cyclist keeps riding as the road curves to the right" --out extended.mp4 --save-latents extended.safetensors
```

With `--continue-from`, `--frames` requests **new** frames, rounded up to a
multiple of 17. In this example the model samples a 141-frame window containing
22 frames of hidden overlap and 119 new frames. The output and saved archive
contain the full 243-frame joined clip. Continue again from `extended.safetensors`.
`--count` creates independent branches from the same source and numbers both
media and latent output paths; it does not automatically chain the branches.

The canvas is inherited from the archive. An explicit `--resolution` must match;
omit `--aspect`. The overlap must be exactly `17*k+5` frames, at least 5, and no
longer than the source. The default is 22. Use the same H3 VAE and compatible H3
weights across the chain. This works with the FL2VA transformer, or Ref2VA when
also using ordinary subject/style references. Both CUDA and Vulkan use the same
continuation planning and latent joining code.

By default the sampler starts from fresh noise. The source tail becomes fixed visual/audio
conditioning at the target window's origin, with H3's normal visual condition
noise augmentation. The sampled overlap is discarded, the suffix is appended to
the original latents, and the cumulative clip is decoded with context across the
join. Source latent values are preserved exactly. Boundary pixels can change
because the VAE decodes overlapping temporal windows; this is not a promise of
bit-identical previously decoded frames or a perfectly seamless motion transition.

Video slices respect H3's temporal grid. Audio boundaries are computed from the
cumulative 24 fps timeline against the 40 Hz latent clock, rather than rounding
each extension independently. The sampling window stays bounded, but stored
latents and full output decoding grow with the cumulative clip length.

## Context noise (experimental, C API 1.49)

H3 continuation can soften held video context during sampling, independently of
Keystone and Capstone. This implements the context-noise idea credited to
ethanfel (Lumifel) by [Geiru Context Suite](https://github.com/roycho87/geiru_context_suite),
adapted to Slopfab's separate guide and target streams.

```sh
slopfab video generate --continue-from previous.safetensors --keystone-from original.safetensors --context-noise 0.8 --capstone-lock-after 4 --frames 119 --steps 9 --prompt "The same subject continues moving in one uninterrupted shot" --out extended.mp4 --save-latents extended.safetensors
```

`--context-noise` accepts a strength in `[0,1]`; zero is the default and preserves
the existing sampling path. With it enabled, each held video slice uses a fraction
of the current video sigma, with the fraction falling toward zero at the join.
The model receives matching timestep labels. Both the continuation guide and held
target use the same interpolated values, so a clean duplicate guide cannot undo
the treatment. Noise is captured once from the seeded target and reused at every
scheduler boundary. Other reference guides remain unchanged.

- `--context-noise-fade linear` is the default; `ease` squares the ramp.
- The first slice stays clean by default. `--context-noise-include-first` includes
  it in the ramp, but a front Keystone always stays clean.
- The final held slice stays clean. If only one eligible slice remains, it also
  stays clean; a five-frame overlap with the default skip has no noisy slices.
- Only held video participates. Regenerated overlap and new video remain free;
  audio keeps its existing overlap trajectory. All held video is restored before
  output, including on cancellation and when regenerating part of the overlap.
- Enabling this also locks overlap. It can be used without Keystone, and remains
  dormant on the first shot when no continuation is attached.

The setting requires H3 video denoising from fresh noise without approximate
caches, source initialization, edits, transitions, bridges or ending anchors.
CUDA and Vulkan share the ramp and timestep logic; Capstone remains clean,
delayed, and excluded from the output timeline. Synthetic tests check the sampling
behavior; improved visual stability on long chains still needs a controlled render
comparison.

```c
slopfab_request_set_context_noise(request, 0.8f, 0, 1); /* linear, skip first */
slopfab_request_set_context_noise(request, 0.0f, 0, 1); /* disable */
```

In C++, use `GenerateRequest::context_noise = {0.8f, false, true}`. This setting
persists independently when continuation or Keystone is replaced or cleared.

## Keystone and delayed Capstone (experimental, C API 1.45)

Keep an approved original clip as a persistent appearance reference while the
continuation source advances. Front Keystone and rear Capstone anchors use
native CUDA/Vulkan constraints and automatic joining:

```sh
slopfab video generate --continue-from previous.safetensors --keystone-from original.safetensors --frames 119 --steps 9 --capstone-lock-after 4 --prompt "The same subject continues moving in one uninterrupted shot" --out extended.mp4 --save-latents extended.safetensors
```

Continue next from `extended.safetensors`, keeping `--keystone-from original.safetensors`.

To use the Long Context overlap recipe (C API 1.47), add
`--overlap-frames 39 --lock-overlap --regenerate-overlap-frames 17`.
The sampler holds the first 22 frames of the previous clip's 39-frame tail and
regenerates the remaining 17 frames, in video and audio. Joining removes that
39-frame tail and inserts the complete sampled window. The original archive is
never modified. `--frames` still specifies newly added timeline frames, so the
sampling window is 39 frames longer than the rounded extension. The previous
clip must contain at least 39 frames. This changes overlap and joining only;
it does not select the example workflow's sampler, schedule or LoRAs.

For the C API, attach the source with overlap 39, enable
`slopfab_request_set_continuation_lock_overlap(request, 1)`, and call
`slopfab_request_set_continuation_regenerate_frames(request, 17)`. Zero disables
overlap replacement; clearing continuation also resets it. The retained portion
supplies the continuation guide; released tail frames are not reused as guidance.
Generate the original normally, without Keystone. Keep ordinary subject/background
references attached to every request when using Ref2VA.

- **Keystone:** the original's first packed video latent replaces the first slice
  of both the locked target overlap and its fixed visual conditioning guide.
  These share the same temporal position and must agree: the guide exposes the
  original appearance even while the target is mostly noise. The rest of the
  overlap retains the previous clip's motion context. The previous clip's
  frame-zero latent is restored before sampler output. Video and audio overlap
  are automatically locked.
- **Capstone:** the original's last single-frame latent is appended as one clean
  video latent during model calls. Its prediction is discarded before the sampler
  update. No generated end slice is replaced and no audio context is appended.
- **Late Lock:** `--capstone-lock-after 4` omits that extra latent for four
  video updates, then appends it before the fifth. `--steps 9` normally gives
  eight updates. The delay counts resolved video updates, not joint evaluations
  or audio updates, and must be smaller than their total. `0` locks immediately.
- **Front only:** `--keystone-front-only` omits the Capstone.

Locked overlap uses `(1-sigma)*reference + sigma*initial_noise`, with the same
captured noise at every step, unless context noise is enabled as above. The appended Capstone stays clean, with a clean
model timestep. Keystone modifies video only; audio context comes from the
advancing continuation, not from the original anchor clip.

Earlier builds swapped only the locked target slice and left the previous
clip's slice in the visual guide at that same position. That sent conflicting
appearance context to the model. The guide now uses the original Keystone
slice with the usual visual condition noise augmentation, for both backends.
This correction does not make the entire original clip persistent context:
only its first slice and, when enabled, its Capstone are reused.

The overlap must be at least 5 frames (default 22) and fit in the continuation.
The sampler retains its ordinary video and audio sizes, with **no extra tail
frames**. By default, joining discards starting overlap and preserves the entire previous
clip. `--frames` still means new delivered frames rounded up to a multiple of 17.
For 119 new frames and 22-frame overlap, the sampling window is 141 frames;
the joined output adds only 119 frames.
Audio trimming uses the cumulative timeline to avoid rounding drift.

The front swap is undone and the rear context is removed before sampler output.
No manual tail cut is needed. With overlap replacement enabled, joining instead
replaces the overlap using the sampled window; the source archive remains unchanged.
Saved archives contain only the joined result and can resume normal continuation.
Keep the separate original archive: anchor configuration is not embedded in output.

```c
/* Both generations must have completed with latent retention enabled. */
slopfab_request_set_continuation_generation(request, previous, 22);
slopfab_request_set_keystone_generation(request, original, 1, 4);
/* File alternative: snapshot is owned immediately. */
slopfab_request_set_keystone_file(request, "original.safetensors", 1, 4);
/* capstone=0 selects front only; clear removes both anchors. */
slopfab_request_clear_keystone(request);
```

Check all setter statuses. Requests keep their own source ownership after files
are deleted or generation handles destroyed. Failed setters preserve the old
configuration. Replacing or clearing continuation leaves Keystone attached;
without continuation it is dormant. In C++, configure `GenerateRequest::keystone`.

Sources need compatible H3 normalization and matching canvas/geometry. The mode
supports ordinary references and independent audio schedules; it rejects other
ending anchors, bridging, source initialization, imported initial latents,
synthetic generation, Animate, image editing and approximate caches. Capstone
requires attention without VEDA's fixed sequence predictor layout.

This is fixed appearance anchoring, not a drift detector. It can influence poses
and composition as well as color; Late Lock reduces early constraint influence
but is not a guarantee of preserved motion. Temporal VAE context can affect
decoded boundary pixels even when retained source latents are unchanged.
Visual quality needs evaluation on the intended prompts and weights.

Host tests cover matching Keystone guide/target slices, persistent anchors, delayed
activation, thirty joined extensions, source preservation and stereo trimming.
CUDA/Vulkan synthetic sampler tests cover
delayed context with unequal audio/video schedules and restoration before output.
The real-weight DLL smoke test checks Keystone influence on new-video predictions
at full target noise, identical pre-Capstone predictions against front-only Keystone,
unchanged sampler lengths, and retained/file source parity.
It uses tiny synthetic prompt inputs, not a visual quality benchmark:

```sh
python tools/latent_end_anchor_smoke.py build/Release/slopfab.dll . cuda --keystone
python tools/latent_end_anchor_smoke.py build/Release/slopfab.dll . vulkan --keystone
```

## Source-initialized middle (experimental, C API 1.41)

To initialize new video from the previous clip's appearance, add
`--continuation-source-noise 0.7`. This works with ordinary continuation and with
an optional latent or image ending anchor:

```sh
slopfab video generate --continue-from first.safetensors --end-anchor-latents ending.safetensors --continuation-source-noise 0.7 --frames 119 --prompt "One uninterrupted tracking shot following the same cyclist" --out joined.mp4 --save-latents joined.safetensors
```

The generated video's initial state is `(1 - sigma) * source + sigma * noise`.
Here `source` holds the beginning clip's **final packed video latent slice** across
the new interval. It is an appearance prior, not motion extrapolation or a decoded
frame repeated through the VAE. All work uses retained normalized latents.
The video schedule starts at the selected noise strength, then follows the
existing lower-sigma grid to zero. Audio keeps its original full-noise schedule;
the previous soundtrack is not repeated into the new interval. Video/audio updates
are interleaved using their actual schedule lengths, so this is not necessarily a
speed optimization.

Strength must be in `(0,1]`: lower values retain more of the source prior but can
produce frozen or repetitive motion; `1` uses fresh noise. The mode is off by
default. It always locks the starting video/audio context and, when supplied, the
latent ending context. Source clips remain preserved in the joined result.
This may help continuity, but reduced shot changes have not been established by
a visual quality benchmark.

```c
/* Attach a retained beginning and optionally an ending as usual. */
slopfab_request_set_continuation_generation(request, previous_generation, 39);
slopfab_request_set_end_anchor_generation(request, ending_generation, 39);
slopfab_request_set_continuation_source_init(request, 1, 0.7f);
/* Disable explicitly; clearing continuation also disables it. */
slopfab_request_set_continuation_source_init(request, 0, 1.0f);
```

Check every setter's return status; 39-frame contexts must fit their sources.
The mode may be configured before attaching the beginning, but planning requires
that source. Clearing only the ending keeps source initialization enabled for
ordinary continuation. In C++, set `GenerateRequest::continuation_source_noise`
to a positive strength, or zero to disable. CUDA and Vulkan are supported with
standard H3 sampling schedules. Fixed/distilled grids, approximate caches,
synthetic generation, and imported initial-latent overrides are rejected.

The real-weight smoke test checks source preservation, repeatability, changed new
video at partial strength, the exact fresh-noise endpoint, and further continuation:

```sh
python tools/latent_end_anchor_smoke.py build/Release/slopfab.dll . cuda --source-noise 0.7
python tools/latent_end_anchor_smoke.py build/Release/slopfab.dll . vulkan --source-noise 0.7
```

## Retained latent ending anchor (C API 1.40)

Generate an ending segment first and retain its normalized video **and audio**
latents. A latent ending anchor generates a lead-in before that segment while
preserving the entire ending in the returned clip. No source VAE re-encoding is
needed, and no editable margin is removed from the source.

```sh
slopfab video generate --end-anchor-latents ending.safetensors --frames 119 --prompt "The cyclist approaches the lake and slows down" --out complete.mp4 --save-latents complete.safetensors
```

Here `--frames` means **new lead-in frames**, excluding the retained ending.
It rounds up to a multiple of 17. With a 22-frame ending and 119 new frames,
the output has 141 frames. The canvas is inherited from the ending; an explicit
resolution must match. Sources must be completed H3 videos of at least 22 frames.

The default `--end-anchor-context 22` uses the ending's **opening** 22 frames as
fixed temporal guidance and locked target context. Context must be `17*k+5`
frames, at least 5, and fit inside the ending. Only that context enters the
sampling window; all source latents are copied unchanged into the joined result.
The same initial-noise constraint used for overlap locking protects both video
and stereo audio throughout sampling.

For the next clip, generate another clean ending independently and combine it
with ordinary continuation:

```sh
slopfab video generate --continue-from complete.safetensors --end-anchor-latents next-ending.safetensors --frames 119 --prompt "The cyclist walks the bicycle along the shore" --out joined.mp4 --save-latents joined.safetensors
```

This returns `previous clip + new gap + ending clip`. With two sources, the gap
rounds up to `17*k+12` (minimum 12), as in a zero-margin bridge; 119 requested
frames therefore becomes a 131-frame gap. Both source clips are retained in
full. `--overlap-frames` chooses the beginning's tail context independently of
`--end-anchor-context`. Both contexts are always locked in this mode, even
without `--lock-overlap`. Clear the ending anchor to resume ordinary forward
continuation from the joined result.

The DLL accepts retained generations directly:

```c
/* Enable before generating the independent ending; wait for it to complete. */
slopfab_request_set_retain_latents(ending_request, 1);

/* On the lead-in request, after ending_generation has completed successfully: */
slopfab_request_set_end_anchor_generation(request, ending_generation, 22);
slopfab_request_set_frames(request, 119);
slopfab_request_set_retain_latents(request, 1); /* allow continuing the result */

/* Optional: attach a completed previous clip to generate a gap between them. */
slopfab_request_set_continuation_generation(request, previous_generation, 22);

/* File alternative; reads and owns the archive immediately: */
slopfab_request_set_end_anchor_file(request, "ending.safetensors", 22);

/* Removes only the latent ending; continuation and ordinary references remain. */
slopfab_request_clear_end_anchor_latents(request);
```

Check each return status. Requests retain ownership after a source generation
is destroyed or an archive is deleted; a failed setter leaves the old source
attached. Clearing continuation leaves the latent ending attached. In C++, use
`GenerateRequest::end_anchor_latents` and `end_anchor_context_frames`.

CUDA and Vulkan support this with FL2VA weights, or compatible Ref2VA weights
when also using ordinary references. Use matching source canvases, latent
geometry and compatible H3 VAE normalization. It cannot be combined with an
image ending anchor, explicit latent bridge, imported-video transitions,
still images, Animate, pinned audio, initial latents or approximate caches.

Source latent values are preserved exactly. Decoded boundary pixels can vary
with the VAE's temporal context, and the generated interval and motion seam
still depend on the model and prompt. This does not guarantee degradation-free
generation. Audio from the ending is retained too; this is not a video-only
anchor.

The real-weight DLL smoke test covers a retained ending, lead-in generation,
continuation to a second ending with unequal context sizes, source-handle
destruction, file deletion after attachment, exact source-region preservation,
and further ordinary continuation:

```sh
python tools/latent_end_anchor_smoke.py build/Release/slopfab.dll . cuda
python tools/latent_end_anchor_smoke.py build/Release/slopfab.dll . vulkan
```

These are small plumbing tests using a synthetic embedding, not visual quality
benchmarks. Host tests additionally check temporal alignment, stereo clock
rounding, suffix-only constraints, rejection and zero-margin bridge equivalence.

## Ending image anchor (C API 1.39)

Use `--end-anchor` to guide a clip toward a clean ending image, including when
continuing an existing clip:

```sh
slopfab video generate --continue-from first.safetensors --frames 119 --lock-overlap --end-anchor ending.png --prompt "The cyclist slows down and stops beside the lake" --out extended.mp4 --save-latents extended.safetensors
```

It also works without `--continue-from`. The anchor is resized with Lanczos to
the target canvas (matching aspect ratios avoids stretching), encoded by the
image VAE and included in Qwen's image presentation after ordinary image
references. Its fixed conditioning rows share the target spatial grid and the
FL2VA last-image rotary time. With continuation, that time is relative to the
sampling window, including its hidden overlap, so it lands at the new ending.

This is conditioning, not exact final-pixel replacement or a locked target latent.
It can help guide the ending but does not guarantee image fidelity, higher
quality, or seamless motion in the following clip. The overlap lock independently
constrains the beginning. Retain/save the generated latents to continue again;
an anchor is request configuration and is not stored in the latent archive.

Both CUDA and Vulkan support the anchor with FL2VA weights, or compatible Ref2VA
weights when using ordinary references. It needs image-encoder VAE weights and,
unless supplying a captured embedding, a vision-capable Qwen encoder. Captured
embeddings must include `text_token_tags` and should represent the same prompt
and image inputs. Still images, Animate, imported-video transitions, latent
bridging, pinned target audio, and synthetic-latent decoding are not supported
with an ending anchor.

```c
slopfab_request_set_end_anchor(next_req, "ending.png");
/* NULL or an empty string clears it. The setter copies the path. */
slopfab_request_set_end_anchor(next_req, NULL);
```

The C++ field is `GenerateRequest::end_anchor_path`. Clearing continuation leaves
the anchor attached, and clearing the anchor leaves continuation attached.
Changing the anchor's pixels or target canvas invalidates its cached encoding
and prompt conditioning; changing duration recomputes its temporal placement.

The temporal placement follows the upstream
[FL2VA layout](https://github.com/huggingface/diffusers/blob/c419dac0152186060246c93a095bc1bfaea342b3/src/diffusers/modular_pipelines/minimax_h3/before_denoise.py).

## Locking the overlap (experimental)

Add `--lock-overlap` to constrain the target overlap during sampling:

```sh
slopfab video generate --continue-from first.safetensors --overlap-frames 22 --lock-overlap --frames 119 --prompt "The cyclist keeps riding" --out extended.mp4
```

The default remains conditioning only. With locking enabled, the source tail
is still provided as conditioning, and the corresponding target video and
stereo audio prefixes are also restored before the first transformer call and
after each update. At noise level `sigma`, the constraint is
`(1 - sigma) * source + sigma * initial_noise`. The initial noise is captured
once per run; it is not redrawn at each step. At terminal zero, the overlap is
exactly the source. Only overlap values are replaced; the new suffix remains
free to generate. Joining still discards the sampled overlap and preserves the
original source latents.

This works on CUDA and Vulkan, with their supported samplers and with independent
audio step counts. Each modality follows its own noise schedule. Approximate
step, block and MotionCache reuse are rejected while locking is enabled.
Vulkan currently transfers target latents to the host to apply the constraint,
so enabling it adds transfer overhead.

The option is intended to reduce mismatches at the transition, but visual
quality has not been established by the numerical tests. It cannot guarantee
constant exposure or remove differences caused by VAE temporal context or by
splicing separately decoded clips. Prefer the full joined output when checking
the boundary. As with ordinary continuation, the overlap comes from the **tail
of the supplied archive**; branching from its beginning requires a correctly
cropped source archive.

In C++, set `GenerateRequest::continuation_lock_overlap = true`. C API 1.23
adds a setter without changing public struct layouts:

```c
slopfab_request_set_continuation_file(next_req, "first.safetensors", 22);
slopfab_request_set_continuation_lock_overlap(next_req, 1); /* enable */
/* slopfab_request_set_continuation_lock_overlap(next_req, 0); disables it */
```

The setter accepts only 0 or 1 and may be called before attaching the source.
Planning requires a continuation source when enabled.
`slopfab_request_clear_continuation` also disables overlap locking.

## Bridging retained clips (C API 1.26, experimental)

A latent bridge connects two independently generated clips without decoding and
re-encoding their conditioning. It generates a gap and replaces an editable tail
of the left clip and an editable head of the right clip. The rest of each source
is retained exactly in latent space. The full joined timeline is decoded together.

```sh
slopfab video generate --bridge-from left.safetensors --bridge-to right.safetensors --frames 46 --bridge-left-margin 17 --bridge-right-margin 34 --bridge-context 22 --reference-image original-subject.png --prompt "The same subject continues walking, with the camera maintaining its direction" --out joined.mp4 --save-latents joined.safetensors
```

Use compatible Ref2VA weights when attaching ordinary references. Image, video,
audio and refmod references can accompany the two temporal guides. Use the same
original references for each anchor generation and each bridge; a generated tail
alone is not a persistent identity reference. References attached to a C API
request survive endpoint replacement and clearing the bridge. Archives contain
latents and provenance, **not** reference assets: a new request must attach them.

The frame settings have distinct meanings:

| Setting | Meaning |
| --- | --- |
| `--frames` | Added gap duration, rounded **up to `17*k+12`**, minimum 12 frames |
| `--bridge-left-margin` | Left tail to regenerate; nonnegative multiple of 17, default 17 |
| `--bridge-right-margin` | Right head to regenerate; nonnegative multiple of 17, default 17 |
| `--bridge-context` | Preserved context on each side; `17*k+5`, minimum 5, default 22 |

These alignments keep both sources on H3's nonuniform temporal grid. Each source
must have enough frames for its margin **plus** the context. Zero margins are
allowed. For two 124-frame sources, a 46-frame gap and margins 17/34 produce a
294-frame joined output. Sampling covers 141 frames: 22 context + 17 editable
tail + 46 gap + 34 editable head + 22 context. Margins replace source content;
they do not add to the delivered duration. `--dry-run` reports the resolved gap,
margins, sampling window and joined duration.

Both video and stereo audio contexts are constrained before sampling and after
every update using `(1-sigma)*source + sigma*initial_noise`, as with overlap
locking above. The two contexts are also supplied as temporal conditioning. Only
the middle is free to generate. Original context values, rather than the sampled
copies, are used in the joined output. Audio is sliced per channel; the generated
interval absorbs fractional 24 fps / 40 Hz clock rounding so retained audio is
not resampled. This preserves the cumulative duration without requiring that
independently generated audio have matching rhythm or speech.

In the DLL, enable retention before generating both anchors, then attach them to
a request carrying the original references:

```c
/* Check every status in production code. left_gen/right_gen must have completed. */
slopfab_request_set_latent_bridge_generations(bridge_req, left_gen, right_gen,
                                             17, 34, 22);
slopfab_request_set_frames(bridge_req, 46);
slopfab_request_set_retain_latents(bridge_req, 1);
slopfab_request_set_save_latents(bridge_req, "joined.safetensors");
/* Endpoint ownership has been retained; these handles may now be destroyed. */
slopfab_generation_destroy(left_gen);
slopfab_generation_destroy(right_gen);
```

`slopfab_request_set_latent_bridge_files` accepts two saved archives and the same
three frame settings. It loads both snapshots immediately. Both setters are
atomic on failure. `slopfab_request_clear_latent_bridge` releases the endpoints
without removing original references. Reuse the request and replace its endpoints
to keep those references across a sequence of bridges. In C++, set
`GenerateRequest::bridge` to a `LatentBridge` containing shared immutable clips.

The sources must have matching canvas/geometry and compatible VAE normalization.
Use the same VAEs throughout; path metadata is not proof of weight identity.
Continuation, imported-video transitions, still-image editing, Animate, pinned
audio, initial-latent overrides and approximate caches cannot be combined with
latent bridging. CUDA and Vulkan share planning, constraints and joining; Vulkan
currently applies constraints through host transfers. Plan latent counts describe
the sampling window; output frame counts describe the full joined clip.

This is a constraint and assembly mechanism, not a guarantee of identity or
smooth motion. Contradictory anchor actions can still require different anchors
or wider editable margins. Temporal VAE context can change decoded pixels near
the replaced regions even when the retained latents are exact.

## DLL (C API 1.9)

For automatic saving, configure the request before generation:

```c
slopfab_request_set_save_latents(req, "first.safetensors");
```

For a later process or a saved project, load an archive into a new request:

```c
slopfab_request_set_continuation_file(next_req, "first.safetensors", 22);
slopfab_request_set_frames(next_req, 119); /* new frames */
slopfab_request_set_save_latents(next_req, "extended.safetensors");
```

The setter loads an owning snapshot immediately. The file may then be moved,
deleted, or overwritten. A failed attachment leaves the previous source intact.

To hand off latents without disk I/O, enable retention **before starting** the
first generation. Once it succeeds:

```c
/* Before slopfab_generation_start: */
slopfab_request_set_retain_latents(req, 1);

/* After first_gen has completed successfully: */
slopfab_request_set_continuation_generation(next_req, first_gen, 22);
slopfab_request_set_frames(next_req, 119);
slopfab_request_set_retain_latents(next_req, 1); /* if extending this one later */
slopfab_generation_save_latents(first_gen, "first.safetensors"); /* optional */
slopfab_generation_destroy(first_gen); /* next_req retains shared ownership */
```

Check every returned status in application code. Retention defaults off. Access
to retained latents requires a successful, completed generation; running and
failed generations return their corresponding status. Clear continuation with
`slopfab_request_clear_continuation`. Passing NULL or an empty path to
`slopfab_request_set_save_latents` disables automatic saving.

The existing `slopfab_output` remains unchanged: it contains the **full joined**
video and audio. `slopfab_plan.aligned_frames` and `duration_seconds` describe that
full output. Its latent dimensions and sequence counts describe the bounded
sampling window (including the hidden overlap), for estimating inference costs.
`slopfab_describe_plan` reports both lengths explicitly. No FFmpeg is needed by
these DLL operations.

## Archive format and limitations

`--save-latents` writes a safetensors archive with `video_rows [V,96]` and
`audio_rows [2*A,32]`, both F32. Metadata identifies `h3-av-v1`, dimensions, frame
count, 24 fps, whether sampling ran, and the most recent model/VAE paths. Paths
are provenance, not embedded weights or cryptographic model identities. Use the
same VAE normalization when reusing an archive. Saves use a temporary sibling
file and replace the destination after writing succeeds. Create the destination
directory first. To move archives to another machine, `slopfab video pack-latents`
stores a whole chain in a fraction of the space; see [latent packing](latent_packing.md).

Saving happens after sampling/joining and before decoding, so a later decoder
failure can still leave a usable saved archive. Latents are also saved when the
audio decoder is omitted, since the model still generates audio latents.
Still-image and diagnostic synthetic runs can be saved, but cannot be used as
video-continuation sources.

`--dump-latents` remains the diagnostic dump of the **sampling window**, without
continuation metadata. Old dumps cannot be passed to `--continue-from` because
their canvas/timeline cannot be recovered reliably. `--init-latents` still
replaces initial noise and cannot be combined with continuation.

At 1344x768, a roughly 15-second clip occupies about 41.6 MB in this format.

## Validation

Latent-bridge host tests cover temporal-grid alignment, asymmetric and zero
margins, exact retained video/stereo regions, audio clock rounding, both boundary
constraints, and guide coordinates alongside ordinary references. CLI and C API
tests cover invalid combinations, file snapshot ownership, and persistent
references. Sampler tests exercise two-sided constraints and unequal audio/video
schedules on CUDA and Vulkan using small fixtures.

An additional real-weight test exercises two retained generation handles, source
handle destruction, file handoff, original reference retention and joined decoding:

```sh
python tools/latent_bridge_smoke.py build/Release/slopfab.dll . cuda
python tools/latent_bridge_smoke.py build/Release/slopfab.dll . vulkan
```

This uses tiny synthetic prompt/reference inputs with real model weights. It is
a plumbing check, not a perceptual benchmark. It requires enough available GPU
memory for the local Ref2VA and VAE checkpoints.

Host tests cover archive roundtrips and rejection, owning snapshots, guide
coordinates/timesteps, stereo tail selection, overlap removal, and thirty
successive extensions without cumulative audio rounding drift. The real-weight
DLL smoke test covers automatic and explicit saving, an in-memory handoff, a
file handoff after deleting the source file, and finite joined video/audio:

```sh
python tools/continuation_smoke.py build/Release/slopfab.dll . cuda
python tools/continuation_smoke.py build/Release/slopfab.dll . vulkan
python tools/continuation_smoke.py build/Release/slopfab.dll . cuda --end-anchor
python tools/continuation_smoke.py build/Release/slopfab.dll . vulkan --end-anchor
```

The CUDA and Vulkan smoke runs both passed with 22, 39, and 56 joined frames.
This deliberately uses a tiny canvas and one model evaluation to validate
plumbing. It does not measure continuation quality at normal generation settings.
The anchored variant checks that changing only anchor pixels changes generated
video latents, then continues twice with the beginning overlap locked. Host
tests also cover endpoint coordinates, cache invalidation, FL2VA eligibility,
invalid mode combinations, and the C API setter/clear lifecycle.
The temporal-guide approach follows the native H3 guide formulation described
in [ComfyUI's H3 model](https://github.com/Comfy-Org/ComfyUI/blob/master/comfy/ldm/minimax/model.py)
and the [guided continuation workflow](https://github.com/ttulttul/ComfyUI-Minimax-H3-Continuation).
