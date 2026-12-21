# Agent CLI

Run `slopfab update` to download and install the latest stable public release from
[`bitti-ai/slopfab`](https://github.com/bitti-ai/slopfab/releases/latest).
`slopfab update --check` reports availability without downloading the package.
Updates verify an Ed25519 signature against the public key embedded in the
executable, then verify the ZIP against the signed SHA256 and size. They replace both
platform executables and the bundled `download`/`licenses` mods beside the running
executable. Weights, projects, settings, other mods and separately installed DLLs
are preserved. The installation directory must be writable.

Windows returns `status: "scheduled"`; a hidden helper completes installation
after the original process exits. Read `.slopfab-update-result.json` beside the
executable for `installed` or `failed` (also included in the next successful
`update --check`). Linux installs before returning. Replaced files remain in
`.slopfab-update-*/backup`; a failed replacement restores them automatically.
Close other running slopfab processes before updating on Windows. No public
release, an unavailable package, or a missing
or mismatched signature/checksum causes an error without replacing the installation.

Automatic updates are enabled by default. After a regular CLI command finishes,
Slopfab launches a hidden background check at most once per UTC calendar day and
installs a newer release using the same signed updater. It does not restart the
foreground command or add output to its JSON response. This runs when the CLI is
used, not as a scheduled service while Slopfab is closed. Settings commands,
explicit update commands and internal workers do not schedule another check.

Global settings store the last attempt as `last_update_check: "YYYY-MM-DD"`.
The date is reserved under the settings lock before launching, so simultaneous
commands cannot start duplicate checks. Failed attempts also count for the day;
`slopfab update` and `slopfab update --check` always allow an immediate retry and
record their attempt. Background results and errors go to `auto-update.log`
beside the settings file; Windows installation outcomes remain in the status
file described above. An update may fail if another process still holds the
installation open.

Use `slopfab settings set auto_update false` to disable automatic updates or
`slopfab settings set auto_update true` to enable them. Removing `auto_update`
restores the default. `SLOPFAB_NO_AUTO_UPDATE=1` suppresses background checks for
automation/tests without changing saved settings. `--config` and `SLOPFAB_CONFIG`
select the same settings file for the foreground command and its updater.

Release maintainers: publish the bundle made by `tools/package_bundle.py` as
`slopfab-VERSION-windows-linux-x64.zip` on a stable `VERSION` or `vVERSION` release.
Build with the matching `VERSION` file. GitHub must expose the uploaded asset's
`sha256:` digest; old assets without a digest need to be uploaded again.
Upload the matching `.zip.sig` asset as well; see [release signing](release-signing.md).
`--check` also authenticates release metadata, but does not download/hash the ZIP.

Media commands are grouped by task. Use `slopfab help video`, `slopfab help audio`
or `slopfab help image`, then `slopfab help video syncnet`, for example.

| Group | Commands |
| --- | --- |
| `video` | `generate`, `frames`, `syncnet`, `upscale`, `upscale-latents`, `decode`, `compare`, `pack-latents`, `unpack-latents` |
| `audio` | `generate`, `render`, `retake`, `extend`, `master`, `edit`, `analyze`, `abc`, `transcribe`, `separate` |
| `image` | `generate`, `upscale` |
| `motions` | `render`, `frame` |
| `jobs` | `submit`, `status`, `wait`, `cancel`, `worker` |
| `models` | `list`, `inspect`, `compare`, `prepare-lora` |
| `conditioning` | `tokenize`, `encode-text`, `encode-refmod`, `bundle-refmods` |
| `system` | `doctor`, `devices`, `capabilities`, `version` |
| `requests` | `run`, `validate`, `schema` |
| `remote` | Host management and `fetch` |

Old root spellings are no longer accepted.

Use `requests run --request FILE` for shared generation requests. Media-specific
commands such as `image generate` still enforce their task. Update existing scripts
and saved command recipes to use these spellings.

Image and video
upscaling share the same implementation. The root `motions` command renders both
animations (`render`) and stills (`frame`). See [SyncNet](syncnet.md) for automatic
face tracking and lip synchronization analysis.

Run `slopfab` with no arguments for a short introduction. Startup first suggests
installing the NVIDIA CUDA Toolkit when NVIDIA hardware is present without a
compatible installation, then installing FFmpeg if it is absent from PATH and
the executable directory. It shows only the first missing prerequisite; rerun
after installation to get the next instruction. If no weight paths are configured,
startup asks the agent to request a path from the user and save it with
`slopfab settings set weight_paths PATH`. Normal instructions resume once configured. Explicit help and commands remain
accessible. FFmpeg remains an external conversion tool, not a linked dependency. Every command accepts
`--help`; add `--agent` for machine-readable help and responses. The DLL's C ABI
is unchanged. CLI requests, jobs, output policy, and configuration are separate
from DLL generation.

Each `--agent` invocation in a working directory creates `AGENTS.md` if missing
or replaces it when the bundled version is newer. The first line contains only
a positive integer version, starting at the first character. Unversioned and
empty files count as version 0 and are overwritten. Equal or newer versions are
preserved, including local edits; bump the bundled version when changing the
template to distribute an update. Its compact instructions establish the creative
brief (including prompt-review versus immediate execution, aspect ratio,
resolution and duration), suggest scene-appropriate
generation/continuation practices, and cover projects, filenames, previews and
edits. Command syntax is discovered through CLI help. The
same text appears once in the first JSON response after creation or upgrade as
`agent_context: {path, instructions}`; the requested command still runs normally.
Subsequent launches at the same version do not rewrite or repeat it. Updates
are locked and published atomically; symlinks and non-regular files are preserved.
Project review links are presented as absolute `file://` URLs for terminal use.
This is per working directory, independent
of the global config, and does not run for ordinary non-agent launches or
background workers. The embedded source is [templates/AGENTS.md](../templates/AGENTS.md).

For generation requests, start with `slopfab projects create NAME` and pass
`--project NAME` to generation. Projects provide an offline review page with
copyable agent edit prompts, saved recipes, clip relationships and explicit
filename rules. See [projects](projects.md) or `slopfab help projects`.
For review-page content, edit only the project's `project.json`, then run
`slopfab projects update NAME` to build `output/NAME.html` from the bundled
template. Never edit the generated HTML or its layout. Project generation and
media registration rebuild the page automatically whenever new results are added.

Before writing prompts, retrieve the matching [model prompting guide](prompting.md)
with `slopfab prompts list` and `slopfab prompts get MODEL USE_CASE`.
`prompts select` chooses by reference roles, including H3 first/last frames, image
edits/layouts and instrumental music. Guides are embedded and work offline without
weights or a GPU. They return templates, examples, local limits and source links;
generation continues to use exactly the prompt supplied by the caller.

```sh
slopfab system capabilities
slopfab models list
slopfab system doctor
slopfab requests schema
slopfab image generate --prompt "A red apple" --seed 42 --out apple.png
slopfab video generate --prompt "A cat playing piano" --duration 5 --out cat.y4m
slopfab audio generate --prompt "Gentle piano" --duration 10 --out piano.wav
```

Image defaults to Krea 2, video to H3, and music to YuE2. `--model` selects a
family or configured alias. H3 also supports `image generate --model h3`.
Models still require compatible local weights and a supported GPU. No command
downloads weights automatically; an installed [executable mod](mods.md#executable-commands)
can provide a download command. `system capabilities` reports compiled support; `system doctor` probes
available devices. `models list` reports files, which does not prove checkpoint
compatibility or that inference fits in memory.

To [compose once and render with different models](music-models.md#compose-once-and-render-to-wav),
run `slopfab audio generate --model ace_music_v1_flash --prompt "Gentle piano" --dump-latents piano.safetensors`.
Omit `--out` to skip audio rendering. Then run
`slopfab audio render --composition piano.safetensors --renderer yue2 --out piano.wav`.

To keep an ACE opening and compose a new ending, run
`slopfab audio retake --composition piano.safetensors --at 12 --seed 43 --out take2.wav`.
The agent plan reports `music_mode` as `retake` and the actual cut in
`retake_frame` and `retake_seconds`. See [ACE retakes](music-models.md#retake-an-ace-music-ending).

For a YuE2 composition, `slopfab audio extend --composition song.safetensors --duration 60 --out longer.wav`
keeps the song and continues up to 60 seconds total. The plan reports `music_mode`
as `extend` and the retained length in the same cut fields. YuE2 also supports
`audio retake --at` with an optional new total duration.
See [YuE2 edits](music-models.md#extend-or-retake-a-yue2-song).

For [song mastering](mastering.md), measure the mix with `slopfab audio analyze piano.wav`.
Run `slopfab audio master piano.wav --template natural --lufs -14 --out piano-master.wav`
or use `audio edit` to start with every stage bypassed. With `--agent`, the result
includes `data.input`, `data.output`, `data.target_met` and reusable `data.settings`.
Use `--dry-run` to inspect the proposed master without saving audio.

For [speech synthesis](tts.md), run `slopfab tts --text "Hello there." --out speech.wav`.
Use `slopfab help tts` for script files, speaker tags, voice references and sampling options.

For [vocal and stem separation](separation.md), use `slopfab audio separate FILE
--model MODEL.safetensors --out DIRECTORY`. HTDemucs selects CUDA, Vulkan or
CPU automatically. Pass `--backend` to require one and check `data.backend`
for the selected device backend. The default writes drums, bass, other and vocals.
`--two-stems vocals` writes vocals and an instrumental track. Discover options with `slopfab help audio separate`.

To attach a soundtrack to a driving video, use `--reference-video clip.y4m
--driving-audio clip.wav`. Add `--preserve-driving-audio` to pin it as target
audio. JSON requests use `driving_audio`; [reference media](reference_media.md#cli-adapter)
documents format validation, trim/pad behavior and recipe provenance.

Use `slopfab run workflow.js -- ARGS` for [embedded JavaScript workflows](scripting.md).
The `slopfab` host API handles files, HTTP, subprocesses (including FFmpeg), and
all CLI operations through `slopfab.cli(args)`. `capabilities.data.scripting`
describes the runtime; `mod_commands` advertises installed command extensions.
Scripts can return structured results directly without external Python or batch
scripts. QuickJS is statically linked only into the executable; DLL dependencies
and the C ABI are unchanged.

`slopfab motions render|frame SCRIPT.js --out FILE` runs JavaScript vector
animations called [Motions](motions.md), using embedded ThorVG. Export PNG/SVG
stills, MP4/MOV/WebM video, or use `--over VIDEO` and optional `--audio WAV` to
layer graphics over generated footage. `capabilities.data.motions` describes
formats and dependencies. ThorVG is linked only into the executable.

## Requests and validation

```json
{
  "schema_version": 1,
  "task": "video",
  "model": "h3",
  "prompt": "A cat playing piano in warm lamplight",
  "duration_seconds": 5,
  "resolution": {"width": 512, "height": 512},
  "seed": "42",
  "output": {"path": "artifacts/cat.y4m", "format": "y4m", "overwrite": false},
  "deadline_seconds": 600,
  "options": {"steps": 20}
}
```

```sh
slopfab requests validate --request request.json
slopfab requests validate --request request.json --check-ready
slopfab requests run --request request.json
```

`--request -` reads one UTF-8 JSON object from stdin (maximum 16 MiB). Prompts
and lyrics may contain newlines and Unicode. Seeds are decimal strings covering
the full unsigned 64-bit range. Unknown fields, duplicate JSON keys, and NUL
characters are rejected. Request-file paths and reference/output paths are
resolved against the invocation's working directory. Jobs retain that directory.
For project generation, a relative output path is instead relative to the
project folder. Use top-level `project`, `project_item` and `output_directory`
fields in JSON requests.

A request cannot be combined with generation flags. `--dry-run` and
`--check-ready` are allowed alongside it. Global `--agent`, `--config`, and
`--jobs-dir` also remain available. Ordinary flags retain last-value-wins
behavior; incompatible controls such as duration and frame count are rejected.

`options` holds advanced generate flags without the `--` prefix. Use booleans
for switches, numbers/strings for values, arrays for repeatable options, and
objects for inline JSON settings. Top-level fields cannot be overridden through
`options`. `requests run --help` lists the supported advanced controls. For ordered
reference/adapter settings, prefer these explicit lists:

```json
{
  "references": [{"type": "image", "path": "character.png"}],
  "loras": [{"path": "adapter.safetensors", "strength": 0.8}]
}
```

Reference types are `image`, `video`, `audio`, and `refmod`. They remain subject
to the selected model's compatibility rules. Use `lyrics` for music lyrics.

Validation resolves dimensions, frame alignment, duration, seed, output path,
and sampling settings without loading GPU weights. It may read checkpoint
headers and reference/latent files. `--check-ready` additionally checks required
checkpoint files. It does not promise sufficient VRAM or successful execution.
Music duration is a ceiling; generated audio can end earlier. Video duration is
aligned to the model's supported frame grid. Results report actual media length.

## Agent protocol

`--agent` reserves stdout for UTF-8 newline-delimited JSON. Diagnostics go to
stderr, including messages from the inference libraries. Flush and parse each
line independently; do not parse diagnostic text. Each generation or ordinary command emits exactly
one terminal `result`, `error`, or `help` event. Generation may first emit
`started`, `progress`, and `artifact` events. Every event has `schema_version: 1`.
Older inspection/conversion commands wrap their textual result in `text`.
A foreground `jobs worker --agent` streams multiple jobs; each job has its own
terminal event and `job_id`. Worker diagnostics are saved in `worker.log`.

Progress contains a stage, completed/total counts when known, and elapsed
seconds. Counts are stage-local, not an overall percentage. Events are rate
limited; long GPU operations can leave gaps. A completed sample is reported
with absolute artifact paths, MIME types, byte lengths, media dimensions or
sample rate, resolved plan/seed, and elapsed time. Batch errors retain earlier
results. Treat the final result as authoritative; a progress stage named
`finished` alone is not a success acknowledgement.

Errors contain `code`, `message`, `field` when known, and `retryable`.

| Exit | Meaning |
| --- | --- |
| 0 | Command succeeded; inspect job state for `jobs status`/`jobs wait` |
| 1 | Generation, worker, or other runtime failure |
| 2 | Invalid request or idempotency conflict |
| 3 | Missing/ambiguous model or missing input |
| 4 | Unsupported capability |
| 5 | Out of memory |
| 6 | Output failure/collision |
| 7 | Busy GPU/store or full queue; retry later |
| 8 | `jobs wait` timed out; the job continues |
| 124 | Generation deadline exceeded |
| 130 | Cancelled |

Ctrl+C and `--deadline SECONDS` request cooperative cancellation. Cancellation
is checked at runner callbacks; it cannot interrupt an executing GPU kernel.
It may also be delayed during model loading or media writing. `jobs cancel JOB_ID`
does not kill a process. Poll status until terminal. Retries do not automatically
reduce quality, change backends, or resume partial diffusion.

## Native media

Neither executable nor DLL requires FFmpeg. Native outputs are PNG (RGB8),
optional PPM, Y4M video, and WAV audio. PNG uses lossless stored DEFLATE blocks;
files are larger than compressed PNGs. Video and its soundtrack are separate
files with the same stem. MP4/MP3 output paths are rejected before inference.

Output directories are created as needed. Default paths use a random run
directory. Existing files are refused unless `--overwrite` is selected. CLI
generation reserves output names and writes media to temporary sibling files
before publishing each completed artifact. Multi-file delivery is not one
filesystem transaction: an error can leave already published artifacts, which
are included in the partial result. Stale `.slopfab-reserved` directories after
a forcibly killed process require inspection and removal before reusing a path.

Use a separately installed FFmpeg yourself, for example:

```sh
ffmpeg -i cat.y4m -i cat.wav -c:v libx264 -pix_fmt yuv420p -c:a aac cat.mp4
```

Reference video input is progressive, limited-range BT.709, 8-bit 4:2:0 Y4M;
reference audio is mono/stereo PCM16/24/32 or float32 WAV. Convert compressed
inputs externally. Y4M has no soundtrack; pass audio separately when supported.
Native reference durations retain the existing 2–15 second limit. Decoded video
input is bounded at 2 GiB; WAV chunks at 256 MiB. Windows uses WIC for still
images; Linux uses libpng/libjpeg. `video upscale` accepts native images/Y4M and writes
PNG/PPM/Y4M; its native video reader currently buffers the clip within that bound.

## Configuration

Use `--config FILE`, `SLOPFAB_CONFIG`, or the path shown by `system doctor`.
Defaults are `%LOCALAPPDATA%/slopfab/config.json` on Windows and
`$XDG_CONFIG_HOME/slopfab/config.json` (otherwise `~/.config/slopfab/config.json`)
on Linux. The CLI creates this file automatically with `schema_version: 1` and
an empty `weight_paths` list. The DLL does not read or create it.

```sh
slopfab settings get
slopfab settings set weight_paths "D:/models/slopfab" "E:/other-weights"
slopfab settings get weight_paths
slopfab settings remove weight_paths "E:/other-weights"
slopfab settings remove weight_paths
slopfab settings set models.local '{"family":"h3","transformer":"D:/models/h3.safetensors"}'
slopfab settings get models.local
slopfab settings remove models.local
```

`set weight_paths` replaces the list; it also accepts a JSON array as one argument.
Paths may be directories or individual checkpoint files. Paths supplied to this
command are resolved against the current working directory and saved as absolute
paths. Relative paths in manually edited configuration resolve against the config
file. Duplicate paths collapse. `remove weight_paths` without paths clears the
list. `models` and `presets` support dotted keys and JSON values. `auto_update`
accepts a JSON boolean; `schema_version` and `last_update_check` are read-only.
Writes are atomic and concurrent updates are serialized.
Existing `weights_directory` configuration migrates to `weight_paths` automatically.

```json
{
  "schema_version": 1,
  "weight_paths": ["D:/models/slopfab"],
  "models": {
    "image-default": {
      "family": "krea2",
      "transformer": "D:/models/krea2.safetensors",
      "text_encoder": "D:/models/qwen3vl.safetensors",
      "vae": "D:/models/qwen_image_vae.safetensors"
    }
  },
  "presets": {
    "product-image-v1": {
      "task": "image",
      "model": "image-default",
      "resolution": {"width": 1024, "height": 1024},
      "options": {"steps": 8}
    }
  }
}
```

Select presets with a JSON request's `preset` field. Explicit request fields
replace preset fields; nested `options` is replaced as a whole. Names can carry
versions so callers can pin a recipe. Discovery searches each configured weight
path and its conventional `transformer/`, `text_encoder/`, and `vae/` subdirectories.
An empty list disables implicit discovery; explicit checkpoint arguments and
model aliases still work. Multiple matching checkpoints are an error; use aliases
or explicit checkpoint paths to disambiguate.

For lower-VRAM H3 text conditioning, model aliases also accept
`clip_projection`, or use `options.clip-projection` in a JSON request. Pair it
with a matching Qwen3-VL-4B/8B `text_encoder`. See [ClipProj setup and supported
scope](clipproj.md). The default 32B path is unchanged.

## Mods

Use `slopfab mods list` to retrieve active workflow names and descriptions, then
`slopfab mods load NAME` to read a selected prompt into agent context. Mods are
`mods/NAME/MOD.md` files with YAML front matter and a Markdown prompt; they can
live beside the settings file, beside the executable, or in the working directory.
`--agent` returns structured metadata and prompt text. See the [mod format and
sharing guide](mods.md) for setup, activation and error handling.

## Persistent jobs

```sh
slopfab jobs submit --request request.json --idempotency-key scene-17
slopfab jobs status JOB_ID
slopfab jobs wait JOB_ID --timeout 60
slopfab jobs cancel JOB_ID
slopfab jobs worker --idle-seconds 60
slopfab jobs worker --stop
```

Submit starts a hidden local worker. One worker owns each store, executes jobs
serially, and reuses a `GenerationSession`. This retains eligible conditioning
and model caches; weights still obey the existing per-stage memory policy.
CLI generation processes also share a per-user GPU lock. The DLL retains its
existing process-local concurrency rules and does not participate in that lock.

`--jobs-dir` selects the store; otherwise it is `jobs/` beside the config.
Capacity is 32 unfinished jobs. Job manifests and `events.ndjson` persist after
the caller exits. Requests are materialized before queuing, including stdin
requests. Reusing an idempotency key with the same arguments, config path and
working directory returns the original job. A different request is rejected.
Keep referenced files and configuration stable until execution completes.

States are `queued`, `running`, `succeeded`, `failed`, `cancelled`, and
`interrupted`. Restarting a worker marks abandoned running jobs interrupted;
it does not rerun them, since some output may already exist. Queued jobs survive
restarts. `jobs worker --stop` exits after the current job; a new submit starts service
again. The worker normally exits after 60 idle seconds. This is a local queue,
not a network service, and does not expose an HTTP endpoint.
