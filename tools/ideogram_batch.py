"""Resumable native Ideogram image/edit evaluation; one isolated process per image."""
import argparse
import ctypes as C
import datetime as dt
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from PIL import Image, ImageDraw

REPO = Path(__file__).resolve().parents[1]

def reference_paths(job):
    if job.get("reference") and job.get("references"):
        raise ValueError("Use either reference or references, not both")
    return job.get("references", []) or ([job["reference"]] if job.get("reference") else [])

def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(path.suffix + ".tmp")
    pending.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
    pending.replace(path)


def worker(job, library):
    dll = C.CDLL(str(library.resolve()))
    handle = C.c_void_p
    def bind(name, args, result=C.c_int):
        fn = getattr(dll, name); fn.argtypes = args; fn.restype = result
        return fn
    error = bind("slopfab_last_error", [], C.c_char_p)
    def check(code):
        if code:
            raise RuntimeError(f"{code}: {error().decode()}")
    class Output(C.Structure):
        _fields_ = [("video", C.POINTER(C.c_float)), ("video_float_count", C.c_size_t),
                    ("channels", C.c_int32), ("frames", C.c_int32), ("width", C.c_int32), ("height", C.c_int32),
                    ("audio", C.POINTER(C.c_float)), ("audio_float_count", C.c_size_t),
                    ("audio_channels", C.c_int32), ("audio_sample_rate", C.c_int32), ("audio_frames", C.c_int64),
                    ("fps", C.c_double)] + [(n, C.c_double) for n in
                    ("seconds_conditioning", "seconds_denoise", "seconds_video_decode", "seconds_audio_decode", "seconds_total")] + [
                    ("steps_computed", C.c_int32), ("steps_skipped", C.c_int32)]
    class Progress(C.Structure):
        _fields_ = [("stage", C.c_int32), ("step", C.c_int32), ("total_steps", C.c_int32), ("elapsed_seconds", C.c_double)]
    last = [None, 0]
    @C.CFUNCTYPE(None, C.POINTER(Progress), handle)
    def progress(event, _):
        e = event.contents
        key = (e.stage, e.step)
        if key != last[0] or time.monotonic() - last[1] > 30:
            print(f"stage={e.stage} step={e.step}/{e.total_steps} elapsed={e.elapsed_seconds:.1f}s", flush=True)
            last[:] = [key, time.monotonic()]
    request = bind("slopfab_request_create", [], handle)()
    generation = handle()
    started = time.monotonic()
    try:
        check(bind("slopfab_request_set_model_family", [handle, C.c_char_p])(request, b"ideogram4.6"))
        set_path = bind("slopfab_request_set_model_path", [handle, C.c_int, C.c_char_p])
        for kind, path in [(0, "transformer/ideogram_4.6_bf16.safetensors"),
                           (1, "qwen3-vl-8b-instruct.safetensors"), (3, "vae/flux2-vae.safetensors")]:
            check(set_path(request, kind, str(REPO / "weights" / path).encode()))
        check(bind("slopfab_request_set_prompt", [handle, C.c_char_p])(request, job["prompt"].encode()))
        check(bind("slopfab_request_set_resolution", [handle, C.c_int, C.c_int])(request, job["width"], job["height"]))
        check(bind("slopfab_request_set_steps", [handle, C.c_int])(request, job["steps"]))
        check(bind("slopfab_request_set_seed", [handle, C.c_uint64])(request, job["seed"]))
        check(bind("slopfab_request_set_attention", [handle, C.c_char_p])(request, b"flash2"))
        check(bind("slopfab_request_set_inference_backend", [handle, C.c_int])(request, 0))
        for reference in reference_paths(job):
            check(bind("slopfab_request_add_reference_image", [handle, C.c_char_p])(request, reference.encode()))
        check(bind("slopfab_generation_start", [handle, handle, handle, C.POINTER(handle)])(
            request, C.cast(progress, handle), None, C.byref(generation)))
        result = bind("slopfab_generation_wait", [handle, C.c_int])(generation, -1)
        if result:
            raise RuntimeError(bind("slopfab_generation_error", [handle], C.c_char_p)(generation).decode())
        out = Output()
        check(bind("slopfab_generation_output", [handle, C.POINTER(Output)])(generation, C.byref(out)))
        assert (out.width, out.height, out.channels, out.frames) == (job["width"], job["height"], 3, 1)
        assert out.steps_computed == job["steps"] and out.audio_float_count == 0
        pixels = np.ctypeslib.as_array(out.video, shape=(out.video_float_count,)).reshape(3, out.height, out.width)
        assert np.isfinite(pixels).all() and pixels.std() > .015, "non-finite or nearly uniform output"
        rgb = np.rint(np.clip(pixels.transpose(1, 2, 0), 0, 1) * 255).astype(np.uint8)
        path = Path(job["output"]); path.parent.mkdir(parents=True, exist_ok=True)
        pending = path.with_suffix(".pending.png")
        Image.fromarray(rgb).save(pending, compress_level=6); pending.replace(path)
        thumb = Image.fromarray(rgb); thumb.thumbnail((512, 512)); thumb.save(path.with_suffix(".preview.jpg"), quality=92)
        metrics = {"elapsed_seconds": time.monotonic() - started, "conditioning_seconds": out.seconds_conditioning,
                   "denoise_seconds": out.seconds_denoise, "decode_seconds": out.seconds_video_decode,
                   "width": out.width, "height": out.height, "steps": out.steps_computed,
                   "rgb_std": float(pixels.std()), "bytes": path.stat().st_size}
        if job.get("reference"):
            with Image.open(job["reference"]) as source:
                before = np.asarray(source.convert("RGB").resize((256,256)), dtype=np.float32)
            after = np.asarray(Image.fromarray(rgb).resize((256,256)), dtype=np.float32)
            metrics["previous_image_mean_absolute_difference"] = float(np.abs(before-after).mean()/255)
        atomic_json(path.with_suffix(".metrics.json"), metrics)
        print(json.dumps(metrics), flush=True)
    finally:
        if generation:
            bind("slopfab_generation_destroy", [handle], None)(generation)
        bind("slopfab_request_destroy", [handle], None)(request)


def contact_sheet(jobs, destination, columns=5):
    valid = [j for j in jobs if Path(j["output"]).with_suffix(".preview.jpg").exists()]
    if not valid:
        return
    cell, label = 320, 52
    sheet = Image.new("RGB", (columns*cell, ((len(valid)+columns-1)//columns)*(cell+label)), "#20242a")
    draw = ImageDraw.Draw(sheet)
    for i, job in enumerate(valid):
        with Image.open(Path(job["output"]).with_suffix(".preview.jpg")) as im:
            im.thumbnail((cell-12, cell-12))
            x, y = (i%columns)*cell, (i//columns)*(cell+label)
            sheet.paste(im, (x+(cell-im.width)//2, y+(cell-im.height)//2))
        draw.text((x+8,y+cell+4), job["id"][:45], fill="white")
    sheet.save(destination, quality=92)


def run(plan_path, library, limit):
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    root = plan_path.parent
    status_path = root / "status.json"
    status = json.loads(status_path.read_text()) if status_path.exists() else {}
    done = 0
    for job in plan["jobs"]:
        path = Path(job["output"])
        if path.exists() and path.with_suffix(".metrics.json").exists():
            saved_job = json.loads(path.with_suffix(".job.json").read_text(encoding="utf-8"))
            if saved_job != job:
                raise RuntimeError("Existing output belongs to a different job: " + str(path))
            metrics = json.loads(path.with_suffix(".metrics.json").read_text(encoding="utf-8"))
            with Image.open(path) as existing:
                if existing.size != (job["width"], job["height"]):
                    raise RuntimeError("Existing image has the wrong resolution: " + str(path))
            status[job["id"]] = {"state": "complete", **metrics}
            continue
        if limit and done >= limit:
            break
        for reference in reference_paths(job):
            if not Path(reference).exists():
                raise RuntimeError("Missing reference image: " + reference)
        path.parent.mkdir(parents=True, exist_ok=True)
        job_path = path.with_suffix(".job.json"); atomic_json(job_path, job)
        status[job["id"]] = {"state": "running", "started": dt.datetime.now(dt.timezone.utc).isoformat()}
        atomic_json(status_path, status)
        print("START", job["id"], flush=True)
        with path.with_suffix(".log").open("w", encoding="utf-8") as log:
            result = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--worker", str(job_path), "--library", str(library)], stdout=log, stderr=subprocess.STDOUT)
        if result.returncode:
            status[job["id"]] = {"state": "failed", "exit_code": result.returncode, "log": str(path.with_suffix(".log"))}
            atomic_json(status_path, status)
            raise RuntimeError("Generation failed: " + str(path.with_suffix(".log")))
        status[job["id"]] = {"state": "complete", **json.loads(path.with_suffix(".metrics.json").read_text())}
        atomic_json(status_path, status); done += 1
        print("DONE", job["id"], status[job["id"]]["elapsed_seconds"], flush=True)
        contact_sheet([j for j in plan["jobs"] if j["group"] == job["group"]], root / (job["group"] + "_contact.jpg"))
    atomic_json(status_path, status)
    print("Complete images:", sum(v["state"] == "complete" for v in status.values()), flush=True)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--worker", type=Path)
    parser.add_argument("--library", type=Path, default=REPO/"build/Release/slopfab.dll")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    if args.worker:
        worker(json.loads(args.worker.read_text(encoding="utf-8")), args.library)
    elif args.plan:
        run(args.plan, args.library, args.limit)
    else:
        parser.error("--plan or --worker is required")
