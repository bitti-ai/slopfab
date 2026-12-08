"""Compare complete native/official edit chains with shared CUDA noise.

Run prepare, native, official, then compare in separate processes to release GPU
memory between runners. Uses local weights and the official source; no downloads.
The official sampling/build-input/decode/snapback methods are unmodified. Text
features are cached from the Qwen reference probe using just the causal text prefix.
"""
import argparse
import ast
import importlib
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
import types
from collections import defaultdict
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("prepare", "native", "official", "compare"))
    p.add_argument("--plan", required=True, type=Path)
    p.add_argument("--work", required=True, type=Path)
    p.add_argument("--probe", type=Path, default=Path("build/Release/slopfab_ideogramprobe.exe"))
    p.add_argument("--source", type=Path, default=Path("../Ideogram-4.6-dev-code/src/ideogram4"))
    p.add_argument("--side", type=int, default=1024)
    p.add_argument("--edits", type=int, default=3)
    p.add_argument("--start-edit", type=int, default=1,
                   help="Continue an existing chain at this edit, retaining its earlier outputs and noise")
    p.add_argument("--steps", type=int, default=12)
    p.add_argument("--seed", type=int, default=46061002)
    p.add_argument("--noise-file", type=Path, help="Prepare with a supplied latent noise tensor instead of torch.randn")
    p.add_argument("--profile-stages", action="store_true", help="Record official transformer/attention/FFN CUDA times")
    return p.parse_args()


class OfficialStageProfiler:
    """Optional CUDA event accounting; no changes to upstream inference math."""
    def __init__(self, model):
        self.pending = defaultdict(list)
        self.steps = []
        self.handles = []
        self.event_pool = []
        self.events_used = 0
        self.original_sdpa = torch.nn.functional.scaled_dot_product_attention
        def timed_sdpa(*a, **kw):
            start = self.event()
            result = self.original_sdpa(*a, **kw)
            self.pending["attention_core"].append((start, self.event()))
            return result
        torch.nn.functional.scaled_dot_product_attention = timed_sdpa
        for layer in model.layers:
            self.track(layer.attention, "attention_total")
            self.track(layer.feed_forward, "feed_forward")
        self.track(model, "transformer")
        self.handles.append(model.register_forward_hook(self.finish_step))

    def event(self):
        if self.events_used == len(self.event_pool):
            self.event_pool.append(torch.cuda.Event(enable_timing=True))
        e = self.event_pool[self.events_used]
        self.events_used += 1
        e.record()
        return e

    def track(self, module, label):
        start = []
        def before(*unused): start.append(self.event())
        def after(*unused): self.pending[label].append((start.pop(), self.event()))
        self.handles.extend([module.register_forward_pre_hook(before), module.register_forward_hook(after)])

    def finish_step(self, *unused):
        torch.cuda.synchronize()
        self.steps.append({name: sum(a.elapsed_time(b) for a, b in pairs)
                           for name, pairs in self.pending.items()})
        self.pending.clear()
        self.events_used = 0

    def close(self):
        torch.nn.functional.scaled_dot_product_attention = self.original_sdpa
        for handle in self.handles:
            handle.remove()


def load_official(source):
    package = types.ModuleType("ideogram4")
    package.__path__ = [str(source.resolve())]
    sys.modules["ideogram4"] = package
    # Avoid importing bitsandbytes: only its optional checkpoint loaders need it.
    # Preserve the actual pipeline class and every inference method unchanged.
    path = source / "pipeline_ideogram4_6.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    tree.body = [node for node in tree.body if not (
        isinstance(node, ast.ImportFrom) and node.module == "ideogram4.quantized_loading")]
    module = types.ModuleType("ideogram4.pipeline_ideogram4_6")
    module.__file__ = str(path)
    sys.modules[module.__name__] = module
    exec(compile(tree, str(path), "exec"), module.__dict__)
    return module


def probe(args, mode, model, source, destination):
    subprocess.run([str(args.probe.resolve()), mode, str(model), str(source), str(destination)], check=True)


def prepare(args, jobs, paths):
    import ideogram_text_reference
    source = Image.open(jobs[0]["output"]).convert("RGB")
    if source.size != (args.side, args.side):
        source = source.resize((args.side, args.side), Image.Resampling.BICUBIC)
    if args.start_edit > 1:
        old = json.loads((args.work / "settings.json").read_text())
        for key in ("side", "steps", "seed"):
            assert old[key] == getattr(args, key), f"existing {key} differs"
        assert old["models"] == paths and old["edits"] >= args.start_edit-1
        assert np.array_equal(np.asarray(source), np.asarray(Image.open(args.work / "initial.png").convert("RGB"))), \
            "existing starting image differs"
        for i, job in enumerate(jobs[1:args.start_edit], 1):
            assert (args.work / f"text-{i}/prompt.txt").read_text(encoding="utf-8") == job["prompt"], "existing prompt differs"
    else:
        source.save(args.work / "initial.png")
    official = load_official(args.source)
    schedule = official.get_schedule_for_resolution((args.side, args.side), known_mean=1.25, std=2.25, alpha=.25)
    times = schedule(official.make_step_intervals(args.steps).cuda().flip(0)).cpu()
    noise = torch.randn(args.side//16, args.side//16, 128, dtype=torch.float32, device="cuda",
                        generator=torch.Generator(device="cuda").manual_seed(args.seed)).cpu()
    if args.noise_file:
        supplied = load_file(args.noise_file)["latent"]
        assert supplied.shape == noise.shape and torch.isfinite(supplied).all()
        noise = supplied
    if args.start_edit > 1:
        existing = load_file(args.work / "noise.safetensors")
        assert torch.equal(existing["times"], times), "existing schedule differs"
        assert existing["latent"].shape == noise.shape and torch.isfinite(existing["latent"]).all()
        if args.noise_file:
            assert torch.equal(existing["latent"], noise), "supplied noise differs from existing chain"
    else:
        save_file({"latent": noise, "times": times}, args.work / "noise.safetensors")
    settings = dict(
        side=args.side, edits=args.edits, steps=args.steps, seed=args.seed, plan=str(args.plan.resolve()),
        models=paths, magic_prompt=False, snapback=True,
        noise_source=old.get("noise_source", "retained existing tensor") if args.start_edit > 1 else
                     str(args.noise_file.resolve()) if args.noise_file else "torch CUDA Generator",
        probe_sha256=hashlib.sha256(args.probe.read_bytes()).hexdigest(),
        pipeline_sha256=hashlib.sha256((args.source / "pipeline_ideogram4_6.py").read_bytes()).hexdigest(),
        prompts=[job["prompt"] for job in jobs[1:args.edits+1]],
        text_prefix_only=True, official_bf16_reduced_precision_reduction=True)
    if args.start_edit > 1:
        settings.update(continued_from_edit=args.start_edit-1, previous_settings=old)
    (args.work / "settings.json").write_text(json.dumps(settings, indent=2))
    for i, job in enumerate(jobs[1:args.edits+1], 1):
        dest = args.work / f"text-{i}"
        dest.mkdir(exist_ok=True)
        prompt = dest / "prompt.txt"
        if (dest / "native.safetensors").exists() and (dest / "expected.safetensors").exists():
            assert prompt.read_text(encoding="utf-8") == job["prompt"], "cached prompt differs"
            continue
        prompt.write_text(job["prompt"], encoding="utf-8")
        sys.argv = ["ideogram_text_reference", "--probe", str(args.probe), "--model", paths["1"],
                    "--prompt", str(prompt), "--work", str(dest)]
        ideogram_text_reference.main()
        torch.cuda.empty_cache()


def native(args, jobs, paths):
    dest = args.work / "native"
    dest.mkdir(exist_ok=True)
    previous = dest / f"{args.start_edit-1}.png" if args.start_edit > 1 else args.work / "initial.png"
    assert previous.is_file(), f"missing preceding image: {previous}"
    common = load_file(args.work / "noise.safetensors")
    timings = []
    for i, job in enumerate(jobs[args.start_edit:args.edits+1], args.start_edit):
        started = time.perf_counter()
        prefix = dest / str(i)
        encoded = prefix.with_suffix(".encoded.safetensors")
        probe(args, "vae-encode", paths["3"], previous, encoded)
        z = load_file(encoded)["latent"]
        h, w, _ = z.shape
        ref = z.reshape(h//2, 2, w//2, 2, 2, 2, 32).permute(0, 2, 1, 4, 3, 5, 6).reshape(h//2, w//2, 512)
        context = load_file(args.work / f"text-{i}/native.safetensors")["prompt_embedding"]
        fixture = prefix.with_suffix(".input.safetensors")
        save_file(dict(**common, reference=ref.contiguous(), prompt_embedding=context), fixture)
        latents = prefix.with_suffix(".latents.safetensors")
        sample_started = time.perf_counter()
        probe(args, "sample", paths["0"], fixture, latents)
        sampling_seconds = time.perf_counter() - sample_started
        pixels = prefix.with_suffix(".pixels.safetensors")
        probe(args, "vae-decode", paths["3"], latents, pixels)
        values = load_file(pixels)["pixels"].permute(1, 2, 0).numpy()
        raw = prefix.with_suffix(".raw.png")
        Image.fromarray((values.clip(0, 1)*255).round().astype(np.uint8)).save(raw)
        ppm = prefix.with_suffix(".ppm")
        probe(args, "snapback", previous, raw, ppm)
        previous = prefix.with_suffix(".png")
        Image.open(ppm).save(previous)
        timings.append(dict(edit=i, total_seconds=time.perf_counter()-started,
                            sampling_stage_seconds=sampling_seconds))
        (dest / f"timings-{args.start_edit}-{args.edits}.json").write_text(json.dumps(dict(
            timing_scope="Diagnostic subprocesses, including model loading and artifact IO",
            edits=timings), indent=2))
        print(f"native edit {i} complete: {previous}", flush=True)


def run_official(args, jobs, paths):
    initialization_started = time.perf_counter()
    from tokenizers import Tokenizer
    m = load_official(args.source)
    with torch.device("meta"):
        model = m.Ideogram4_6Transformer(m.Ideogram4_6Config())
    with safe_open(paths["0"], framework="pt") as weights:
        model.load_state_dict({k: weights.get_tensor(k).to("cuda", torch.bfloat16)
                               for k in model.state_dict()}, assign=True)
    rope_type = importlib.import_module("ideogram4.modeling_ideogram4_6").Ideogram4_6MRoPE
    model.rotary_emb = rope_type(256, 5000000, (24, 20, 20)).cuda()
    model.eval()
    ae = m.AutoEncoder(m.AutoEncoderParams())
    state = load_file(paths["3"])
    if "encoder.down_blocks.0.resnets.0.norm1.weight" in state:
        state = m.convert_diffusers_state_dict(state)
    ae.load_state_dict(state)
    del state
    ae.to("cuda", torch.bfloat16).eval()
    tokenizer = Tokenizer.from_file("ref/text_encoder/tokenizer.json")
    def tokenize(text, **kwargs):
        return {"input_ids": torch.tensor([tokenizer.encode(text, add_special_tokens=False).ids])}
    pipeline = m.Ideogram4_6Pipeline(model, None, tokenize, ae, m.Ideogram4_6PipelineConfig(),
                                   torch.device("cuda"), torch.bfloat16)
    dest = args.work / "official"
    dest.mkdir(exist_ok=True)
    previous_path = dest / f"{args.start_edit-1}.png" if args.start_edit > 1 else args.work / "initial.png"
    previous = Image.open(previous_path).convert("RGB")
    noise = load_file(args.work / "noise.safetensors")["latent"]
    torch.cuda.synchronize()
    initialization_seconds = time.perf_counter() - initialization_started
    timings = []
    stages = OfficialStageProfiler(model) if args.profile_stages else None
    for i, job in enumerate(jobs[args.start_edit:args.edits+1], args.start_edit):
        if stages:
            stages.steps.clear()
        started = time.perf_counter()
        timing = dict(edit=i)
        prefix = dest / str(i)
        context = load_file(args.work / f"text-{i}/expected.safetensors")["prompt_embedding"].cuda()
        def encode_text(token_ids, text_position_ids, indicator):
            # Captured Qwen features are exactly BF16-representable. Avoid an
            # otherwise redundant 4+ GiB FP32 padded allocation at 2048 pixels;
            # the official transformer immediately casts these to BF16 anyway.
            result = torch.zeros(*token_ids.shape, context.shape[-1], device="cuda", dtype=torch.bfloat16)
            result[indicator == m.LLM_TOKEN_INDICATOR] = context.to(torch.bfloat16)
            return result
        pipeline._encode_text = encode_text
        trajectory = {}
        def before(module, positional, keyword):
            count = keyword["x"].shape[1] - (args.side//16)**2
            z = keyword["x"][0, count:].float().cpu().reshape_as(noise)
            step = len(trajectory)
            if not step:
                assert torch.equal(z, noise), "initial noise differs"
                refs = keyword["ref_latents"][keyword["indicator"] == m.INPUT_IMAGE_LATENT_INDICATOR]
                save_file(dict(latent=z.contiguous(), prompt_embedding=context.cpu().contiguous(),
                    reference=refs.cpu().reshape(args.side//32, args.side//32, 512).contiguous(),
                    times=load_file(args.work / "noise.safetensors")["times"]),
                    prefix.with_suffix(".input.safetensors"))
                timing["sampling_started"] = time.perf_counter()
            trajectory[f"before_{step}"] = z.contiguous()
            print(f"official edit {i} step {step+1}/{args.steps}", flush=True)
        hook = model.register_forward_pre_hook(before, with_kwargs=True)
        def decode(z, *, grid_h, grid_w):
            torch.cuda.synchronize()
            timing["sampling_stage_seconds"] = time.perf_counter() - timing.pop("sampling_started")
            trajectory["latent"] = z[0].float().cpu().reshape(grid_h, grid_w, 128).contiguous()
            result = m.Ideogram4_6Pipeline._decode(pipeline, z, grid_h=grid_h, grid_w=grid_w)
            result[0].save(prefix.with_suffix(".raw.png"))
            return result
        pipeline._decode = decode
        # Supply exactly the same noise to both runners, including when testing
        # Slopfab RNG. Only the initial draw is replaced, not the sampling math.
        with patch.object(torch, "randn", return_value=noise.reshape(1, -1, 128).cuda().clone()) as draw:
            previous = pipeline(job["prompt"], reference_images=[[previous]], width=args.side, height=args.side,
                                seed=args.seed, num_steps=args.steps, snapback=True)[0]
            assert draw.call_count == 1, "unexpected extra random draw in reference pipeline"
        hook.remove()
        previous.save(prefix.with_suffix(".png"))
        save_file(trajectory, prefix.with_suffix(".latents.safetensors"))
        timing["total_seconds"] = time.perf_counter() - started
        timings.append(timing)
        (dest / f"timings-{args.start_edit}-{args.edits}.json").write_text(json.dumps(dict(
            timing_scope="Resident models; includes diagnostic trajectory capture and artifact IO",
            initialization_seconds=initialization_seconds, edits=timings), indent=2))
        if stages:
            prefix.with_suffix(".stages.json").write_text(json.dumps(dict(
                units="milliseconds", steps=stages.steps), indent=2))
        print(f"official edit {i} complete", flush=True)
    if stages:
        stages.close()


def compare(args):
    report = []
    cell = min(args.side, 512)
    sheet = Image.new("RGB", (cell*2, (cell+30)*(args.edits+1)), "#20242a")
    draw = ImageDraw.Draw(sheet)
    for i in range(args.edits+1):
        images = [Image.open(args.work / runner / f"{i}.png" if i else args.work / "initial.png").convert("RGB")
                  for runner in ("native", "official")]
        for col, image in enumerate(images):
            sheet.paste(image.resize((cell, cell)), (col*cell, i*(cell+30)))
            draw.text((col*cell+8, i*(cell+30)+cell+5), f"{'Slopfab C++' if col == 0 else 'Official Python'} edit {i}", fill="white")
        if i:
            a, b = [np.asarray(im, dtype=np.float32) for im in images]
            previous = [np.asarray(Image.open(args.work / runner / f"{i-1}.png"
                        if i > 1 else args.work / "initial.png").convert("RGB"), dtype=np.float32)
                        for runner in ("native", "official")]
            # Whole-image averages hide local differences when snapback preserves
            # most pixels. Also measure the union of each runner's changed areas.
            changed = np.maximum(np.abs(a-previous[0]).max(-1), np.abs(b-previous[1]).max(-1)) >= 8
            raw = [np.asarray(Image.open(args.work / runner / f"{i}.raw.png").convert("RGB"), dtype=np.float32)
                   for runner in ("native", "official")]
            difference = np.abs(a-b)
            n = load_file(args.work / f"native/{i}.latents.safetensors")
            r = load_file(args.work / f"official/{i}.latents.safetensors")
            errors = []
            for step in range(args.steps):
                x, y = n[f"step_{step}"], r.get(f"before_{step+1}", r["latent"])
                errors.append(float((x-y).norm()/y.norm()))
            report.append(dict(edit=i, image_mae=float(difference.mean()), image_max_error=float(difference.max()),
                               raw_image_mae=float(np.abs(raw[0]-raw[1]).mean()),
                               changed_region_threshold=8, changed_region_fraction=float(changed.mean()),
                               changed_region_mae=float(difference[changed].mean()) if changed.any() else None,
                               latent_errors=errors))
    sheet.save(args.work / "comparison.jpg", quality=95)
    (args.work / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


def main():
    args = arguments()
    args.work.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    jobs = json.loads(args.plan.read_text(encoding="utf-8"))["jobs"]
    paths = jobs[0]["model_paths"]
    if args.side < 256 or args.side % 32 or not 1 <= args.edits < len(jobs) or args.steps < 1:
        raise ValueError("side must be >=256 and divisible by 32; edits/steps must fit the plan")
    if not 1 <= args.start_edit <= args.edits:
        raise ValueError("start-edit must be between 1 and edits")
    if args.phase != "prepare":
        settings = json.loads((args.work / "settings.json").read_text())
        for key in ("side", "edits", "steps", "seed"):
            assert settings[key] == getattr(args, key), f"prepared {key} differs"
        assert settings["models"] == paths, "prepared model paths differ"
        if "prompts" in settings:
            assert settings["prompts"] == [job["prompt"] for job in jobs[1:args.edits+1]]
    with torch.inference_mode():
        if args.phase == "prepare": prepare(args, jobs, paths)
        elif args.phase == "native": native(args, jobs, paths)
        elif args.phase == "official": run_official(args, jobs, paths)
        else: compare(args)


if __name__ == "__main__":
    main()
