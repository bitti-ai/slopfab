"""Profile an official Ideogram block at a saved fixture's actual token count.

Uses synthetic BF16 hidden states with the real block weights and tensor layouts.
This isolates operation costs, not numerical/image parity. No downloads.
"""
import argparse
from collections import defaultdict
import importlib
import json
from pathlib import Path
import statistics
import sys
import types

import torch
from torch.nn import functional as F
from safetensors import safe_open


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--fixture", type=Path, required=True)
    p.add_argument("--source", type=Path, default=Path("../Ideogram-4.6-dev-code/src/ideogram4"))
    p.add_argument("--work", type=Path, required=True)
    args = p.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.manual_seed(42)
    package = types.ModuleType("ideogram4")
    package.__path__ = [str(args.source.resolve())]
    sys.modules["ideogram4"] = package
    m = importlib.import_module("ideogram4.modeling_ideogram4_6")
    with safe_open(args.fixture, framework="pt") as fixture:
        shape = fixture.get_slice("latent").get_shape()
        tokens = shape[0] * shape[1] + fixture.get_slice("prompt_embedding").get_shape()[0]
        for key in ("reference", "reference_2"):
            if key in fixture.keys():
                shape = fixture.get_slice(key).get_shape()
                tokens += shape[0] * shape[1]
    with torch.device("meta"):
        block = m.Ideogram4_6TransformerBlock(4608, 12288, 18, 1e-5, 512)
    with safe_open(args.model, framework="pt") as weights:
        block.load_state_dict({k: weights.get_tensor("layers.0."+k).to("cuda", torch.bfloat16)
                               for k in block.state_dict()}, assign=True)
    block.eval()
    x = torch.randn(1, tokens, 4608, device="cuda", dtype=torch.bfloat16)
    segment_ids = torch.ones(1, tokens, device="cuda", dtype=torch.long)
    rope = m.Ideogram4_6MRoPE(256, 5000000, (24, 20, 20)).cuda()
    cos, sin = [v.to(torch.bfloat16) for v in rope(torch.arange(tokens, device="cuda")[None, :, None].expand(-1, -1, 3))]
    adaln = torch.randn(1, 1, block.adaln_modulation.in_features, device="cuda", dtype=torch.bfloat16)
    events = defaultdict(list)
    starts = {}
    hooks = []
    def event():
        e = torch.cuda.Event(enable_timing=True)
        e.record()
        return e
    def hook_module(module, name):
        def pre(*unused): starts[name] = event()
        def post(*unused): events[name].append((starts.pop(name), event()))
        hooks.extend([module.register_forward_pre_hook(pre), module.register_forward_hook(post)])
    for name in ("attention", "attention.qkv", "attention.o", "feed_forward"):
        hook_module(block.get_submodule(name), name)
    hook_module(block, "block")
    original_sdpa = F.scaled_dot_product_attention
    def sdpa(*a, **kw):
        start = event()
        result = original_sdpa(*a, **kw)
        events["attention_core"].append((start, event()))
        return result
    F.scaled_dot_product_attention = sdpa
    results = {}
    with torch.inference_mode():
        for precise in (False, True):
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = not precise
            block(x, segment_ids, cos, sin, adaln)
            torch.cuda.synchronize()
            events.clear()
            for _ in range(3):
                block(x, segment_ids, cos, sin, adaln)
            torch.cuda.synchronize()
            key = "fp32_reductions" if precise else "default"
            results[key] = {name: statistics.mean(a.elapsed_time(b) for a, b in pairs)
                            for name, pairs in events.items()}
            print(key, json.dumps(results[key]), flush=True)
        for hook in hooks:
            hook.remove()
        F.scaled_dot_product_attention = original_sdpa
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = True
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                               torch.profiler.ProfilerActivity.CUDA]) as prof:
            block(x, segment_ids, cos, sin, adaln)
            torch.cuda.synchronize()
        (args.work / "torch-operators.txt").write_text(prof.key_averages().table(
            sort_by="self_device_time_total", row_limit=35))
        results["attention_operators"] = [v.key for v in prof.key_averages()
                                          if "attention" in v.key.lower()]
        # Compare whole-sequence FFN GEMMs with the native memory-saving chunks.
        for chunk in (tokens, 4096):
            times = []
            for repeat in range(4):
                start = event()
                for first in range(0, tokens, chunk):
                    block.feed_forward(x[:, first:first+chunk])
                end = event()
                torch.cuda.synchronize()
                if repeat: times.append(start.elapsed_time(end))
            results[f"ffn_chunk_{chunk}_ms"] = statistics.mean(times)
    report = dict(tokens=tokens, heads=18, head_dim=256, repeats=3,
                  units="milliseconds per transformer block", results=results)
    (args.work / "official-block.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
