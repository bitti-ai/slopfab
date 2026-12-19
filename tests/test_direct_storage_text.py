"""Opt-in Windows parity check using a real H3 Qwen INT8 or NVFP4 checkpoint."""

import argparse
import os
from pathlib import Path
import re
import subprocess
import tempfile


def check(exe, checkpoint, mode, root):
    args = [exe, "conditioning", "encode-text", "--prompt", "Blue skies",
            "--text-encoder", checkpoint]
    if mode == "vulkan":
        args += ["--inference-backend", "vulkan", "--vulkan-arithmetic", "portable"]
        marker = "Vulkan weight ranges"
    else:
        args += ["--inference-backend", "cuda", "--residency", mode]
        marker = "first streaming batch" if mode == "streaming" else "CUDA arena"

    def run(label, enabled, local):
        output = root / f"{mode}-{label}.safetensors"
        env = dict(os.environ, SLOPFAB_NO_AUTO_UPDATE="1", LOCALAPPDATA=str(local),
                   SLOPFAB_DIRECTSTORAGE=enabled)
        if mode != "vulkan":
            env["SLOPFAB_PROFILE"] = "1"
        if label == "chunked":
            env["SLOPFAB_LAYER_RAM_MIB"] = "0"
        if label == "mixed":
            env.pop("SLOPFAB_DIRECTSTORAGE")
            env["SLOPFAB_LAYER_RAM_MIB"] = "1024"
        p = subprocess.run([*args, "--output", output], env=env, cwd=root,
                           capture_output=True, text=True, errors="replace", timeout=600)
        if p.returncode:
            raise RuntimeError(p.stdout + p.stderr)
        if (marker in p.stderr) != (label in ("direct", "mixed")):
            raise AssertionError(f"Unexpected {mode} transfer path for {label}: {p.stderr}")
        if label == "mixed":
            match = re.search(r"Qwen RAM prefetch \(file cache\): (\d+) of 50 streamed layers", p.stderr)
            if not match or not 0 < int(match[1]) < 50:
                raise AssertionError(f"Expected a partial Qwen cache: {p.stderr}")
        if mode != "vulkan":
            startup = ("Qwen background upload: 50 layers through two slots"
                       if mode == "streaming" and label != "direct"
                       else "Qwen first layer 0 queued after 1 of 50 layer uploads")
            if startup not in p.stderr:
                raise AssertionError(f"Expected first-layer startup: {p.stderr}")
            retained = 50 if mode == "resident" else 0
            if f"Qwen layer stream: {retained} retained" not in p.stderr:
                raise AssertionError(f"Unexpected residency: {p.stderr}")
        if mode == "streaming" and label in ("chunked", "fallback"):
            if "FIFO slots, chunked staging" not in p.stderr:
                raise AssertionError(f"Expected bounded staging for {label}: {p.stderr}")
        return output.read_bytes()

    baseline = run("staged", "0", root)
    if mode == "streaming" and run("chunked", "0", root) != baseline:
        raise AssertionError("Chunked streaming changed the embedding")
    if run("direct", "1", root) != baseline:
        raise AssertionError(f"{mode} DirectStorage changed the embedding")
    if mode == "streaming" and run("mixed", "auto", root) != baseline:
        raise AssertionError("Mixed RAM and DirectStorage changed the embedding")
    blocked = root / "blocked"
    (blocked / "slopfab").mkdir(parents=True, exist_ok=True)
    (blocked / "slopfab" / "directstorage").touch()
    if run("fallback", "1", blocked) != baseline:
        raise AssertionError(f"{mode} fallback changed the embedding")
    print(f"PASS {checkpoint.name} {mode} staged, DirectStorage and fallback", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exe", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--mode", choices=["streaming", "resident", "vulkan"], action="append")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="slopfab-qwen-") as tmp:
        for mode in args.mode or ["streaming", "resident", "vulkan"]:
            check(args.exe.resolve(), args.checkpoint.resolve(), mode, Path(tmp))
