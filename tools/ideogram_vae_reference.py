"""Measure native VAE drift against the actual Ideogram 4.6 pipeline methods.

No model downloads. Saves component comparisons and repeated reconstructions;
these isolate the VAE and are not a substitute for a complete edit-chain test.
"""
import argparse
import ast
import importlib
import json
from pathlib import Path
import subprocess
import sys
import types
import warnings

import numpy as np
from PIL import Image
import torch
from safetensors.torch import load_file, save_file


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--source", type=Path, default=Path("../Ideogram-4.6-dev-code/src/ideogram4"))
    parser.add_argument("--work", type=Path, default=Path("build/ideogram-vae-reference"))
    parser.add_argument("--side", type=int, default=256)
    parser.add_argument("--roundtrips", type=int, default=5)
    args = parser.parse_args()
    if args.side < 256 or args.side % 32 or args.roundtrips < 1:
        parser.error("side must be >=256 and divisible by 32; roundtrips must be positive")
    args.work.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    package = types.ModuleType("ideogram4")
    package.__path__ = [str(args.source.resolve())]
    sys.modules["ideogram4"] = package
    ae_module = importlib.import_module("ideogram4.autoencoder")
    norm = importlib.import_module("ideogram4.latent_norm")
    pipeline_path = args.source / "pipeline_ideogram4_6.py"
    tree = ast.parse(pipeline_path.read_text(encoding="utf-8"))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Ideogram4_6Pipeline")
    names = {"_encode_reference_image", "_decode"}
    scope = {"torch": torch, "Image": Image, "warnings": warnings}
    for node in cls.body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            exec(compile(ast.Module(body=[node], type_ignores=[]), str(pipeline_path), "exec"), scope)
    state = load_file(args.model)
    if "encoder.down_blocks.0.resnets.0.norm1.weight" in state:
        state = ae_module.convert_diffusers_state_dict(state)
    ae = ae_module.AutoEncoder(ae_module.AutoEncoderParams()).eval()
    ae.load_state_dict(state)
    del state
    shift, scale = (t.cuda() for t in norm.get_latent_norm())
    ctx = types.SimpleNamespace(
        device=torch.device("cuda"), autoencoder=ae,
        config=types.SimpleNamespace(patch_size=2, reference_patch_size=4),
        _ae_channels=32, _reference_latent_dim=512,
        _snap_reference_size=lambda size: size, latent_shift=shift, latent_scale=scale)
    original = Image.open(args.image).convert("RGB").resize((args.side, args.side), Image.Resampling.BICUBIC)
    original.save(args.work / "input.png")
    h = w = args.side // 16

    def native(mode, source, destination):
        subprocess.run([str(args.probe.resolve()), mode, str(args.model.resolve()),
                        str(source), str(destination)], check=True)

    def reference_encode(image):
        refs, (rh, rw) = scope["_encode_reference_image"](ctx, image)
        # Convert official 4x4 reference packing to the 2x2 output packing.
        z = refs.reshape(rh, rw, 2, 2, 2, 2, 32)
        return z.permute(0, 2, 1, 4, 3, 5, 6).reshape(h, w, 128).contiguous()

    def reference_decode(z):
        return scope["_decode"](ctx, z.reshape(1, h*w, 128), grid_h=h, grid_w=w)[0]

    def metric(actual, expected):
        a = np.asarray(actual, dtype=np.float64)
        e = np.asarray(expected, dtype=np.float64)
        d = a-e
        return dict(mae=float(np.abs(d).mean()), max_abs=float(np.abs(d).max()),
                    relative_l2=float(np.linalg.norm(d.ravel()) / max(np.linalg.norm(e.ravel()), 1e-12)))

    native("vae-encode", args.work / "input.png", args.work / "native-latent.safetensors")
    native_z = load_file(args.work / "native-latent.safetensors")["latent"]
    native("vae-decode", args.work / "native-latent.safetensors", args.work / "native-pixels.safetensors")
    pixels = load_file(args.work / "native-pixels.safetensors")["pixels"]
    native_image = Image.fromarray((pixels.permute(1, 2, 0).numpy()*255).round().astype(np.uint8))
    native_image.save(args.work / "native-roundtrip-1.png")
    report = dict(model=str(args.model.resolve()), image=str(args.image.resolve()), side=args.side, components={}, roundtrips={})
    with torch.inference_mode():
        for dtype in (torch.float32, torch.bfloat16):
            name = str(dtype).split(".")[-1]
            ctx.dtype = dtype
            ae.to(device="cuda", dtype=dtype)
            expected_z = reference_encode(original)
            decoded = reference_decode(native_z.cuda())
            decoded.save(args.work / f"{name}-shared-latent.png")
            report["components"][name] = dict(
                encode=metric(native_z.numpy(), expected_z.cpu().numpy()),
                decode_shared_latent_rgb8=metric(native_image, decoded))
            current = original
            chain = []
            for step in range(1, args.roundtrips+1):
                current = reference_decode(reference_encode(current))
                current.save(args.work / f"{name}-roundtrip-{step}.png")
                chain.append(metric(current, original))
            report["roundtrips"][name] = chain
            print(name, report["components"][name], flush=True)
    # Release the reference model before launching native CUDA processes.
    ae.cpu()
    torch.cuda.empty_cache()
    current = native_image
    chain = [metric(current, original)]
    for step in range(2, args.roundtrips+1):
        latent_path = args.work / f"loop-latent-{step}.safetensors"
        pixel_path = args.work / f"loop-pixels-{step}.safetensors"
        native("vae-encode", args.work / f"native-roundtrip-{step-1}.png", latent_path)
        native("vae-decode", latent_path, pixel_path)
        pixels = load_file(pixel_path)["pixels"]
        current = Image.fromarray((pixels.permute(1, 2, 0).numpy()*255).round().astype(np.uint8))
        current.save(args.work / f"native-roundtrip-{step}.png")
        chain.append(metric(current, original))
    report["roundtrips"]["native"] = chain
    (args.work / "report.json").write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
