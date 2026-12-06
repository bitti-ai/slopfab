"""Compare native snapback with the official 4.6 OpenCV/Pillow implementation.

Requires numpy, Pillow and opencv-python-headless. No model weights or GPU work.
"""
import argparse
import importlib.util
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--probe", required=True, type=Path)
parser.add_argument("--source", type=Path,
                    default=Path("../Ideogram-4.6-dev-code/src/ideogram4/snapback.py"))
parser.add_argument("--work", type=Path, default=Path("build/ideogram46-snapback"))
args = parser.parse_args()
args.work.mkdir(parents=True, exist_ok=True)
spec = importlib.util.spec_from_file_location("official_snapback", args.source)
official = importlib.util.module_from_spec(spec)
spec.loader.exec_module(official)
rng = np.random.default_rng(42)
reference = rng.integers(30, 200, (256, 320, 3), dtype=np.uint8)
drift = (reference.astype(np.int16) + [3, 5, 1]).astype(np.uint8)
edit = drift.copy()
edit[60:140, 70:160] = [230, 160, 80]
edge = drift.copy()
edge[:70, :90] = [40, 220, 245]
edge[180:, 260:] = [245, 60, 110]
solid = np.full_like(reference, 250)
cases = {"identical": (reference, reference), "drift": (reference, drift),
         "local_edit": (reference, edit), "edge_edits": (reference, edge),
         "global_edit": (reference, solid),
         "small_image": (reference[:7, :5], solid[:7, :5])}
report = []
for name, (ref, raw) in cases.items():
    source = args.work / f"{name}.reference.ppm"
    generated = args.work / f"{name}.raw.ppm"
    actual_path = args.work / f"{name}.native.ppm"
    Image.fromarray(ref).save(source)
    Image.fromarray(raw).save(generated)
    expected = np.asarray(official.diff_snapback(Image.fromarray(raw), Image.fromarray(ref)))
    Image.fromarray(expected).save(args.work / f"{name}.official.png")
    subprocess.run([str(args.probe.resolve()), "snapback", str(source), str(generated),
                    str(actual_path)], check=True)
    actual = np.asarray(Image.open(actual_path))
    difference = np.abs(actual.astype(np.int16) - expected.astype(np.int16))
    metrics = {"case": name, "max_byte_error": int(difference.max()),
               "mean_byte_error": float(difference.mean())}
    report.append(metrics)
    print(metrics, flush=True)
    # Native Lab uses analytic sRGB/D65, while OpenCV uses lookup tables.
    # Allow two RGB8 levels there, but require unchanged cases to be byte exact.
    assert difference.max() <= 2 and difference.mean() < .15, metrics
    if name in ("identical", "drift", "global_edit", "small_image"):
        assert np.array_equal(actual, expected), metrics
    if name == "local_edit":
        assert np.array_equal(actual[210:, 230:], ref[210:, 230:])
(args.work / "report.json").write_text(json.dumps(report, indent=2) + "\n")
print("Official snapback comparison passed")
