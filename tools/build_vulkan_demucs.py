"""Rebuild HTDemucs shaders and pin all shared sources and binaries."""
import argparse
import hashlib
from pathlib import Path
import subprocess

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--glslang", required=True)
args = parser.parse_args()
root = Path(__file__).resolve().parents[1] / "src" / "demucs"
files = ["ops.h", "kernels.inc", "ops.comp", "gemm.comp"]
for shader in ("ops.comp", "gemm.comp"):
    subprocess.run([args.glslang, "-V", "--target-env", "vulkan1.2", "-S", "comp",
                    str(root / shader), "-o", str(root / (shader + ".spv"))], check=True)
    files.append(shader + ".spv")

hashes = []
for name in files:
    data = (root / name).read_bytes()
    if not name.endswith(".spv"):
        data = data.replace(b"\r\n", b"\n")
    hashes.append(hashlib.sha256(data).hexdigest())
(root / "shaders.sha256").write_text("\n".join(hashes) + "\n", encoding="ascii")
