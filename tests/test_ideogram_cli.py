"""Ideogram routing, dimensions and edit validation without GPU or weights."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

exe = str(Path(sys.argv[1]).resolve())
with tempfile.TemporaryDirectory(prefix="slopfab-ideogram-") as temp:
    root = Path(temp)
    config = root / "config.json"
    env = dict(os.environ, SLOPFAB_NO_AUTO_UPDATE="1")

    def run(*args, success=True):
        result = subprocess.run([exe, "--config", str(config), *args], cwd=root,
                                env=env, capture_output=True, text=True, timeout=30)
        assert (result.returncode == 0) == success, (args, result.stdout, result.stderr)
        return result.stdout + result.stderr

    base = ("requests", "run", "--model", "ideogram4.6", "--dry-run")
    text = run(*base)
    assert "Ideogram 4.6" in text and "1024 x 1024" in text and "12 Euler updates" in text
    assert "guidance    1" in text and ".png" in text
    run(*base, "--inference-backend", "vulkan", "--vulkan-arithmetic", "portable")
    run(*base, "--snapback")
    run(*base, "--no-snapback")
    for family in ("fibo2", "h3_image"):
        run("requests", "run", "--model", family, "--snapback", "--dry-run")
    snapback_request = root / "snapback.json"
    snapback_request.write_text(json.dumps({"schema_version": 1, "task": "image",
                                           "model": "ideogram4.6", "prompt": "A vase",
                                           "options": {"no-snapback": True}}))
    run("requests", "run", "--request", str(snapback_request), "--dry-run")
    for extra in [("--resolution", "255x256"), ("--resolution", "8192x8192"),
                  ("--resolution", "2048x256"), ("--resolution", "511x512"),
                  ("--guidance", "3"), ("--negative-prompt", "blur"),
                  ("--sampler", "er_sde"), ("--schedule", "beta"),
                  ("--frames", "22"), ("--attention", "exact")]:
        run(*base, *extra, success=False)
    source = root / "source.ppm"
    source.write_bytes(b"P6\n271 319\n255\n" + bytes([120, 80, 40]) * (271 * 319))
    text = run(*base, "--reference-image", str(source))
    assert "272 x 320" in text
    text = run(*base, "--edit-image", str(source), "--edit-box", "0,0,271,319", "--edit-strength", "0.5")
    assert "272 x 320" in text and "6 Euler updates" in text
    run(*base, "--edit-image", str(source), "--edit-box", "0,0,271,319", "--reference-image", str(source), success=False)
    capabilities = json.loads(run("system", "capabilities", "--agent"))

    def find_model(value):
        if isinstance(value, dict):
            if value.get("family") == "ideogram4.6":
                return value
            for item in value.values():
                found = find_model(item)
                if found:
                    return found
        elif isinstance(value, list):
            for item in value:
                found = find_model(item)
                if found:
                    return found

    model = find_model(capabilities)
    assert model and model["tasks"] == ["image"] and model["canvas_multiple"] == 16

    def discovered():
        models = json.loads(run("models", "list", "--agent"))["data"]["models"]
        return next(m for m in models if m["name"] == "ideogram4.6")

    variants = [root / f"Ideogram-4.6-dev_transformer_{kind}.safetensors"
                for kind in ("w4a8", "w6a8")]
    markers = ("embed_image_indicator.weight", "ref_latent_proj.weight")
    header = json.dumps({key: {"dtype": "F32", "shape": [1], "data_offsets": [4*i, 4*i+4]}
                         for i, key in enumerate(markers)}).encode()
    for path in variants:
        path.write_bytes(len(header).to_bytes(8, "little") + header + bytes(8))
        run("settings", "set", "weight_paths", str(path))
        assert Path(discovered()["transformer"]) == path
    run("settings", "set", "weight_paths", str(root))
    assert "multiple matching checkpoints" in discovered()["reason"]
print("Ideogram CLI checks passed")
