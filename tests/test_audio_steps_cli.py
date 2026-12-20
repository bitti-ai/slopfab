"""Model-free checks for audio count validation and explicit CLI precedence."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile


exe = str(Path(sys.argv[1]).resolve())
# Keep a developer's installed weights and aliases out of model-free dry runs.
settings = tempfile.TemporaryDirectory(prefix="slopfab-audio-config-")
config = Path(settings.name) / "config.json"
config.write_text(json.dumps({"schema_version": 1, "weight_paths": []}), encoding="utf-8")


def run(*args, success=True):
    result = subprocess.run(
        [exe, '--config', str(config), 'requests', 'run', "--prompt", "test", "--transformer",
         "missing-audio-steps-fixture.safetensors", "--steps", "3", "--dry-run", *map(str, args)],
        capture_output=True, text=True)
    if (result.returncode == 0) != success:
        raise AssertionError((args, result.returncode, result.stdout, result.stderr))
    return result.stdout + result.stderr


assert "video 3, audio 3" in run()
assert "video 3, audio 4" in run("--audio-steps", "4")
assert "6 model evaluations" in run("--audio-steps", "4")
assert "video 3, audio 1" in run("--audio-steps", "1")
for steps in (1, 4):
    assert f"{steps} model evaluations" in run("--steps", steps)
for value in ("0", "-1", "2.5", "4junk", "bad", "1000001", "99999999999999999999"):
    run("--audio-steps", value, success=False)
run("--audio-steps", success=False)
with tempfile.TemporaryDirectory(prefix="slopfab-audio-steps-") as directory:
    path = Path(directory) / "sampling.json"
    path.write_text(json.dumps({"version": 1, "audio_steps": 9,
                                "base_sigmas": [1, 0.5, 0]}), encoding="utf-8")
    for args in (("--sampling-settings", path, "--audio-steps", "4"),
                 ("--audio-steps", "4", "--sampling-settings", path)):
        output = run(*args)
        assert "video 2, audio 4" in output
        assert "4 model evaluations" in output
refine = ("--audio-vae", "dummy.safetensors", "--audio-refine-steps", "4")
assert "4 extra evaluations" in run(*refine, "--audio-refine-strength", "0.2")
run("--audio-refine-strength", "0.2", success=False)
assert "audio transformer  missing-audio-steps-fixture.safetensors" in run(*refine)
override = ("--audio-refine-transformer", "other-h3.safetensors")
assert "audio transformer  other-h3.safetensors" in run(*override, *refine)
run(*override, success=False)
run(*refine, "--audio-refine-transformer", success=False)
run(*refine, "--audio-refine-transformer", "", success=False)
with tempfile.TemporaryDirectory(prefix="slopfab-audio-refiner-") as directory:
    path = Path(directory) / "wrong.safetensors"
    header = json.dumps({"wrong": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}).encode()
    path.write_bytes(len(header).to_bytes(8, "little") + header + bytes(4))
    run(*refine, "--audio-refine-transformer", path, success=False)
assert "strength 1.000" in run(*refine, "--audio-refine-strength", "1")
context = (*refine, "--resolution", "1344x768", "--audio-refine-downsample")
assert "448x256, all frames" in run(*context, "3")
assert "audio context" not in run(*context, "1")
run("--audio-refine-downsample", "3", success=False)
for value in ("0", "-2", "2.5", "3junk", "4", "100"):
    run(*context, value, success=False)
for value in ("0", "1.01", "nan", "-1", "0.2junk"):
    run(*refine, "--audio-refine-strength", value, success=False)
for value in ("0", "65", "1.5"):
    run("--audio-vae", "dummy.safetensors", "--audio-refine-steps", value, success=False)
run(*refine, "--audio-restore", "0.5")
for value in ("-0.1", "1.1", "nan", "0.5db"):
    run(*refine, "--audio-restore", value, success=False)
print("audio steps CLI checks passed")
