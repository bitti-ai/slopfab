"""Model-free sampler, schedule and split-step CLI checks."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile

exe = str(Path(sys.argv[1]).resolve())

def run(*args, success=True):
    result = subprocess.run([exe, 'requests', 'run', "--transformer", "missing-sampler.safetensors",
        "--steps", "9", "--dry-run", *map(str,args)], capture_output=True, text=True)
    assert (result.returncode == 0) == success, (args,result.stdout,result.stderr)
    return result.stdout + result.stderr

for backend in ("cuda", "vulkan"):
    for schedule in ("--schedule", "--scheduler"):
        output=run("--inference-backend",backend,"--sampler","er_sde",schedule,"beta")
        assert "er_sde" in output and "beta quantiles" in output and "9 model evaluations" in output
output=run("--model","krea2","--inference-backend","vulkan","--vulkan-arithmetic","portable",
           "--sampler","er_sde","--schedule","beta")
assert "er_sde updates" in output and "schedule    beta" in output
run("--sampler","er_sde","--skip-every","2",success=False)
run("--schedule","unknown",success=False)
with tempfile.TemporaryDirectory(prefix="slopfab-sampler-") as directory:
    path=Path(directory)/"sampling.json"
    path.write_text(json.dumps({"version":1,"sampler":"er_sde","scheduler":"beta",
                               "beta_alpha":.7,"beta_beta":.5}))
    output=run("--sampling-settings",path)
    assert "er_sde" in output and "beta quantiles" in output
    for args in (("--sampler","euler","--sampling-settings",path),
                 ("--sampling-settings",path,"--sampler","euler")):
        assert "sampler             euler" in run(*args)
split = ("--resolution", "2560x1440", "--split-step", "7")
output = run(*split, "--split-transformer", "draft.safetensors",
             "--split-lora", "turbo.safetensors", "--split-lora-strength", ".75")
assert "7 at 864x480, then 2 at 2560x1440" in output
assert "draft.safetensors" in output and "turbo.safetensors x 0.75" in output
assert "7 at 480x864" in run("--resolution", "1440x2560", "--split-step", "7")
assert "7 at 640x384" in run(*split, "--split-resolution", "640x384", "--sampler", "renoise")
with tempfile.TemporaryDirectory(prefix="slopfab-split-") as directory:
    result = subprocess.run(
        [exe, "video", "generate", "--agent", "--dry-run", "--prompt", "test",
         "--steps", "9", "--transformer", "base.safetensors", *split,
         "--split-transformer", "draft.safetensors"],
        cwd=directory, capture_output=True, text=True, check=True)
    plan = json.loads(result.stdout.splitlines()[-1])["plans"][0]
    assert plan["transformer"] == "base.safetensors" and plan["steps"] == 9
    draft = plan["split"]
    assert draft["step"] == draft["evaluations"] == 7
    assert (draft["width"], draft["height"]) == (864, 480)
    assert draft["transformer"] == "draft.safetensors" and 0 < draft["video_sigma"] < 1
for args in (("--split-step", "0"), ("--split-step", "9"),
             ("--split-resolution", "640x384"), ("--split-transformer", "draft.safetensors"),
             (*split, "--split-resolution", "854x480"), (*split, "--sampler", "ab2"),
             (*split, "--skip-every", "2"), (*split, "--latent-upscale"),
             (*split, "--synthetic-latents"), (*split, "--sampler", "er_sde")):
    run(*args, success=False)
print("Sampler and split-step CLI checks passed")
