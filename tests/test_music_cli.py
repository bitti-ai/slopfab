"""Device-free music CLI defaults and unsupported attention checks."""
from pathlib import Path
import json
import struct
import subprocess
import tempfile
import sys

exe = str(Path(sys.argv[1]).resolve())
for family, rate in (("yue2", "48000"), ("ace_music_v1_flash", "48000"), ("minimax_music3", "44100")):
    base = [exe, 'requests', 'run', "--dry-run", "--model", family, "--music-duration", "12", "--vulkan-arithmetic", "portable"]
    default = subprocess.run(base, capture_output=True, text=True)
    assert default.returncode == 0, default.stderr
    assert rate in default.stdout and "12.000000" in default.stdout
    vulkan = subprocess.run(base + ["--inference-backend", "vulkan", "--vulkan-arithmetic", "portable"], capture_output=True, text=True)
    assert vulkan.returncode == 0, vulkan.stderr
    exact = subprocess.run(base + ["--inference-backend", "vulkan", "--vulkan-arithmetic", "exact"], capture_output=True, text=True)
    assert exact.returncode != 0 and "requires portable arithmetic" in exact.stderr
    explicit = subprocess.run(base + ["--attention", "sage2"], capture_output=True, text=True)
    assert explicit.returncode != 0 and "attention overrides" in explicit.stderr
base = [exe, 'requests', 'run', "--dry-run", "--model", "yue2", "--vulkan-arithmetic", "portable"]
for sampler, predictions in (("dpmpp_2m", 6), ("midpoint", 12)):
    fast = subprocess.run(base + ["--steps", "6", "--music-settings",
                                  '{"flow_sampler":"' + sampler + '"}'], capture_output=True, text=True)
    assert fast.returncode == 0, fast.stderr
    assert f"6 ({sampler}), {predictions} predictions per chunk" in fast.stdout
bad = subprocess.run(base + ["--model", "minimax_music3", "--music-settings",
                             '{"flow_sampler":"dpmpp_2m"}'], capture_output=True, text=True)
assert bad.returncode != 0 and "only supported by YuE2" in bad.stderr
ace = [exe, "audio", "generate", "--model", "ace_music_v1_flash", "--prompt", "piano",
       "--dry-run", "--duration", "1.25", "--music-planning", "off"]
vk = ["--inference-backend", "vulkan", "--vulkan-arithmetic", "portable"]
plan = subprocess.run(ace + vk + ["--dump-latents", "ace.safetensors"],
                      capture_output=True, text=True, check=True)
assert "composition only" in plan.stdout and "flow steps" not in plan.stdout
cuda = subprocess.run(ace + ["--inference-backend", "cuda"], capture_output=True, text=True)
if cuda.returncode == 0:
    assert "48000" in cuda.stdout and "16 (midpoint)" in cuda.stdout and "1.280000" in cuda.stdout
else:
    assert "CUDA" in cuda.stderr and ("not enabled" in cuda.stderr or "not built" in cuda.stderr), cuda
print("Music CLI defaults, flow samplers and attention validation passed")


# Composition mode and replay can be validated without a GPU or a checkpoint.
with tempfile.TemporaryDirectory() as folder:
    archive = Path(folder) / "music.safetensors"
    generate = [exe, "audio", "generate", "--model", "yue2", "--prompt", "piano",
                "--dump-latents", str(archive), "--dry-run", "--vulkan-arithmetic", "portable"]
    plan = subprocess.run(generate, capture_output=True, text=True, check=True)
    assert "composition only" in plan.stdout and "flow steps" not in plan.stdout
    plan = subprocess.run(generate + ["--out", "song.wav"], capture_output=True, text=True, check=True)
    assert "48000 Hz WAV" in plan.stdout and not archive.exists()

    score = Path(folder) / "song.abc"
    score.write_bytes(b"\xef\xbb\xbfX:1\r\nM:4/4\r\nK:C\r\nC2 D2 E2 F2 |]\r\n")
    for model in ("yue2", "ace_music_v1_flash"):
        cmd = [exe, "audio", "generate", "--model", model, "--prompt", "piano",
               "--abc-file", str(score), "--dry-run", *vk]
        subprocess.run(cmd, check=True, capture_output=True, text=True)
        for extra, message in [
            (["--music-planning", "off"], "ABC input requires"),
            (["--music-settings", '{"abc":"K:C"}'], "choose --abc-file"),
        ]:
            result = subprocess.run(cmd + extra, capture_output=True, text=True)
            assert result.returncode != 0 and message in result.stderr, result
    score.write_text("   \n")
    result = subprocess.run(cmd, capture_output=True, text=True)
    assert result.returncode != 0 and "empty --abc-file" in result.stderr, result
    score.unlink()
    result = subprocess.run(cmd, capture_output=True, text=True)
    assert result.returncode != 0 and "cannot read --abc-file" in result.stderr, result

    def fixture(code, version="1", composer="ace_music_v1_flash"):
        metadata = {"slopfab.music_version": version, "slopfab.model_family": composer,
                    "music.composer": composer, "music.prompt": "piano", "music.lyrics": "",
                    "music.planning": "off", "music.duration": "31", "music.seed": "18446744073709551615",
                    "ace.plan": "bpm: 120\n</think>", "ace.abc": ""}
        header = json.dumps({"__metadata__": metadata,
                             "semantic_tokens": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]}}).encode()
        offset = 151853 if composer == "yue2" else 0
        archive.write_bytes(struct.pack("<Q", len(header)) + header + struct.pack("<ff", offset, code + offset))

    render = [exe, "audio", "render", "--composition", str(archive), "--renderer", "yue2",
              *vk, "--dry-run"]
    fixture(32767, composer="yue2")
    retake = [exe, "audio", "retake", "--composition", str(archive), *vk, "--dry-run"]
    extend = [exe, "audio", "extend", str(archive), *vk, "--dry-run"]
    take = subprocess.run(retake + ["--at", ".075", "--duration", "1.25", "--agent"],
                          cwd=folder, capture_output=True, text=True, check=True)
    info = json.loads(take.stdout.splitlines()[-1])["plans"][0]
    assert info["music_mode"] == "retake" and info["retake_frame"] == 1
    assert info["retake_seconds"] == .04 and info["duration_seconds"] == 1.28
    take = subprocess.run(extend + ["--duration", "2", "--seed", "44", "--agent",
                                    "--music-settings", '{"semantic_guidance":1,"flow_sampler":"dpmpp_2m"}'],
                          cwd=folder, capture_output=True, text=True, check=True)
    info = json.loads(take.stdout.splitlines()[-1])["plans"][0]
    assert info["music_mode"] == "extend" and info["retake_frame"] == 2
    assert info["duration_seconds"] == 2 and info["seed"] == "44" and info["sampler"] == "dpmpp_2m"
    take = subprocess.run(extend + ["--duration", "2", "--dump-latents", "new.safetensors"],
                          cwd=folder, capture_output=True, text=True, check=True)
    assert "composition only" in take.stdout and "2 frames kept" in take.stdout
    for extra in ([], ["--duration", ".08"], ["--duration", "301"],
                  ["--duration", "2", "--at", "0"], ["--duration", "2", "--lyrics", "replace"],
                  ["--duration", "2", "--renderer", "ace_music_v1_flash"],
                  ["--duration", "2", "--dump-latents", str(archive), "--overwrite"]):
        assert subprocess.run(extend + extra, capture_output=True).returncode != 0, extra
    reverse = [arg if arg != "yue2" else "ace_music_v1_flash" for arg in render]
    result = subprocess.run(reverse + ["--agent"], cwd=folder, capture_output=True, text=True, check=True)
    info = json.loads(result.stdout.splitlines()[-1])["plans"][0]
    assert info["music_mode"] == "render" and info["composer"] == "yue2"
    assert info["model"] == "ace_music_v1_flash" and info["steps"] == 16
    fixture(32767)
    assert subprocess.run(extend + ["--duration", "2"], capture_output=True).returncode != 0
    take = subprocess.run(retake + ["--at", ".08", "--seed", "44", "--agent",
                                    "--music-settings", '{"top_k":5}'],
                          cwd=folder, capture_output=True, text=True, check=True)
    info = json.loads(take.stdout.splitlines()[-1])["plans"][0]
    assert info["seed"] == "44" and info["music_mode"] == "retake"
    assert info["retake_frame"] == 2 and info["retake_seconds"] == .08
    assert info["duration_seconds"] == 31 and info["model"] == "ace_music_v1_flash"
    take = subprocess.run([exe, "audio", "retake", str(archive), "--at", ".079", *vk,
                           "--dump-latents", "new.safetensors", "--dry-run"],
                          cwd=folder, capture_output=True, text=True, check=True)
    assert "0 frames kept" in take.stdout and "composition only" in take.stdout
    for extra in ([], ["--at", "-1"], ["--at", ".081"], ["--at", "nan"], ["--at", "0s"],
                  ["--at", "0", "--at", "0"], ["--at", "0", "--lyrics", "replace"],
                  ["--at", "0", "--renderer", "yue2"], ["--at", "0", "--duration", "10"],
                  ["--at", "0", "--music-settings", '{"abc":"K:C"}'],
                  ["--at", "0", "--dump-latents", str(archive), "--overwrite"]):
        assert subprocess.run(retake + extra, capture_output=True).returncode != 0, extra
    assert subprocess.run(render + ["--at", "0"], capture_output=True).returncode != 0
    assert subprocess.run([exe, "audio", "retake", "--at", "0", "--dry-run"],
                          capture_output=True).returncode != 0
    result = subprocess.run(render + ["--agent"], cwd=folder, capture_output=True, text=True, check=True)
    info = json.loads(result.stdout.splitlines()[-1])["plans"][0]
    assert info["seed"] == "18446744073709551615" and info["duration_seconds"] == .08
    assert info["music_mode"] == "render" and info["composer"] == "ace_music_v1_flash"
    assert info["model"] == "yue2" and info["steps"] == 32
    for extra in (["--prompt", "new"], ["--abc-file", str(score)], ["--music-duration", "1"], ["--model", "yue2"],
                  ["--music-settings", '{"duration":10}']):
        assert subprocess.run(render + extra, capture_output=True).returncode != 0
    for code in (-1, 32768, 0.5, float("nan")):
        fixture(code)
        invalid = subprocess.run(render, capture_output=True, text=True)
        assert invalid.returncode != 0 and "semantic code" in invalid.stderr, invalid
    fixture(0, "2")
    invalid = subprocess.run(render, capture_output=True, text=True)
    assert invalid.returncode != 0 and "format version" in invalid.stderr
    assert subprocess.run([exe, "audio", "render", "--dry-run"], capture_output=True).returncode != 0
    assert subprocess.run(generate + ["--composition", str(archive)], capture_output=True).returncode != 0
print("Music compose and render CLI validation passed")
