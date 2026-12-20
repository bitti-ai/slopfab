"""Offline Drama 3 smoke test. Run python tests/test_tts_integration.py EXE WEIGHTS [WHISPER_MODEL] [--backend cuda|vulkan] [--low-memory]."""
from array import array
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import wave

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("exe", type=Path)
parser.add_argument("weights", type=Path)
parser.add_argument("whisper", type=Path, nargs="?")
parser.add_argument("--backend", choices=["cuda", "vulkan"], default="cuda")
parser.add_argument("--low-memory", action="store_true")
options = parser.parse_args()
exe, weights = options.exe.resolve(), options.weights.resolve()
if options.low_memory:
    os.environ["SLOPFAB_DEBUG_VRAM_MIB"] = "6144"
    os.environ["SLOPFAB_DEBUG_RAM_MIB"] = "16384"
os.environ["SLOPFAB_NO_AUTO_UPDATE"] = "1"
with tempfile.TemporaryDirectory(prefix="slopfab-tts-") as directory:
    root = Path(directory)
    (root / "config.json").write_text(json.dumps({"schema_version": 1, "weight_paths": [str(weights)]}))

    def run(*args, expected=0):
        p = subprocess.run([exe, "--agent", "--config", "config.json", *args], cwd=root,
                           capture_output=True, encoding="utf-8", timeout=3600 if options.low_memory else 900)
        assert p.returncode == expected, (p.stderr, p.stdout[-500:])
        return json.loads(p.stdout.splitlines()[-1])

    text = "Hello there. The weather is beautiful today, so let us go for a walk."
    (root / "script.txt").write_text(text, encoding="utf-8-sig")
    backend = ["--backend", options.backend]
    if options.low_memory and options.backend == "vulkan":
        backend += ["--vram-mib", "6144"]
    args = ["tts", *backend, "--text-file", "script.txt", "--out", "speech.wav",
            "--seed", "42", "--max-frames", "160"]
    plan = run(*args, "--dry-run")["data"]
    assert plan["backend"] == options.backend
    assert plan["prompt_rows"] == 38 and not (root / "speech.wav").exists(), plan
    result = run(*args)["data"]
    assert result["backend"] == options.backend and result["seed"] == "42" and not result["truncated"]
    # Each step dispatches eight experts at all 40 backbone layers. The
    # final end-of-speech step consumes the last prompt/frame input too.
    accesses = result["expert_reads"] + result["expert_cache_hits"]
    assert accesses == (plan["prompt_rows"] + result["frames"]) * 40 * 8, result
    assert run(*args, expected=6)["error"]["code"] == "OUTPUT_EXISTS"
    second = "Please remember to bring your umbrella tomorrow morning."
    ref = run("tts", *backend, "--reference", "speech.wav", "--reference-text", text,
              "--text", second, "--seed", "42", "--out", "reply.wav", "--max-frames", "160")["data"]
    for name, script, data in [("speech.wav", text, result), ("reply.wav", second, ref)]:
        with wave.open(str(root / name)) as wav:
            assert wav.getframerate() == 44100 and wav.getsampwidth() == 2 and wav.getnchannels() == 1
            assert wav.getnframes() == 2048 * data["frames"]
            samples = array("h", wav.readframes(wav.getnframes()))
            assert max(samples) > 500 and min(samples) < -500
        assert data["backend"] == options.backend and not data["truncated"], data
        assert data["expert_reads"] > 0
        assert data["expert_device_bytes"] >= (24 << 20)
        if options.low_memory:
            if options.backend == "vulkan":
                assert data["vram_mib"] == 6144 and data["expert_device_bytes"] == 24 << 20
            assert data["dense_device_bytes"] + data["expert_device_bytes"] < (6144 << 20)
        if options.whisper:
            words = run("audio", "transcribe", name, "--language", "en",
                        "--model", str(options.whisper.resolve()))["data"]["text"]
            assert re.findall("[a-z]+", script.lower()) == re.findall("[a-z]+", words.lower()), words
        print(name, data)
