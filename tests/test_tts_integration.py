"""Offline CUDA smoke test. Run python tests/test_tts_integration.py EXE WEIGHTS [WHISPER_MODEL]."""
from array import array
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import wave

exe, weights = [Path(p).resolve() for p in sys.argv[1:3]]
os.environ["SLOPFAB_NO_AUTO_UPDATE"] = "1"
with tempfile.TemporaryDirectory(prefix="slopfab-tts-") as directory:
    root = Path(directory)
    (root / "config.json").write_text(json.dumps({"schema_version": 1, "weight_paths": [str(weights)]}))

    def run(*args, expected=0):
        p = subprocess.run([exe, "--agent", "--config", "config.json", *args], cwd=root,
                           capture_output=True, encoding="utf-8", timeout=900)
        assert p.returncode == expected, (p.stderr, p.stdout[-500:])
        return json.loads(p.stdout.splitlines()[-1])

    text = "Hello there. The weather is beautiful today, so let us go for a walk."
    (root / "script.txt").write_text(text, encoding="utf-8-sig")
    args = ["tts", "--text-file", "script.txt", "--out", "speech.wav",
            "--seed", "42", "--max-frames", "160"]
    plan = run(*args, "--dry-run")["data"]
    assert plan["prompt_rows"] == 38 and not (root / "speech.wav").exists(), plan
    result = run(*args)["data"]
    assert result["backend"] == "cuda" and result["seed"] == "42" and not result["truncated"]
    assert run(*args, expected=6)["error"]["code"] == "OUTPUT_EXISTS"
    second = "Please remember to bring your umbrella tomorrow morning."
    ref = run("tts", "--reference", "speech.wav", "--reference-text", text,
              "--text", second, "--seed", "42", "--out", "reply.wav", "--max-frames", "160")["data"]
    for name, script, data in [("speech.wav", text, result), ("reply.wav", second, ref)]:
        with wave.open(str(root / name)) as wav:
            assert wav.getframerate() == 44100 and wav.getsampwidth() == 2 and wav.getnchannels() == 1
            assert wav.getnframes() == 2048 * data["frames"]
            samples = array("h", wav.readframes(wav.getnframes()))
            assert max(samples) > 500 and min(samples) < -500
        if len(sys.argv) > 3:
            words = run("audio", "transcribe", name, "--language", "en",
                        "--model", str(Path(sys.argv[3]).resolve()))["data"]["text"]
            assert re.findall("[a-z]+", script.lower()) == re.findall("[a-z]+", words.lower()), words
        print(name, data)
