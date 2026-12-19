"""Optional offline check with the local encoder and four Refined heads.

Run python tests/test_sheetsage_integration.py EXE MODEL HEADS [cuda|vulkan|cpu]
"""
import json
import math
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile
import wave

exe, model, heads = (str(Path(arg).resolve()) for arg in sys.argv[1:4])
backend = sys.argv[4] if len(sys.argv) > 4 else "auto"
with tempfile.TemporaryDirectory(prefix="sheetsage-") as directory:
    root = Path(directory)
    source = root / "scale.wav"
    score = root / "scale.abc"

    def run(folder=heads):
        result = subprocess.run(
            [exe, "--agent", "audio", "abc", str(source), "--model", model, "--heads", folder,
             "--backend", backend, "--out", str(score)], cwd=root, capture_output=True,
            encoding="utf-8", timeout=600, env={**os.environ, "SLOPFAB_NO_AUTO_UPDATE": "1"})
        events = [json.loads(line) for line in result.stdout.splitlines()]
        assert events and (events[-1]["type"] == "result") == (result.returncode == 0), result
        return events[-1]

    def audio(data):
        with wave.open(str(source), "wb") as wav:
            wav.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
            wav.writeframes(data)

    audio(bytes(48000))
    assert "missing SheetSage2-Refined head" in run(str(root))["error"]["message"]
    assert "silent audio" in run()["error"]["message"]
    assert not score.exists()

    # Check the phrase contour since octave, meter and key estimates can vary.
    scale = [60, 62, 64, 65, 67, 69, 71, 72]
    samples = bytearray()
    for midi in scale + scale[::-1]:
        freq = 440 * 2 ** ((midi - 69) / 12)
        for t in range(12000):
            envelope = min(1, t / 240, (12000 - t) / 720)
            sample = 18000 * envelope * math.sin(2 * math.pi * freq * t / 24000)
            samples.extend(struct.pack("<h", int(sample)))
    audio(samples)
    data = run()["data"]
    assert data["model"] == "SheetSage2-Refined"
    assert backend == "auto" or data["backend"] == backend
    abc = score.read_text(encoding="utf-8")
    assert abc == data["abc"] and abc.startswith("X:1\nM:") and abc.endswith("|]\n"), data
    assert data["bars"] >= 2 and data["notes"] >= 12, data
    body = re.sub(r'"[^"]*"|\[[MQ]:[^\]]*\]', "", abc.split("\n", 5)[-1])
    melody = "".join(c for c in body.upper() if c in "ABCDEFG")
    assert "DEFGAB" in melody and "BAGFED" in melody, data
    assert run()["type"] == "error" and score.read_text(encoding="utf-8") == abc
    print(data)
