"""Drama 3 CLI argument validation, no GPU or weights required."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import wave

os.environ["SLOPFAB_NO_AUTO_UPDATE"] = "1"
exe = str(Path(sys.argv[1]).resolve())
with tempfile.TemporaryDirectory() as folder:
    root = Path(folder)
    (root / "script.txt").write_text("Hello, world!", encoding="utf-8-sig")
    with wave.open(str(root / "source.wav"), "wb") as w:
        w.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        w.writeframes(bytes(32000))
    original = (root / "source.wav").read_bytes()
    base = ["--text", "Hello"]
    for args, message in [
        ([], "use slopfab tts"),
        (["--text", "  "], "non-empty"),
        (["--text", "<|speaker:16|> hello"], "speaker"),
        (["--text", "<|im_end|>"], "speaker"),
        (base + ["--text-file", "script.txt"], "use slopfab tts"),
        (base + ["--model", "yue2"], "drama3"),
        (base + ["--backend", "cpu"], "Vulkan"),
        (base + ["--backend", "vulkan", "--vram-mib", "0"], "--vram-mib"),
        (base + ["--backend", "vulkan", "--vram-mib", "1.5"], "--vram-mib"),
        (base + ["--backend", "vulkan", "--transformer", "missing"], "missing Drama 3"),
        (base + ["--reference", "source.wav"], "pair each"),
        (base + ["--reference-text", "Hi"], "pair each"),
        (base + ["--reference", "source.wav", "--reference-text", "Hi"], "silent"),
        (base + ["--reference", "source.wav", "--reference-text", "Hi",
                 "--out", "source.wav", "--overwrite"], "differ"),
        (base + ["--out", "out.abc"], "FILE.wav"),
        (base + ["--seed", "-2"], "--seed"),
        (base + ["--seed", "1", "--seed", "2"], "duplicate"),
        (base + ["--top-p", "0"], "--top-p"),
        (base + ["--top-k", "0"], "--top-k"),
        (base + ["--temperature", "nan"], "--temperature"),
        (base + ["--max-frames", "8193"], "--max-frames"),
        (base + ["--out"], "missing value"),
        (base + ["--unknown", "bad"], "unknown tts"),
        (["--text-file", "script.txt", "--transformer", "missing"], "missing Drama 3"),
        (["--text", "--help", "--transformer", "missing"], "missing Drama 3"),
    ]:
        result = subprocess.run([exe, "--agent", "--config", "config.json", "tts", *args],
                                cwd=root, capture_output=True, encoding="utf-8", timeout=10)
        error = json.loads(result.stdout.splitlines()[-1])
        assert result.returncode and error["type"] == "error", (args, result)
        assert message in error["error"]["message"], (args, error)
    assert (root / "source.wav").read_bytes() == original
    assert not (root / "speech.wav").exists()
