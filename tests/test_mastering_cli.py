"""Device-free song mastering, metering and manual DSP tests."""
from array import array
import json
import math
import os
import random
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import wave

exe = Path(sys.argv[1]).resolve()
os.environ["SLOPFAB_NO_AUTO_UPDATE"] = "1"
rate = 48000


def tone(hz, amplitude, seconds=1, phase=0):
    return [amplitude * math.sin(phase + 2 * math.pi * hz * i / rate)
            for i in range(round(rate * seconds))]


def write(name, left, right=None):
    data = left if right is None else [x for pair in zip(left, right) for x in pair]
    pcm = array("h", (round(x * 32767) for x in data))
    if sys.byteorder == "big":
        pcm.byteswap()
    with wave.open(str(root / name), "wb") as w:
        w.setparams((1 if right is None else 2, 2, rate, 0, "NONE", "not compressed"))
        w.writeframes(pcm.tobytes())


def floats(name):
    data = (root / name).read_bytes()
    assert struct.unpack_from("<H", data, 20)[0] == 3
    return [v[0] for v in struct.iter_unpack("<f", data[data.index(b"data") + 8:])]


def run(*args, fail=None):
    r = subprocess.run([exe, "--agent", "--config", "config.json", "audio", *args],
                       capture_output=True, cwd=root, encoding="utf-8", timeout=30)
    event = json.loads(r.stdout.splitlines()[-1])
    if fail:
        assert r.returncode and fail in event["error"]["message"], (args, r)
    else:
        assert r.returncode == 0 and event["ok"], (args, r)
        return event.get("data", event)


with tempfile.TemporaryDirectory(prefix="slopfab-mastering-") as directory:
    root = Path(directory)
    source = tone(1000, .1)
    write("tone.wav", source)
    write("stereo.wav", source, source)
    mono = run("analyze", "tone.wav")["input"]
    stereo = run("analyze", "stereo.wav")["input"]
    # A -20 dBFS peak sine at 1 kHz is roughly -23 LUFS in mono.
    assert abs(mono["integrated_lufs"] + 23) < .08, mono
    assert abs(stereo["integrated_lufs"] - mono["integrated_lufs"] - 3.0103) < .001
    assert abs(mono["sample_peak_dbfs"] + 20) < .001
    # Odd-length PCM24 requires a RIFF pad byte. DAWs also use
    # WAVE_FORMAT_EXTENSIBLE to identify packed 24-bit PCM.
    write("odd.wav", source[:44101])
    run("edit", "odd.wav", "--format", "pcm24")
    packed = (root / "odd.edited.wav").read_bytes()
    assert len(packed) == 44 + 44101 * 3 + 1 and packed[-1] == 0
    fmt = struct.pack("<HHIIHHHHI", 0xfffe, 1, 44100, 44100 * 3, 3, 24, 22, 24, 4)
    fmt += bytes.fromhex("01000000 0000 1000 8000 00aa00389b71")
    body = b"WAVEfmt " + struct.pack("<I", len(fmt)) + fmt + packed[36:]
    (root / "daw.wav").write_bytes(b"RIFF" + struct.pack("<I", len(body)) + body)
    daw = run("analyze", "daw.wav")
    assert daw["sample_rate"] == 44100 and abs(daw["duration_seconds"] - 44101/44100) < 1e-8
    assert abs(daw["input"]["sample_peak_dbfs"] - mono["sample_peak_dbfs"]) < .001
    write("gated.wav", source + [0.] * rate * 2 + tone(1000, .001))
    assert abs(run("analyze", "gated.wav")["input"]["integrated_lufs"] + 23) < 1

    def edit(*args, src="tone.wav"):
        return run("edit", src, "--out", "edit.wav", "--overwrite", *args)

    neutral = edit()
    assert neutral["input"] == neutral["output"]
    assert abs(edit("--eq", "1000:+6:1")["output"]["rms_dbfs"] - mono["rms_dbfs"] - 6) < .03
    assert abs(edit("--gain", "-3")["output"]["rms_dbfs"] - mono["rms_dbfs"] + 3) < .01
    assert edit("--hpf", "2000")["output"]["rms_dbfs"] < mono["rms_dbfs"] - 11
    assert edit("--comp", "-35:4:2:100")["output"]["rms_dbfs"] < mono["rms_dbfs"] - 6
    assert edit("--sat", "24")["output"]["rms_dbfs"] < mono["rms_dbfs"] - 2
    write("sides.wav", source, tone(500, .1))
    edit("--width", "0", src="sides.wav")
    data = floats("edit.wav")
    assert data[::2] == data[1::2]
    assert edit("--width", "150", src="sides.wav")["output"]["side_fraction"] > .65
    write("impulse.wav", [1.] + [0.] * (rate-1))
    edit("--reverb", "20", src="impulse.wav")
    assert max(map(abs, floats("edit.wav")[100:])) > .01
    write("peaks.wav", tone(rate/4, 1.15, phase=math.pi/4))
    peaks = edit("--limiter", "-2", src="peaks.wav")
    assert peaks["input"]["true_peak_dbtp"] > peaks["input"]["sample_peak_dbfs"] + 2
    assert -2.35 < peaks["output"]["true_peak_dbtp"] <= -2.29
    assert peaks["limiter_reduction_db"] > 2
    assert edit("--lufs", "-14", "--limiter", "-1")["target_met"]
    impossible = edit("--lufs", "-6", "--limiter", "-12")
    assert not impossible["target_met"] and impossible["output"]["true_peak_dbtp"] < -11.99

    write("short.wav", source[:rate // 4])
    short = run("master", "short.wav", "--dry-run")
    assert short["input"]["integrated_lufs"] is None and short["loudness_gain_db"] == 0
    assert short["output"]["sample_peak_dbfs"] is not None
    # No division by zero or noise injection below the absolute gate.
    for n in (1, rate):
        write("silence.wav", [0.] * n)
        silent = run("master", "silence.wav", "--dry-run")
        assert silent["output"]["integrated_lufs"] is None
        assert silent["output"]["true_peak_dbtp"] is None and not silent["target_met"]
    assert not (root / "silence.mastered.wav").exists()
    templates = run("master", "--list-templates")["templates"]
    assert {t["name"] for t in templates} == {
        "universal", "fire", "clarity", "tape", "natural", "spatial", "cinematic", "punch"}
    for t in templates:
        result = run("master", "stereo.wav", "--template", t["name"], "--dry-run")
        assert result["settings"]["lufs"] == t["lufs"] and result["target_met"], result
        assert result["output"]["true_peak_dbtp"] < -.999
    assert not (root / "stereo.mastered.wav").exists()
    write("bass.wav", tone(75, .2))
    bass = run("master", "bass.wav", "--dry-run")["settings"]
    mid = run("master", "tone.wav", "--dry-run")["settings"]
    assert float(bass["eq"][0].split(":")[-1]) < float(mid["eq"][0].split(":")[-1])
    wide = run("master", "sides.wav", "--template", "spatial", "--dry-run")
    assert abs(wide["settings"]["width"] - 100) < .001
    custom = {"base": "fire", "hpf": 45, "eq": ["low:150:1", "high:5000:-2"],
              "comp": "off", "lufs": -18}
    (root / "mix.json").write_text(json.dumps(custom))
    song = run("master", "stereo.wav", "--target-lufs", "-15", "--template", "mix.json",
               "--eq", "500:2:1.5", "--eq", "2000:-1", "--width", "95")
    s = song["settings"]
    assert s["lufs"] == -15 and s["hpf"] == 45 and s["comp"] == "off" and s["sat"] > 0
    assert s["eq"] == ["500:2:1.5", "2000:-1:1"] and s["width"] == 95
    out = root / "stereo.mastered.wav"
    with wave.open(str(out)) as w:
        assert (w.getnchannels(), w.getframerate(), w.getnframes(), w.getsampwidth()) == (2, rate, rate, 3)
    assert abs(run("analyze", out.name)["input"]["integrated_lufs"] + 15) < .1
    # Resolved settings can be used directly as a standalone template.
    (root / "fixed.json").write_text(json.dumps(s))
    run("master", "stereo.wav", "--template", "fixed.json", "--out", "fixed.wav")
    assert (root / "fixed.wav").read_bytes() == out.read_bytes()
    original = out.read_bytes()
    run("master", "stereo.wav", fail="already exists")
    assert original == out.read_bytes()
    run("master", "stereo.wav", "--out", "stereo.wav", "--overwrite", fail="separate")
    for args, message in [
        (["--eq", "1000"], "--eq"), (["--eq", "26000:1:1"], "frequency"),
        (["--gain", "+-3"], "invalid"), (["--sat", "nan"], "invalid"), (["--width", "-1"], "width"),
        (["--comp", "-15:0"], "ratio"), (["--lufs", "0"], "LUFS"),
        (["--limiter", "1"], "ceiling"), (["--template", "invalid"], "template"),
        (["--gain", "26", "--format", "pcm16"], "would clip"),
        (["--lufs", "-15", "--target-lufs", "-10"], "duplicate"),
    ]:
        run("edit", "tone.wav", *args, fail=message)
    # H3 neural restoration must keep sample count, phase and stereo balance
    # across chunk boundaries, including an incomplete final window.
    run("edit", "tone.wav", "--audio-restore", ".5", fail="32 kHz")
    run("edit", "tone.wav", "--audio-restore", "1.1", fail="mix")
    rate = 32000
    rng = random.Random(21)
    clean = tone(440, .22, 1.17)
    noisy = [x + rng.gauss(0, .02) for x in clean]
    write("noisy.wav", noisy, [-x for x in noisy])
    result = run("edit", "noisy.wav", "--audio-restore", "1", "--out", "restored.wav")
    assert result["audio_restore"] == 1
    processed = floats("restored.wav")
    assert len(processed) == 2 * len(noisy) and all(math.isfinite(x) for x in processed)
    assert max(abs(l + r) for l, r in zip(processed[::2], processed[1::2])) < 1e-6
    def error(samples):
        return sum((x - y)**2 for x, y in zip(samples, clean))
    assert error(processed[::2]) < .9 * error(noisy)
    run("edit", "noisy.wav", "--audio-restore", "0", "--out", "bypass.wav")
    run("edit", "noisy.wav", "--out", "plain.wav")
    assert floats("bypass.wav") == floats("plain.wav")
    write("zeros.wav", [0.] * 1001)
    run("edit", "zeros.wav", "--audio-restore", ".5", "--out", "silent.wav")
    assert floats("silent.wav") == [0.] * 1001
    assert not list(root.glob("*.slopfab-reserved"))
print("Song metering, templates, editing, peak limiting and WAV protection passed")
