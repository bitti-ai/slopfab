"""Model-free packing and unpacking of H3 latent archives."""
import json
import math
from pathlib import Path
import random
import struct
import subprocess
import sys
import tempfile

exe = str(Path(sys.argv[1]).resolve())


def archive(path, frames, shared_from=None):
    """A sampled 64x32 clip; latent frames repeat `shared_from` where it has them."""
    latents = (frames - 5) // 17 * 5 + 2
    audio = (frames * 5 + 1) // 3
    rng = random.Random(frames)
    video = [0.5 * math.sin(0.1 * i) + rng.gauss(0, 0.05) for i in range(latents * 2 * 96)]
    sound = [rng.gauss(0, 0.3) for _ in range(audio * 2 * 32)]
    if shared_from:
        video[:len(shared_from)] = shared_from
    vb, ab = len(video) * 4, len(sound) * 4
    header = {"__metadata__": {"slopfab_latents": "h3-av-v1", "width": "64", "height": "32",
                               "frames": str(frames), "fps": "24", "sampled": "1",
                               "transformer": "a \"quoted\" name"},
              "video_rows": {"dtype": "F32", "shape": [latents * 2, 96], "data_offsets": [0, vb]},
              "audio_rows": {"dtype": "F32", "shape": [audio * 2, 32],
                             "data_offsets": [vb, vb + ab]}}
    raw = json.dumps(header).encode()
    raw += b" " * (-len(raw) % 8)
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + struct.pack(f"<{len(video)}f", *video) +
                     struct.pack(f"<{len(sound)}f", *sound))
    return video


def floats(path):
    data = path.read_bytes()
    n = struct.unpack("<Q", data[:8])[0]
    body = data[8 + n:]
    return struct.unpack(f"<{len(body) // 4}f", body)


with tempfile.TemporaryDirectory(prefix="slopfab-latent-pack-") as directory:
    root = Path(directory)

    def run(*args, code=0):
        p = subprocess.run([exe, "--agent", "--config", str(root / "config.json"), *map(str, args)],
                           cwd=root, capture_output=True, text=True, timeout=120)
        assert p.returncode == code, (args, p.returncode, p.stdout, p.stderr)
        return json.loads(p.stdout.splitlines()[-1])

    source = root / "source"
    source.mkdir()
    base = archive(source / "base.safetensors", 39)
    archive(source / "longer.safetensors", 73, shared_from=base[:10 * 2 * 96])
    (source / "notes.txt").write_text("not an archive")
    originals = {p.name: p.read_bytes() for p in source.glob("*.safetensors")}

    # Bit-exact mode restores identical files.
    text = run("video", "pack-latents", "--out", "exact.h3z", "--lossless",
               source / "base.safetensors", source / "longer.safetensors")["text"]
    assert "packed 2 archives" in text and "mode: lossless" in text, text
    assert "longer.safetensors: 64x32, 73 frames, 22 latent frames, 12 new" in text, text
    assert (root / "exact.h3z").stat().st_size < sum(map(len, originals.values()))
    listing = run("video", "unpack-latents", "--input", "exact.h3z", "--list")["text"]
    assert "2 archives" in listing and "base.safetensors" in listing, listing
    assert not (root / "base.safetensors").exists()
    written = run("video", "unpack-latents", "--input", "exact.h3z", "--out-dir", "exact")["text"]
    assert written.count("wrote ") == 2, written
    for name, data in originals.items():
        assert (root / "exact" / name).read_bytes() == data, name

    # The default is lossy; a directory stands for the archives inside it.
    text = run("video", "pack-latents", "--out", "small.h3z", source)["text"]
    assert "packed 2 archives" in text and "decoder-weighted" in text and "rmse" in text, text
    assert (root / "small.h3z").stat().st_size < (root / "exact.h3z").stat().st_size
    run("video", "unpack-latents", "small.h3z", "--out-dir", "small", "--only", "longer.safetensors")
    assert not (root / "small" / "base.safetensors").exists()
    restored = root / "small" / "longer.safetensors"
    assert len(restored.read_bytes()) == len(originals["longer.safetensors"])
    worst = max(abs(a - b) for a, b in zip(floats(restored), floats(source / "longer.safetensors")))
    assert 0 < worst < 0.5, worst
    # A finer step is closer and larger; the step is reported back.
    text = run("video", "pack-latents", "--out", "fine.h3z", "--step", "0.01",
               "--no-decoder-weighting", source)["text"]
    assert "step 0.0100, unweighted" in text, text
    run("video", "pack-latents", "--out", "coarse.h3z", "--step", "0.2", "--no-decoder-weighting",
        source)
    assert (root / "fine.h3z").stat().st_size > (root / "coarse.h3z").stat().st_size
    run("video", "unpack-latents", "--input", "fine.h3z", "--out-dir", "fine")
    fine = max(abs(a - b) for a, b in zip(floats(root / "fine" / "longer.safetensors"),
                                          floats(source / "longer.safetensors")))
    assert fine < 0.05 and fine < worst, (fine, worst)
    # The restored archive is accepted wherever saved latents are.
    plan = subprocess.run([exe, "--config", str(root / "config.json"), "requests", "run",
                           "--prompt", "test", "--transformer", "missing-fixture.safetensors",
                           "--frames", "17", "--dry-run", "--continue-from", str(restored),
                           "--overlap-frames", "39", "--lock-overlap"],
                          cwd=root, capture_output=True, text=True, timeout=120)
    assert plan.returncode == 0 and "73 source + 17 new frames" in plan.stdout, (plan.stdout,
                                                                                plan.stderr)

    # Existing archives are never replaced silently.
    error = run("video", "unpack-latents", "--input", "small.h3z", "--out-dir", "small", code=6)
    assert error["error"]["code"] == "OUTPUT_EXISTS", error
    assert not (root / "small" / "base.safetensors").exists()
    run("video", "unpack-latents", "--input", "small.h3z", "--out-dir", "small", "--overwrite")
    assert (root / "small" / "base.safetensors").exists()

    for args in [("video", "pack-latents", "--out", "x.h3z"),
                 ("video", "pack-latents", source),
                 ("video", "pack-latents", "--out", "x.h3z", "--lossless", "--quality", "45", source),
                 ("video", "pack-latents", "--out", "x.h3z", "--quality", "45", "--step", "0.1", source),
                 ("video", "pack-latents", "--out", "x.h3z", "--quality", "5", source),
                 ("video", "pack-latents", "--out", "x.h3z", "--step", "0", source),
                 ("video", "pack-latents", "--out", "x.h3z", "--unknown", source),
                 ("video", "unpack-latents"),
                 ("video", "unpack-latents", "--input", "small.h3z", "--unknown")]:
        assert run(*args, code=2)["error"]["code"] == "INVALID_REQUEST", args
    assert not (root / "x.h3z").exists()
    empty = root / "empty"
    empty.mkdir()
    run("video", "pack-latents", "--out", "x.h3z", empty, code=2)
    for args in [("video", "pack-latents", "--out", "x.h3z", source / "notes.txt"),
                 ("video", "pack-latents", "--out", "x.h3z", source / "missing.safetensors"),
                 ("video", "unpack-latents", "--input", source / "base.safetensors"),
                 ("video", "unpack-latents", "--input", "small.h3z", "--only", "absent.safetensors",
                  "--out-dir", "absent")]:
        assert run(*args, code=1)["type"] == "error", args
    damaged = bytearray((root / "small.h3z").read_bytes())
    damaged[len(damaged) // 2] ^= 1
    (root / "damaged.h3z").write_bytes(damaged)
    error = run("video", "unpack-latents", "--input", "damaged.h3z", "--out-dir", "damaged", code=1)
    assert "damaged" in error["error"]["message"], error
    assert not list(root.glob("damaged/*.safetensors"))
print("Latent pack CLI tests passed")
