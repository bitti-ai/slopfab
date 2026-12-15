"""Verify first-use extraction in isolated processes with no adjacent DLLs."""

from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


def main(fixture, sdk):
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        exe = shutil.copy(fixture, root)
        local = root / "local cache"
        with (root / "checkpoint.safetensors").open("wb") as file:
            header = b'{"w":{"dtype":"I8","shape":[67108864],"data_offsets":[0,67108864]}}'
            file.write(len(header).to_bytes(8, "little"))
            file.write(header)
            file.truncate(file.tell() + (64 << 20))

        def run(option="1"):
            env = dict(os.environ, LOCALAPPDATA=str(local), SLOPFAB_DIRECTSTORAGE=option)
            return subprocess.check_output([exe], cwd=root, env=env, text=True, timeout=10).strip()

        assert run("0") == "staged"
        assert not local.exists()
        local.touch()  # A regular file prevents creating the cache directory.
        assert run() == "staged"
        local.unlink()

        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(run, ["1"] * 4))
        assert results == ["enabled"] * 4, results
        (cache,) = (local / "slopfab" / "directstorage").iterdir()
        api, core = cache / "dstorage.dll", cache / "dstoragecore.dll"
        assert set(cache.iterdir()) == {api, core}
        for path in (api, core):
            assert path.read_bytes() == (sdk / path.name).read_bytes()
            os.utime(path, (1000000000, 1000000000))
        assert run() == "enabled"
        assert all(path.stat().st_mtime == 1000000000 for path in (api, core))

        with api.open("r+b") as file:
            file.write(b"XX")  # Same length, wrong bytes.
        core.write_bytes(b"partial")
        assert run() == "enabled"
        for path in (api, core):
            assert path.read_bytes() == (sdk / path.name).read_bytes()


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
