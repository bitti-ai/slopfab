"""Run one saved Ideogram job in isolation and sample whole-device VRAM/utilization.

Use the same job with baseline and candidate DLLs. Profiling never modifies the
image batch plan/status. nvidia-smi samples include desktop/other GPU processes;
compare runs on an otherwise idle GPU. Timings come from the C API worker.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", required=True, type=Path)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--library", type=Path, default=Path("build/Release/slopfab.dll"))
    parser.add_argument("--work", type=Path, default=Path("build/ideogram-perf"))
    args = parser.parse_args()
    if not args.tag or Path(args.tag).name != args.tag or args.tag in (".", ".."):
        parser.error("--tag must be a filename component")
    args.work.mkdir(parents=True, exist_ok=True)
    job = json.loads(args.job.read_text(encoding="utf-8"))
    output = args.work / (args.tag + ".png")
    if output.exists():
        parser.error("output already exists; choose a fresh tag")
    job.update(id=args.tag, output=str(output.resolve()))
    job_path = output.with_suffix(".job.json")
    job_path.write_text(json.dumps(job, indent=2), encoding="utf-8")
    samples = []
    with output.with_suffix(".log").open("w", encoding="utf-8") as log:
        proc = subprocess.Popen([sys.executable, str(Path(__file__).with_name("ideogram_batch.py")),
                                 "--worker", str(job_path), "--library", str(args.library)],
                                stdout=log, stderr=subprocess.STDOUT)
        try:
            while proc.poll() is None:
                row = subprocess.check_output([
                    "nvidia-smi", "--id=0",
                    "--query-gpu=memory.used,utilization.gpu,power.draw",
                    "--format=csv,noheader,nounits"], text=True).strip()
                samples.append([time.time(), *[float(v) for v in row.split(",")]])
                time.sleep(.5)
        finally:
            if proc.poll() is None:
                proc.terminate()
            proc.wait()
    output.with_suffix(".gpu.json").write_text(json.dumps(samples), encoding="utf-8")
    if proc.returncode:
        raise RuntimeError(f"worker exited {proc.returncode}; see {output.with_suffix('.log')}")
    metrics = json.loads(output.with_suffix(".metrics.json").read_text(encoding="utf-8"))
    metrics.update(library=str(args.library.resolve()), samples=len(samples),
                   peak_device_mib=max(s[1] for s in samples),
                   mean_device_utilization=sum(s[2] for s in samples) / len(samples))
    output.with_suffix(".benchmark.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
