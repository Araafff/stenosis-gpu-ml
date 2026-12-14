"""Run exactly one OpenLB resolution, logging the actual executable output."""
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def run_case(n):
    config = json.loads((ROOT / "config/benchmark.json").read_text())
    if n not in config["resolutions"]:
        raise ValueError("Resolution is not in benchmark configuration")
    env = os.environ.copy()
    env.update(OMP_NUM_THREADS=str(config["omp_threads"]), OMP_PROC_BIND="close",
               OMP_PLACES="cores", OLB_NUM_THREADS="1")
    command = ["/usr/bin/time", "-v", str(ROOT / "build/channel_flow"),
               str(n), str(ROOT / f"results/N{n}")]
    log = ROOT / f"logs/N{n}_execution.log"
    with log.open("w") as stream:
        stream.write("Command: " + " ".join(command) + "\n")
        stream.write("Backend: CPU_SIMD (AVX2) + OpenMP, double\n")
        stream.write("OMP_NUM_THREADS=" + env["OMP_NUM_THREADS"] +
                     "; OMP_PROC_BIND=close; OMP_PLACES=cores; OLB_NUM_THREADS=1\n")
        stream.flush()
        result = subprocess.run(command, cwd=ROOT, env=env, stdout=stream,
                                stderr=subprocess.STDOUT)
    print(f"N{n} executable exit code: {result.returncode}; log: {log}", flush=True)
    if result.returncode:
        print(log.read_text()[-5000:])
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(run_case(int(sys.argv[1])))
