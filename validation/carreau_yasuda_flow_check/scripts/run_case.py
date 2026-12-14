"""Run exactly one OpenLB resolution, logging the actual executable output."""
import json
import os
from pathlib import Path
import subprocess
import sys
import hashlib
import argparse
import time

ROOT = Path(__file__).resolve().parents[1]


def run_case(n, fresh=False):
    config = json.loads((ROOT / "config/benchmark.json").read_text())
    if n not in config["resolutions"]:
        raise ValueError("Resolution is not in benchmark configuration")
    env = os.environ.copy()
    env.update(OMP_NUM_THREADS=str(config["omp_threads"]), OMP_PROC_BIND="close",
               OMP_PLACES="cores", OLB_NUM_THREADS="1")
    directory = ROOT/f"results/N{n}"
    directory.mkdir(parents=True, exist_ok=True)
    if fresh:
        for name in ("checkpoint.bin","checkpoint.tmp","run_status.json","convergence_history.csv"):
            (directory/name).unlink(missing_ok=True)
    elif (directory/"physical_configuration.json").exists():
        if json.loads((directory/"physical_configuration.json").read_text()) != config:
            raise RuntimeError("Saved case configuration differs; do not resume with changed physics")
    if not fresh and (directory/"run_status.json").exists():
        status=json.loads((directory/"run_status.json").read_text())
        if status["converged"]:
            print(f"N{n} already has converged saved outputs; use --fresh to reproduce from rest.")
            return 0
    (directory/"physical_configuration.json").write_text(json.dumps(config,indent=2)+"\n")
    command = ["/usr/bin/time", "-v", str(ROOT / "build/channel_flow"),
               str(n), str(directory), "2"]
    log = ROOT / f"logs/N{n}_execution.log"
    continuing=(directory/"checkpoint.bin").exists()
    with log.open("a" if continuing else "w") as stream:
        stream.write("Command: " + " ".join(command) + "\n")
        stream.write("Backend: CPU_SIMD (AVX2) + OpenMP, double\n")
        stream.write("Installed CY collision uses scalar fallback on CPU_SIMD blocks.\n")
        stream.write("Executable SHA256: "+hashlib.sha256((ROOT/"build/channel_flow").read_bytes()).hexdigest()+"\n")
        stream.write("OMP_NUM_THREADS=" + env["OMP_NUM_THREADS"] +
                     "; OMP_PROC_BIND=close; OMP_PLACES=cores; OLB_NUM_THREADS=1\n")
        stream.flush()
        while True:
            start=time.monotonic()
            result = subprocess.run(command, cwd=ROOT, env=env, stdout=stream,
                                    stderr=subprocess.STDOUT)
            stream.flush()
            segments_path=ROOT/f"logs/N{n}_execution_segments.json"
            segments=json.loads(segments_path.read_text()) if segments_path.exists() and not fresh else []
            fresh=False
            segments.append({"exit_code":result.returncode,"wall_seconds":time.monotonic()-start,
                             "checkpoint_continuation":result.returncode==3})
            segments_path.write_text(json.dumps(segments,indent=2)+"\n")
            if result.returncode==3:
                print(f"N{n}: committed numerical checkpoint; continuing next chunk.",flush=True)
                stream.write("\nRestarting from committed OpenLB checkpoint.\n")
                stream.flush()
                continue
            break
    print(f"N{n} executable exit code: {result.returncode}; log: {log}", flush=True)
    if result.returncode:
        print(log.read_text()[-5000:])
    return result.returncode


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("resolution",type=int)
    parser.add_argument("--fresh",action="store_true")
    args=parser.parse_args()
    raise SystemExit(run_case(args.resolution,fresh=args.fresh))
