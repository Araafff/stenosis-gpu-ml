"""Build, run N50/N100/N200 in order, postprocess, plot, and verify."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
from run_case import run_case

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--postprocess-only", action="store_true",
                        help="Use existing converged raw simulations; do not compile or simulate.")
    args = parser.parse_args()
    if Path(sys.prefix).name != "farzana":
        raise RuntimeError("Run this script in the farzana Conda environment")
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    config = json.loads((ROOT / "config/benchmark.json").read_text())
    baseline = ROOT / "logs/protected_files_before.json"
    if not baseline.exists():
        files = [ROOT.parent / "Figure_1A_Graph_Data.xlsx"]
        files.extend(p for folder in (ROOT.parent / "viscosity_check",
                                      Path("/home/exouser/software/olb-1.9r0"))
                     for p in folder.rglob("*") if p.is_file())
        hashes = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(files)}
        baseline.write_text(json.dumps(hashes, indent=2)+"\n")
    original = json.loads(baseline.read_text())
    assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest() == h for p, h in original.items())
    actions = []

    def command(argv, logfile, require_success=True):
        print("Running: " + shlex.join(argv), flush=True)
        with (ROOT / "logs" / logfile).open("w") as stream:
            stream.write("Command: " + shlex.join(argv)+"\n")
            stream.flush()
            result = subprocess.run(argv, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
        actions.append({"command": argv, "exit_code": result.returncode, "log": logfile})
        (ROOT / "logs/pipeline_status.json").write_text(json.dumps(actions, indent=2)+"\n")
        if require_success and result.returncode:
            raise RuntimeError(f"Step failed, exit {result.returncode}: {logfile}")
        return result.returncode

    python = [sys.executable]
    if not args.postprocess_only:
        command(["bash", "scripts/build.sh"], "pipeline_build.log")
    command(python+["scripts/analytical_reference.py"], "analytical_reference.log")
    for n in config["resolutions"]:
        if not args.postprocess_only:
            code = run_case(n)
            if code:
                raise RuntimeError(f"N{n} failed or did not converge; finer simulations were not started")
        else:
            status = json.loads((ROOT / f"results/N{n}/run_status.json").read_text())
            if not status["converged"]:
                raise RuntimeError(f"N{n} has no converged saved simulation")
        command(python+["scripts/postprocess.py", "--resolution", str(n)], f"N{n}_postprocess.log")
    summary_code = command(python+["scripts/summarize.py"], "summary.log", require_success=False)
    command(python+["scripts/plot_comparison.py"], "plotting.log")
    command(python+["scripts/validate_saved_results.py"], "saved_results_validation.log")
    if summary_code:
        raise RuntimeError("Simulation outputs and plots saved, but project verification targets failed")
    print("PASS: all three runs converged, finest-grid targets passed, and saved artifacts verified.")


if __name__ == "__main__":
    main()
