"""Reproduce the independent reference, N50/N100/N200, postprocessing and plots."""
import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
from run_case import run_case
from cleanup import clean

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--postprocess-only", action="store_true",
                        help="Use existing converged raw simulations; do not rerun OpenLB.")
    args = parser.parse_args()
    if Path(sys.prefix).name != "farzana":
        raise RuntimeError("Use the farzana Conda environment")
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    config = json.loads((ROOT/"config/benchmark.json").read_text())
    actions = []

    def step(argv, log, required=True):
        print("Running: "+shlex.join(argv), flush=True)
        with (ROOT/"logs"/log).open("w") as stream:
            stream.write("Command: "+shlex.join(argv)+"\n")
            stream.flush()
            result = subprocess.run(argv,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
        actions.append({"command":argv,"exit_code":result.returncode,"log":log})
        (ROOT/"logs/pipeline_status.json").write_text(json.dumps(actions,indent=2)+"\n")
        if required and result.returncode:
            raise RuntimeError(f"Failed step: {log}; exit={result.returncode}")
        return result.returncode

    python = [sys.executable]
    if not args.postprocess_only:
        step(["bash","scripts/build.sh"],"pipeline_build.log")
    step(python+["scripts/reference.py"],"reference.log")
    for n in config["resolutions"]:
        if not args.postprocess_only:
            if run_case(n,fresh=True):
                raise RuntimeError(f"N{n} failed or did not converge; finer runs not started")
        else:
            status = json.loads((ROOT/f"results/N{n}/run_status.json").read_text())
            if not status["converged"]:
                raise RuntimeError(f"N{n} has no converged saved numerical solution")
        step(python+["scripts/postprocess.py","--resolution",str(n)],f"N{n}_postprocess.log")
    summary_code = step(python+["scripts/summarize.py"],"summary.log",required=False)
    step(python+["scripts/plot_comparison.py"],"plotting.log")
    validation_code = step(python+["scripts/validate_saved_results.py"],"saved_results_validation.log",required=False)
    clean()
    if summary_code or validation_code:
        raise RuntimeError("Outputs saved, but a required check failed. Verification is not successful.")
    print("PASS: all three runs converged, required finest-grid targets passed, and saved results independently verified.")


if __name__ == "__main__":
    main()
