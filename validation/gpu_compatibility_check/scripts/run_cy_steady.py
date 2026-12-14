"""User-launched N50 steady verification. No compilation or larger-grid follow-on."""
from pathlib import Path
import datetime
import fcntl
import hashlib
import importlib.util
import json
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build/cy_steady"
VERIFIED = ROOT.parent / "carreau_yasuda_flow_check"


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    out = ROOT / "output" / ("cy_steady_run_" + stamp)
    out.mkdir(parents=True, exist_ok=False)
    result = {"status": "PREPARING_EXECUTION", "N": 50, "verification_passed": False,
              "full_solver_or_stenosis_verification": False, "double_precision": True,
              "stages": [], "cases": {}, "configuration_source": str(VERIFIED),
              "limitations": ["One N50 straight-channel verification; no automatic N100/N200, stenosis or dataset runs.",
                              "CPU and GPU final fields must represent identical completed timestep and physical time.",
                              "Advancement timing includes explicit GPU completion synchronization, but excludes diagnostics and output. N50 speedup is not representative of a large dataset.",
                              "A finite short transient alone is insufficient; steady convergence, independent-reference accuracy and CPU/GPU agreement must all pass."]}

    def save():
        (out / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")

    def run_case(backend, steps=None):
        folder = out / "N50" / backend
        folder.mkdir(parents=True)
        command = [str(BUILD / ("steady_" + backend))]
        if steps is not None:
            command.append(str(steps))
        bounded = ["timeout", "--signal=TERM", "--kill-after=10s", str(configuration["maximum_wall_time_per_backend_s"]), *command]
        stage = {"name": "N50_" + backend, "command": bounded, "cwd": str(folder)}
        result["stages"].append(stage)
        result["status"] = "RUNNING_" + backend.upper()
        save()
        print(f"N50 {backend.upper()}: max physical time 10 s; wall-time limit {configuration['maximum_wall_time_per_backend_s']} s; progress saved in {out / (backend + '.log')}", flush=True)
        start = time.perf_counter()
        env = dict(__import__("os").environ, OMP_NUM_THREADS="8", OMP_DYNAMIC="FALSE", OMP_MAX_ACTIVE_LEVELS="1")
        with (out / (backend + ".log")).open("w") as log:
            code = subprocess.run(bounded, cwd=folder, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
        stage.update(exit_code=code, elapsed_process_s=time.perf_counter() - start)
        info = {"exit_code": code}
        status_path = folder / "run_status.json"
        if status_path.exists():
            info.update(json.loads(status_path.read_text()))
        else:
            info.update(status="TIMEOUT_OR_SETUP_ERROR", converged=False)
        log_text = (out / (backend + ".log")).read_text()
        info["backend_confirmed"] = ("CPU_BLOCK_CONFIRMED threads=8" in log_text if backend == "cpu" else
                                     "GPU_BLOCK_ALLOCATION_CONFIRMED bytes=" in log_text and "NON_VMM_BRANCHING_COMPILED" in log_text)
        result["cases"][backend] = info
        save()
        if not info["backend_confirmed"]:
            result["status"] = "BACKEND_NOT_CONFIRMED"
            raise RuntimeError("Actual backend/allocation not confirmed; CPU fallback refused")
        if code or not info.get("converged"):
            result["status"] = "FAILED_" + backend.upper() + "_CONVERGENCE_OR_VALIDITY"
            raise RuntimeError(f"{backend}: {info.get('status')} (exit {code}); no later case started")
        metrics = analyze_case(folder, reference, criteria, configuration)
        info["metrics"] = metrics
        save()
        print(backend.upper(), "converged at", info["physical_time_s"], "s; reference targets:", "PASS" if metrics["all_accuracy_targets_passed"] else "FAIL", flush=True)
        if not metrics["all_accuracy_targets_passed"]:
            result["status"] = "FAILED_" + backend.upper() + "_REFERENCE_TARGETS"
            raise RuntimeError("Independent-reference target failed; no later case started")
        return info

    save()
    try:
        import numpy as np
        import pandas as pd
        from cy_steady_postprocess import analyze_case, compare_backends, write_csv
        with (BUILD / "execution.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            corrected_preparation = ROOT / "build/cy_saved_audit/steady_preparation_corrected.json"
            preparation_path = corrected_preparation if corrected_preparation.exists() else BUILD / "preparation.json"
            preparation = json.loads(preparation_path.read_text())
            for path, digest in preparation["executable_source_hashes"].items():
                if not Path(path).is_file() or sha(path) != digest:
                    raise RuntimeError("Prepared artifact/input changed: " + path)
            configuration = json.loads((BUILD / "configuration.json").read_text())
            criteria = json.loads((BUILD / "criteria.json").read_text())
            for name in ("preparation.json", "configuration.json", "criteria.json", "transient_correction_audit.json", "source_inspection.json"):
                (out / name).write_bytes((preparation_path if name == "preparation.json" else BUILD / name).read_bytes())
            (out / "source_pin.json").write_bytes((ROOT / "alternative_openlb/build/source_pin.json").read_bytes())
            with (out / "hardware.log").open("w") as log:
                query = subprocess.run(["nvidia-smi", "--query-gpu=name,uuid,driver_version,memory.total", "--format=csv,noheader"], stdout=log, stderr=subprocess.STDOUT, timeout=15)
            if query.returncode:
                raise RuntimeError("GPU hardware query failed; no simulation started")
            # Import pure functions; never invoke reference.main(), which writes
            # into the original verification folder.
            spec = importlib.util.spec_from_file_location("preserved_cy_reference", VERIFIED / "scripts/reference.py")
            reference = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(reference)
            saved_reference = json.loads((VERIFIED / "results/reference_values.json").read_text())
            reference_accuracy = json.loads((VERIFIED / "results/reference_accuracy.json").read_text())
            if reference_accuracy.get("status") != "PASS":
                raise RuntimeError("Independent reference accuracy is not certified by the existing saved check")
            exact, looser = reference.scalar_values(True), reference.scalar_values(False)
            for key, value in exact.items():
                np.testing.assert_allclose(value, saved_reference[key], rtol=1e-12, atol=1e-14)
                np.testing.assert_allclose(value, looser[key], rtol=2e-9, atol=2e-12)
            np.testing.assert_allclose([reference.L, reference.H, reference.RHO, reference.PIN, reference.POUT, reference.MU0, reference.MUINF, reference.LAMBDA, reference.A, reference.NEXP],
                                       [configuration[key] for key in ("L_m", "H_m", "density_kg_per_m3", "inlet_gauge_pressure_Pa", "outlet_gauge_pressure_Pa", "mu_0_Pa_s", "mu_inf_Pa_s", "lambda_s", "a", "n")], rtol=0, atol=0)
            (out / "reference_values.json").write_text(json.dumps(exact, indent=2) + "\n")
            (out / "reference_accuracy_preserved.json").write_bytes((VERIFIED / "results/reference_accuracy.json").read_bytes())
            result["independent_reference_rechecked"] = True
            cpu = run_case("cpu")
            # GPU must independently pass convergence at the same physical time;
            # an earlier/later converged snapshot is not substituted.
            gpu = run_case("gpu", cpu["steps"])
            comparisons, timing = compare_backends(out / "N50/cpu", out / "N50/gpu", criteria)
            result["CPU_GPU_comparison"] = comparisons
            result["timing"] = timing
            rows = [{"metric": name, **value} for name, value in comparisons.items()]
            write_csv(pd.DataFrame(rows), out / "CPU_GPU_comparison.csv")
            summary = []
            for backend in ("cpu", "gpu"):
                summary.extend({"backend": backend, "metric": name, **item} for name, item in result["cases"][backend]["metrics"]["targets"].items())
            write_csv(pd.DataFrame(summary), out / "verification_metrics.csv")
            agreed = all(item["passed"] for item in comparisons.values())
            result.update(status="PASS_N50_STEADY_CHANNEL_VERIFICATION" if agreed else "FAILED_CPU_GPU_AGREEMENT", verification_passed=agreed)
            save()
    except Exception as error:
        if result["status"] in ("PREPARING_EXECUTION", "RUNNING_CPU", "RUNNING_GPU"):
            result["status"] = "ERROR"
        result.update(verification_passed=False, reason=str(error))
        (out / "error.log").write_text(traceback.format_exc())
        print("STOP:", error, flush=True)
    finally:
        try:
            protected = json.loads((BUILD / "protected_before.json").read_text())
            changed = [path for path, digest in protected.items() if not Path(path).is_file() or sha(path) != digest]
            result["protected_files_unchanged"] = not changed
            if changed:
                result.update(status="FAIL_PRESERVATION", verification_passed=False, changed_paths=changed)
        except Exception as error:
            result.update(status="ERROR_CHECKING_PRESERVATION", verification_passed=False, reason=str(error))
        save()
        saved = json.loads((out / "result.json").read_text())
        print("\nResult:", saved["status"], "\nOutput:", out, flush=True)
        if "timing" in saved:
            print("Synchronized advancement seconds (diagnostics/output excluded): CPU", saved["timing"]["CPU_advance_s"], "GPU", saved["timing"]["GPU_advance_s"], flush=True)
        print("N50 channel only; no stenosis, dataset generation or automatic refinement.", flush=True)
    return 0 if result["verification_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
