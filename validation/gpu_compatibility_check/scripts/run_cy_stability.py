"""User-launched, bounded CY boundary correction experiment; no steady-flow claim."""
from pathlib import Path
import csv
import datetime
import fcntl
import hashlib
import json
import math
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build/cy_stability"


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_rows(path):
    with Path(path).open() as stream:
        return list(csv.DictReader(stream))


def json_safe(value):
    if isinstance(value, dict):
        return {k: json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [json_safe(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return "NaN" if math.isnan(value) else "+Inf" if value > 0 else "-Inf"
    return value


def main():
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    out = ROOT / "output" / ("cy_stability_run_" + stamp)
    out.mkdir(parents=True, exist_ok=False)
    result = {
        "status": "RUNNING", "compatibility_success": False,
        "full_flow_verification": False, "physics_changed": False,
        "timestep_changed": False, "double_precision": True,
        "boundary_method_change": "Local FD shear -> official CY viscosity -> local stress relaxation, including wall corners",
        "stages": [], "cases": {},
        "limitations": [
            "A short transient compatibility test cannot verify steady flow or the stenosis pilot.",
            "CUDA snapshots synchronize stages; measured wall time includes diagnostics and is not a GPU performance benchmark.",
            "Only incomplete pressure-node raw moments are deferred between streaming and reconstruction. Interior and completed-state checks remain strict.",
            "Boundary consistency is a demonstrated defect; whether this correction suffices is determined by these runs, not asserted in advance.",
            "Stored viscosity and stress-derived shear can refer to different update stages in the interior. They are saved and compared, never replaced.",
            "Both backends in a diagnostic pair are attempted to distinguish shared failure from GPU-specific failure. Each process stops immediately at its first validity violation.",
        ],
    }

    def save():
        (out / "result.json").write_text(json.dumps(json_safe(result), indent=2, allow_nan=False) + "\n")

    def run_case(mode, backend, criteria):
        label = mode + "_" + backend
        folder = out / label
        folder.mkdir()
        command = [str(BUILD / ("stability_" + backend))]
        if mode == "original":
            command.append("--original-boundary")
        bounded = ["timeout", "--signal=TERM", "--kill-after=5s", str(criteria["bounds"]["per_execution_timeout_s"]), *command]
        stage = {"name": label, "command": bounded, "cwd": str(folder)}
        result["stages"].append(stage)
        save()
        print("Stage:", label, flush=True)
        start = time.perf_counter()
        with (out / (label + ".log")).open("w") as log:
            code = subprocess.run(bounded, cwd=folder, stdout=log, stderr=subprocess.STDOUT).returncode
        stage.update(exit_code=code, elapsed_wall_s=time.perf_counter() - start)
        status_path = folder / "diagnostic_status.json"
        info = json.loads(status_path.read_text()) if status_path.exists() else {"status": "ERROR_OR_TIMEOUT"}
        info["exit_code"] = code
        log_text = (out / (label + ".log")).read_text()
        info["backend_confirmed"] = (
            "CPU_BLOCK_CONFIRMED" in log_text if backend == "cpu" else
            "GPU_BLOCK_ALLOCATION_CONFIRMED bytes=" in log_text and "NON_VMM_BRANCHING_COMPILED" in log_text
        )
        info["CPU_fallback_permitted"] = False
        for name in ("first_limit", "first_invalid"):
            path = folder / (name + ".csv")
            if path.exists():
                # Raw strings retain exact stored precision, including any nan/inf.
                info[name + "_cells"] = read_rows(path)
        if (folder / "run_configuration.json").exists():
            info["configuration"] = json.loads((folder / "run_configuration.json").read_text())
            expected = json.loads((BUILD / "configuration.json").read_text())
            expected["local_CY_boundary"] = mode == "corrected"
            for key, value in expected.items():
                actual = info["configuration"].get(key)
                same = actual == value if isinstance(value, (bool, str, int)) else isinstance(actual, (int, float)) and math.isclose(actual, value, rel_tol=1e-14, abs_tol=1e-16)
                if not same:
                    raise RuntimeError(f"Unexpected configuration for {label}: {key}={actual!r}, expected {value!r}")
        else:
            info["configuration_missing"] = True
        extrema = folder / "extrema_history.csv"
        if extrema.exists():
            completed = [row for row in read_rows(extrema) if row["completed"] == "1"]
            info["completed_states_checked"] = len(completed)
            info["last_completed_step"] = int(completed[-1]["step"]) if completed else None
            info["max_completed_Mach"] = max((float(row["max_Mach"]) for row in completed), default=None)
            info["max_completed_density_range"] = max((float(row["relative_density_range"]) for row in completed), default=None)
            info["max_completed_boundary_constitutive_difference_Pa_s"] = max((float(row["max_boundary_mu_law_difference_Pa_s"]) for row in completed), default=None)
        info["passed"] = (
            info.get("status") == "FINITE" and code == 0 and info["backend_confirmed"]
            and not info.get("configuration_missing", False)
            and info.get("last_completed_step") == 205
            and info.get("completed_states_checked") == 206
            and info["max_completed_Mach"] < .05 and info["max_completed_density_range"] < .01
        )
        result["cases"][label] = info
        save()
        print(label + ":", info["status"], "step", info.get("step", info.get("steps")), info.get("reason", ""), flush=True)
        return info

    try:
        import numpy as np
        with (BUILD / "execution.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            prep = json.loads((BUILD / "preparation.json").read_text())
            for path, digest in prep["executable_source_hashes"].items():
                if not Path(path).is_file() or sha(path) != digest:
                    raise RuntimeError("Prepared artifact changed: " + path)
            criteria = json.loads((BUILD / "criteria.json").read_text())
            for name in ("criteria.json", "source_inspection.json", "configuration_changes.json", "configuration.json", "preparation.json"):
                (out / name).write_bytes((BUILD / name).read_bytes())
            (out / "source_pin.json").write_bytes((ROOT / "alternative_openlb/build/source_pin.json").read_bytes())
            with (out / "hardware.log").open("w") as hardware_log:
                hardware = subprocess.run(["nvidia-smi", "--query-gpu=name,uuid,driver_version,memory.total", "--format=csv,noheader"], stdout=hardware_log, stderr=subprocess.STDOUT, timeout=15)
            if hardware.returncode:
                raise RuntimeError("GPU query failed; see hardware.log. No simulation started.")
            result["physical_duration_s"] = json.loads((BUILD / "configuration.json").read_text())["duration_s"]
            for mode in ("original", "corrected"):
                for backend in ("cpu", "gpu"):
                    info = run_case(mode, backend, criteria)
                    if not info["backend_confirmed"]:
                        raise RuntimeError("Backend/allocation not confirmed; fallback refused: " + mode + "_" + backend)
                    if mode == "original" and info["status"] not in ("HYDRODYNAMIC_LIMIT", "FIRST_INVALID", "FINITE"):
                        raise RuntimeError("Original diagnostic failed before usable evidence; stop")
            original = [result["cases"]["original_" + backend] for backend in ("cpu", "gpu")]
            result["original_failure_reproduced_on_both"] = all(item["status"] == "HYDRODYNAMIC_LIMIT" and item.get("step") == 22 and "DENSITY_RANGE" in item.get("reason", "") for item in original)
            a, b = (result["cases"]["corrected_" + backend] for backend in ("cpu", "gpu"))
            if not (a["passed"] and b["passed"]):
                result["status"] = "CORRECTED_CASE_FAILED_VALIDITY"
                result["conclusion"] = "The local boundary consistency correction did not establish finite low-Mach CPU/GPU compatibility. Inspect first-limit/invalid diagnostics. No further parameter adjustment was made."
            else:
                def fields(backend):
                    rows = read_rows(out / ("corrected_" + backend) / "final_compact.csv")
                    keys = ("ux_m_per_s", "uy_m_per_s", "rho_lattice", "mu_Pa_s", "omega", "shear_rate_s_1")
                    coordinates = [(int(row["ix"]), int(row["iy"]), int(row["material"])) for row in rows]
                    data = np.array([[float(row[key]) for key in keys] for row in rows], dtype=np.float64)
                    all_numeric = np.array([[float(value) for key, value in row.items() if key != "phase"] for row in rows], dtype=np.float64)
                    if not np.isfinite(all_numeric).all() or len(rows) != 49 * 13 or len(set(coordinates)) != len(rows):
                        raise RuntimeError("Nonfinite, missing, or duplicate final field cells")
                    if any(int(row["step"]) != 205 or row["phase"] != "after_boundaries" for row in rows):
                        raise RuntimeError("Final fields must represent identical completed timestep 205")
                    return coordinates, data
                ac, av = fields("cpu")
                bc, bv = fields("gpu")
                if ac != bc:
                    raise RuntimeError("CPU/GPU coordinates or materials differ")
                if a["configuration"] != b["configuration"]:
                    raise RuntimeError("CPU/GPU configurations differ")
                denominator = np.linalg.norm(av[:, :2])
                if denominator <= 1e-15:
                    raise RuntimeError("Zero flow cannot establish compatibility")
                delta = np.abs(av - bv)
                metrics = {
                    "velocity_relative_L2": float(np.linalg.norm(av[:, :2] - bv[:, :2]) / denominator),
                    "velocity_max_absolute_m_s": float(delta[:, :2].max()),
                    "density_max_absolute_lattice": float(delta[:, 2].max()),
                    "viscosity_max_absolute_Pa_s": float(delta[:, 3].max()),
                    "omega_max_absolute": float(delta[:, 4].max()),
                    "shear_rate_max_absolute_s_1": float(delta[:, 5].max()),
                }
                result["CPU_GPU_comparison"] = {
                    key: {"value": value, "tolerance": criteria["CPU_GPU_criteria"][key], "passed": value <= criteria["CPU_GPU_criteria"][key]}
                    for key, value in metrics.items()
                }
                with (out / "comparison_metrics.csv").open("w") as stream:
                    writer = csv.writer(stream)
                    writer.writerow(["metric", "value", "tolerance", "passed"])
                    for key, value in result["CPU_GPU_comparison"].items():
                        writer.writerow([key, format(value["value"], ".17g"), value["tolerance"], value["passed"]])
                passed = all(item["passed"] for item in result["CPU_GPU_comparison"].values())
                result.update(status="PASS_SHORT_TRANSIENT_COMPATIBILITY_ONLY" if passed else "CPU_GPU_NUMERICAL_MISMATCH", compatibility_success=passed)
                result["conclusion"] = "Validity and agreement decisions use saved, completed states at equal physical duration. Boundary correction efficacy is separate from steady-flow verification."
    except Exception as error:
        result.update(status="ERROR", reason=str(error))
        print("STOP:", error, flush=True)
    finally:
        try:
            protected = json.loads((BUILD / "protected_before.json").read_text())
            changed = [path for path, digest in protected.items() if not Path(path).is_file() or sha(path) != digest]
            result["protected_files_unchanged"] = not changed
            if changed:
                result.update(status="FAIL_PRESERVATION", compatibility_success=False, changed_paths=changed)
        except Exception as error:
            result.update(status="ERROR_CHECKING_PRESERVATION", compatibility_success=False, reason=str(error))
        save()
        # Reopen the saved status rather than reporting an unsaved in-memory conclusion.
        saved = json.loads((out / "result.json").read_text())
        print("\nResult:", saved["status"], "\nOutput:", out, flush=True)
        print("Short CY CPU/GPU compatibility only; no stenosis or steady-flow verification.", flush=True)
        for name, info in saved["cases"].items():
            if info.get("first_limit_cells"):
                locations = [(r["x_m"], r["y_m"], r["material"]) for r in info["first_limit_cells"]]
                print(name, "first limit:", info.get("reason"), "step:", info.get("step"), "locations (min rho, max rho, max speed):", locations, flush=True)
    return 0 if result["compatibility_success"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
