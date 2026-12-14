"""Bounded stenosis CPU/GPU tests after a specifically accepted saved straight CY FAIL.

Importing this module or using --check-only never launches OpenLB or queries GPU
hardware. Only the user-invoked default main path launches the bounded cases.
The original test runner, binaries, criteria and original outputs stay unchanged.
"""
from pathlib import Path
import argparse
import csv
import datetime
import fcntl
import json
import os
import re
import shutil
import subprocess
import sys
import time
import traceback

try:
    import run_tests as shared
except ModuleNotFoundError as error:
    raise SystemExit(f"Missing dependency in farzana: {error.name}. No case started.") from error

ROOT = Path(__file__).resolve().parents[1]
ORIGINAL = ROOT / "output/run_20261130T030522_618801Z"
PREPARATION = ROOT / "build/continuation_preparation.json"
SNAPSHOTS = ("full_target_start_fields.csv", "full_target_mid_fields.csv", "final_fields.csv")
CASE_FILES = ("configuration.json", "case_status.json", "diagnostics.csv", "geometry.csv",
              "wall_link_audit.csv", "execution.log") + SNAPSHOTS
ACCEPTED_STRAIGHT = ROOT / "output/continuation_run_20261130T033432_344413Z"
ACCEPTANCE = ROOT / "config/accepted_startup_exception.json"
CASES = (("stenosis40", "Newtonian"), ("stenosis40", "CY"))
PASS_STATUS = "PASS_BOUNDED_STENOSIS_CPU_GPU_TESTS_WITH_ACCEPTED_STRAIGHT_CY_EXCEPTION"


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, data):
    Path(path).write_text(json.dumps(shared.safe(data), indent=2, allow_nan=False) + "\n")


def changed_files(mapping):
    return [name for name, digest in mapping.items()
            if not Path(name).is_file() or shared.sha(name) != digest]


def file_snapshot(names):
    return {name: shared.sha(name) if Path(name).is_file() else None for name in names}


def runtime_preflight():
    """Validate frozen preparation without running a flow/hardware command."""
    prep = read_json(PREPARATION)
    changed = changed_files(prep["current_artifact_sha256"])
    if changed:
        raise RuntimeError("Prepared source/build/configuration/launcher changed; reprepare before execution: " + repr(changed))
    criteria = read_json(ROOT / "config/test_criteria.json")
    if criteria != prep["unchanged_criteria"]:
        raise RuntimeError("Original numerical or physical criteria changed; refused")
    original = read_json(ORIGINAL / "result.json")
    legacy = original["cases"]["straight_CY"]["legacy_vs_ported_cpu"]
    if legacy["all_passed"] is not False:
        raise RuntimeError("Expected original legacy FAIL is not present; refused to relabel it")
    # These are the preserved record of the legacy failure, not candidate CPU
    # output files: preserve their identity even if CPU reuse must be rejected.
    changed = changed_files(prep["legacy_record_sha256"])
    if changed:
        raise RuntimeError("Original legacy evidence changed: " + repr(changed))
    validate_accepted_straight(prep, criteria)
    return prep, criteria, original


def confirm_backend(folder, variant):
    config = read_json(folder / "configuration.json")
    log = (folder / "execution.log").read_text()
    if config["callback_variant"] != "ported_typed_callbacks" or not config["double_precision"]:
        raise RuntimeError("Expected ported double-precision case")
    if variant == "gpu":
        allocations = re.findall(r"GPU_BLOCK_ALLOCATION_CONFIRMED bytes=(\d+)", log)
        if (config["backend"] != "GPU_CUDA" or "NON_VMM_BRANCHING_COMPILED" not in log
                or not allocations or not all(0 < int(n) <= 512 * 1024**2 for n in allocations)):
            raise RuntimeError("Actual non-VMM OpenLB GPU block allocation not confirmed; CPU fallback refused")
        return {"backend": "GPU_CUDA", "actual_GPU_execution_confirmed": True,
                "GPU_block_allocation_bytes": [int(n) for n in allocations]}
    if config["backend"] != "CPU_SISD_OMP8" or "CPU_BLOCK_CONFIRMED threads=8" not in log:
        raise RuntimeError("Expected eight-thread ported CPU backend")
    return {"backend": "CPU_SISD_OMP8", "actual_GPU_execution_confirmed": False}


def validate_accepted_straight(prep, criteria):
    """Bind acceptance to historical bytes; no exemption for any new comparison."""
    changed = changed_files(prep["accepted_straight_sha256"])
    if changed:
        raise RuntimeError("Accepted historical evidence changed; continuation refused: " + repr(changed))
    acceptance = read_json(ACCEPTANCE)
    if acceptance["source_run"] != str(ACCEPTED_STRAIGHT) or not acceptance["user_authorized_continuation"]:
        raise RuntimeError("Specific user acceptance record is missing")
    if acceptance["scope"] != "Saved straight CY comparison only; new stenosis checks have no exception":
        raise RuntimeError("Unexpected exception scope")
    historical = read_json(ACCEPTED_STRAIGHT / "result.json")
    comparison = read_json(ACCEPTED_STRAIGHT / "straight_CY/comparison.json")
    if historical["cpu_gpu_status"] != "FAIL" or comparison["status"] != "FAIL":
        raise RuntimeError("Historical straight CY FAIL was relabelled")
    for step, checkpoint in comparison["full_target_checkpoints"].items():
        failures = {k: v for k, v in checkpoint.items() if isinstance(v, dict) and v.get("passed") is False}
        expected = acceptance["historical_failures"].get(step, {})
        if failures != expected:
            raise RuntimeError("Historical comparison is outside the accepted exact failure: " + step)
        if step != "8192" and checkpoint["all_passed"] is not True:
            raise RuntimeError("Later historical checkpoint did not pass")
    if read_json(ACCEPTED_STRAIGHT / "test_criteria.json") != criteria:
        raise RuntimeError("Criteria differ from the accepted run")
    recorded = read_json(ACCEPTED_STRAIGHT / "solver_preparation.json")
    if any(prep["current_artifact_sha256"].get(k) != h for k, h in recorded["artifact_sha256"].items()):
        raise RuntimeError("Solver source/build/configuration differs from accepted straight run")
    for variant in ("cpu", "gpu"):
        folder = ACCEPTED_STRAIGHT / "straight_CY" / variant
        confirm_backend(folder, variant)
        shared.validate_case(folder, "CY", "straight", variant, criteria)
    return acceptance


def archive_accepted_straight(out):
    destination = out / "accepted_straight_CY"
    destination.mkdir()
    for source, target in (("result.json", "original_result.json"), ("error.log", "original_error.log"),
                           ("straight_CY/comparison.json", "original_comparison.json"),
                           ("straight_CY/ported_cpu_vs_gpu.csv", "ported_cpu_vs_gpu.csv")):
        shutil.copy2(ACCEPTED_STRAIGHT / source, destination / target)
    for variant in ("cpu", "gpu"):
        folder = destination / variant
        folder.mkdir()
        for name in ("configuration.json", "case_status.json", "validation.json", "provenance.json", "execution.log"):
            shutil.copy2(ACCEPTED_STRAIGHT / "straight_CY" / variant / name, folder / name)
    shutil.copy2(ACCEPTANCE, out / "accepted_startup_exception.json")
    status = {"recorded_comparison_status": "FAIL", "user_accepted_for_continuation_only": True,
              "reclassified_as_PASS": False, "source_run": str(ACCEPTED_STRAIGHT),
              "acceptance_record": "../accepted_startup_exception.json", "blocks_new_stenosis_tests": False,
              "applies_to_new_test_failures": False}
    write_json(destination / "result.json", status)
    return status


def command_for(geometry, model, variant, criteria):
    return ["timeout", "--signal=TERM", "--kill-after=5s", str(criteria["per_case_timeout_s"]),
            str(ROOT / "build" / ("boundary_" + variant)), model, geometry,
            str(ROOT / f"config/inlets/{model}_N50.dat")]


def archive_legacy(out, original):
    destination = out / "legacy_comparison"
    destination.mkdir()
    files = {"result.json": "original_result.json", "error.log": "original_error.log",
             "preparation.json": "original_preparation.json",
             "straight_CY/legacy_vs_ported_cpu.csv": "legacy_vs_ported_cpu.csv",
             "straight_CY/legacy/execution.log": "legacy_execution.log"}
    for source, target in files.items():
        shutil.copy2(ORIGINAL / source, destination / target)
    cpu_log = ORIGINAL / "straight_CY/cpu/execution.log"
    if cpu_log.is_file():
        shutil.copy2(cpu_log, destination / "ported_cpu_execution.log")
    status = {"status": "FAIL", "original_overall_status": original["status"], "source_run": str(ORIGINAL),
              "comparison": original["cases"]["straight_CY"]["legacy_vs_ported_cpu"],
              "reclassified_or_tolerances_changed": False,
              "blocks_independent_ported_CPU_GPU_tests": False,
              "historical_ported_CPU_log_available": cpu_log.is_file()}
    write_json(destination / "result.json", status)
    return status


def compare_cases(cpu, gpu, destination, model, criteria):
    comparisons, tables = {}, []
    for checkpoint, filename in zip(criteria["inlet_startup"]["full_target_checkpoints"], SNAPSHOTS):
        diff, table = shared.compare(cpu, gpu, criteria["agreement"], .0035 if model == "Newtonian" else .16, filename)
        comparisons[str(checkpoint)] = diff
        table.insert(0, "completed_step", checkpoint)
        tables.append(table)
    shared.pd.concat(tables, ignore_index=True).to_csv(destination / "ported_cpu_vs_gpu.csv", index=False, float_format="%.17g")
    comparison = {"status": "PASS" if all(d["all_passed"] for d in comparisons.values()) else "FAIL",
                  "all_passed": all(d["all_passed"] for d in comparisons.values()),
                  "full_target_checkpoints": comparisons,
                  "criteria": "Unchanged saved test_criteria.json agreement; matching completed update/export stages."}
    write_json(destination / "comparison.json", comparison)
    return comparison


def execute_case(out, geometry, model, variant, criteria, result, save):
    name = geometry + "_" + model
    folder = out / name / variant
    folder.mkdir(parents=True, exist_ok=False)
    command = command_for(geometry, model, variant, criteria)
    env = dict(os.environ, OMP_NUM_THREADS="8", OMP_DYNAMIC="FALSE", OMP_MAX_ACTIVE_LEVELS="1")
    stage = {"case": name, "variant": variant, "command": command, "cwd": str(folder),
             "environment": {key: env[key] for key in ("OMP_NUM_THREADS", "OMP_DYNAMIC", "OMP_MAX_ACTIVE_LEVELS")},
             "status": "RUNNING"}
    result["stages"].append(stage)
    save()
    write_json(folder / "command.json", stage)
    print(f"{name} {variant}: {criteria['steps']} bounded steps, identical ramp and full-target hold", flush=True)
    start = time.perf_counter()
    with (folder / "execution.log").open("w") as log:
        code = subprocess.run(command, cwd=folder, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
    stage.update(exit_code=code, process_wall_s=time.perf_counter() - start,
                 status="EXIT_ZERO_PENDING_VALIDATION" if code == 0 else "FAIL")
    write_json(folder / "command.json", stage)
    save()
    if code:
        invalid = folder / "first_invalid.csv"
        if invalid.is_file():
            with invalid.open() as stream:
                rows = list(csv.DictReader(stream))
            if rows:
                stage["first_invalid_completed_state"] = rows[0]
        raise RuntimeError(f"{name}/{variant} stopped with exit {code}; see execution.log/first_invalid.csv; later cases not started")
    backend = confirm_backend(folder, variant)
    validation = shared.validate_case(folder, model, geometry, variant, criteria)
    stage["status"] = "PASS_COMPLETED_STATE_CHECKS_ONLY"
    write_json(folder / "command.json", stage)
    info = dict(validation, **backend, origin="MATCHED_CONTINUATION_RUN")
    write_json(folder / "validation.json", info)
    write_json(folder / "provenance.json", {"prepared_record": "../../continuation_preparation.json",
               "executable": command[4], "executable_sha256": shared.sha(command[4]),
               "raw_file_sha256": {name: shared.sha(folder / name) for name in CASE_FILES}})
    result["cases"][name][variant] = info
    save()
    return folder


def run(prep, criteria, original):
    out = ROOT / "output" / ("continuation_run_" + datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ"))
    out.mkdir(exist_ok=False)
    result = {"status": "PREPARING", "cpu_gpu_status": "NOT_RUN", "legacy_status": "FAIL",
              "purpose": "Bounded transient ported CPU/GPU boundary compatibility tests only",
              "steady_verification": False, "full_pilot_verification": False, "dataset_generation": False,
              "source_run": str(ACCEPTED_STRAIGHT), "legacy_source_run": str(ORIGINAL),
              "straight_CY_recorded_status": "FAIL", "straight_CY_exception_user_accepted": True,
              "cases": {g + "_" + m: {"status": "NOT_RUN"} for g, m in CASES},
              "stages": [], "numerical_tolerances_changed": False}

    def save():
        write_json(out / "result.json", result)

    lock = None
    try:
        lock = (ROOT / "build/execution.lock").open("a")
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        # Recheck after acquiring the shared original/continuation execution lock.
        prep, criteria, original = runtime_preflight()
        shutil.copy2(PREPARATION, out / "continuation_preparation.json")
        for name in ("test_criteria.json", "methods.json", "original_pilot.json", "openlb_pin.json", "startup_changes.json"):
            shutil.copy2(ROOT / "config" / name, out / name)
        shutil.copy2(ROOT / "build/preparation.json", out / "solver_preparation.json")
        result["legacy_comparison"] = archive_legacy(out, original)
        result["accepted_straight_CY"] = archive_accepted_straight(out)
        save()
        print("Historical legacy and straight CY CPU/GPU comparisons remain FAIL; the specific saved straight CY exception is user accepted for continuation only.", flush=True)
        print("Starting stenosis40 Newtonian CPU/GPU, then CY CPU/GPU; every new failure stops the run.", flush=True)
        with (out / "hardware.log").open("w") as log:
            code = subprocess.run(["nvidia-smi", "--query-gpu=name,uuid,driver_version,memory.total", "--format=csv,noheader"],
                                  stdout=log, stderr=subprocess.STDOUT, timeout=15).returncode
        if code:
            raise RuntimeError("GPU hardware query failed; no case started")
        result.update(status="RUNNING_INDEPENDENT_CPU_GPU_TESTS", cpu_gpu_status="RUNNING")
        save()
        for geometry, model in CASES:
            name = geometry + "_" + model
            result["cases"][name]["status"] = "RUNNING"
            cpu = execute_case(out, geometry, model, "cpu", criteria, result, save)
            gpu = execute_case(out, geometry, model, "gpu", criteria, result, save)
            comparison = compare_cases(cpu, gpu, out / name, model, criteria)
            result["cases"][name]["comparison"] = comparison
            result["cases"][name]["status"] = comparison["status"]
            save()
            if not comparison["all_passed"]:
                raise RuntimeError(name + " ported CPU/GPU comparison exceeds unchanged tolerances; later cases not started")
            print(name + ": PASS_BOUNDED_CPU_GPU_BOUNDARY_TEST_ONLY", flush=True)
        result.update(status=PASS_STATUS, cpu_gpu_status="PASS_BOUNDED_STENOSIS_CPU_GPU_TESTS_ONLY")
    except Exception as error:
        result.update(status="FAILED_CONTINUATION_CPU_GPU_TEST", cpu_gpu_status="FAIL",
                      reason=f"{type(error).__name__}: {error}")
        (out / "error.log").write_text(traceback.format_exc())
        for case in result["cases"].values():
            if case["status"] == "RUNNING":
                case["status"] = "FAIL_OR_INCOMPLETE"
    finally:
        originals_changed = changed_files(prep["legacy_record_sha256"])
        originals_changed += changed_files(prep["saved_cpu_sha256"])
        originals_changed += changed_files(prep["accepted_straight_sha256"])
        artifacts_changed = changed_files(prep["current_artifact_sha256"])
        result["original_evidence_unchanged"] = not originals_changed
        result["prepared_source_build_config_unchanged"] = not artifacts_changed
        if originals_changed or artifacts_changed:
            result.update(status="FAIL_PRESERVATION_OR_PROVENANCE", cpu_gpu_status="FAIL",
                          changed_paths=originals_changed + artifacts_changed)
        save()
        print("\nLegacy comparison: FAIL (unchanged)", flush=True)
        print("Historical straight CY CPU/GPU: FAIL (user accepted for continuation only)", flush=True)
        print("New stenosis CPU/GPU comparisons:", result["cpu_gpu_status"], flush=True)
        if "reason" in result:
            print("Reason:", result["reason"], flush=True)
        print("Output:", out, flush=True)
        print("Transient boundary tests only; no steady/full-pilot/dataset verification claimed.", flush=True)
        if lock is not None:
            lock.close()
    return 0 if result["cpu_gpu_status"] == "PASS_BOUNDED_STENOSIS_CPU_GPU_TESTS_ONLY" else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true", help="Read-only preparation/provenance checks; no simulations or GPU queries")
    args = parser.parse_args()
    try:
        prep, criteria, original = runtime_preflight()
        if args.check_only:
            print("CHECK_ONLY: historical legacy and straight CY comparisons remain FAIL; specific user acceptance verified.")
            print("Sequential plan: stenosis40 Newtonian CPU/GPU, then stenosis40 CY CPU/GPU. Straight CY is not rerun.")
            print("Unchanged ramp, physics, double precision and tolerances; no exception for any new case.")
            print("No simulations, hardware queries or job monitoring performed.")
            return 0
        return run(prep, criteria, original)
    except Exception as error:
        print(f"PREPARATION CHECK FAILED: {type(error).__name__}: {error}. No case started.", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
