"""Record compiled artifacts and input provenance without executing a solver."""
from pathlib import Path
import ast
import datetime
import hashlib
import json
import subprocess

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build/cy_steady"


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    for name in ("scripts/run_cy_steady.py", "scripts/cy_steady_postprocess.py", "scripts/record_cy_steady_preparation.py"):
        ast.parse((ROOT / name).read_text())
    for name in ("run_cy_steady_check.sh", "scripts/build_cy_steady.sh"):
        subprocess.run(["bash", "-n", str(ROOT / name)], check=True)
    protected = json.loads((BUILD / "protected_before.json").read_text())
    changed = [path for path, digest in protected.items() if not Path(path).is_file() or sha(path) != digest]
    if changed:
        raise RuntimeError("Protected files changed: " + repr(changed))
    binaries = [BUILD / ("steady_" + mode) for mode in ("cpu", "gpu")]
    for binary in binaries:
        if not binary.is_file() or not binary.stat().st_mode & 0o111:
            raise RuntimeError("Compiled executable missing: " + str(binary))
        if any((ROOT / name).stat().st_mtime > binary.stat().st_mtime for name in ("src/cy_steady.cpp", "src/cy_steady_fields.h", "src/cy_stability_boundary.h")):
            raise RuntimeError("Source newer than executable; rebuild first: " + str(binary))
    images = subprocess.check_output(["/home/exouser/software/cuda-12.8/bin/cuobjdump", "--list-elf", str(binaries[1])], text=True)
    if "sm_80" not in images:
        raise RuntimeError("No sm80 CUDA device image found")
    commit = subprocess.check_output(["git", "-C", str(ROOT / "alternative_openlb/source"), "rev-parse", "HEAD"], text=True).strip()
    if commit != "4b911c38b0f94b52eaed8639900aefa38910b687":
        raise RuntimeError("Pinned OpenLB commit changed")
    paths = [ROOT / name for name in (
        "src/cy_steady.cpp", "src/cy_steady_fields.h", "src/cy_stability_boundary.h",
        "scripts/build_cy_steady.sh", "scripts/run_cy_steady.py", "scripts/cy_steady_postprocess.py",
        "scripts/record_cy_steady_preparation.py", "run_cy_steady_check.sh", "alternative_openlb/build/source_pin.json",
        "alternative_openlb/build/deps/libtinyxml.a", "alternative_openlb/build/deps/libz.a")]
    paths += [BUILD / name for name in ("steady_cpu", "steady_gpu", "cpu/core.a", "gpu/core.a", "configuration.json", "criteria.json", "transient_correction_audit.json", "source_inspection.json", "protected_before.json")]
    original = ROOT.parent / "carreau_yasuda_flow_check"
    paths += [original / name for name in ("config/benchmark.json", "scripts/reference.py", "results/reference_values.json", "results/reference_accuracy.json", "results/N50/run_configuration.json")]
    source = ROOT / "alternative_openlb/source/src"
    paths += sorted(source.rglob("*.h")) + sorted(source.rglob("*.hh"))
    record = {
        "status": "PREPARED_AND_COMPILED_ONLY", "prepared_at_UTC": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "simulations_executed_during_preparation": False, "benchmarks_executed_during_preparation": False,
        "verification_passed": None, "double_precision": True, "source_commit": commit,
        "compile_command": "bash scripts/build_cy_steady.sh > build/cy_steady/compile.log 2>&1",
        "record_preparation_command": "PYTHONDONTWRITEBYTECODE=1 python scripts/record_cy_steady_preparation.py",
        "run_command": "bash " + str(ROOT / "run_cy_steady_check.sh"),
        "compilation_exit_code": 0, "compile_log": str(BUILD / "compile.log"),
        "compilation_notes": "O3 and OpenMP8 host support, rebuilt isolated CPU/GPU cores; no fast-math or precision reduction. CUDA host/device warnings in stock symbolic/CPU instantiations retained in compile log; runtime correctness is not inferred from compilation.",
        "GPU_device_image_inventory": images.splitlines(),
        "protected_files_unchanged": True, "protected_file_count": len(protected),
        "executable_source_hashes": {str(path): sha(path) for path in paths},
    }
    (BUILD / "preparation.json").write_text(json.dumps(record, indent=2) + "\n")
    temporary = BUILD / "tmp"
    if temporary.exists() and not any(temporary.iterdir()):
        temporary.rmdir()
    print("Prepared CPU/GPU N50 binaries; no solver executed. Protected files unchanged:", len(protected))


if __name__ == "__main__":
    main()
