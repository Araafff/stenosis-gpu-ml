"""Record compiled trace provenance; execute no OpenLB programs."""
from pathlib import Path
import ast
import datetime
import json
import subprocess
from cy_steady_postprocess import sha

ROOT=Path(__file__).resolve().parents[1]
BUILD=ROOT/"build/cy_update_probe"


def main():
    for name in ("run_cy_update_probe.py","analyze_cy_update_evidence.py","record_cy_update_preparation.py"):
        ast.parse((ROOT/"scripts"/name).read_text())
    for name in ("run_cy_update_probe.sh","scripts/build_cy_update_probe.sh"):
        subprocess.run(["bash","-n",str(ROOT/name)],check=True)
    protected=json.loads((BUILD/"protected_before.json").read_text())
    changed=[path for path,digest in protected.items() if not Path(path).is_file() or sha(path)!=digest]
    if changed:raise RuntimeError("Original files changed: "+repr(changed))
    originals=ROOT/"output/cy_steady_run_20261129T231629_721159Z"
    limits=json.loads((originals/"criteria.json").read_text())["CPU_GPU_agreement"]
    criteria={"maximum_steps":32,"maximum_physical_time_s":.00064,"dt_s":.001/50,"N":50,
        "stop_window":"Stop after the first differing update input plus one complete following step; otherwise stop at32 steps. No automatic longer run.",
        "per_child_process_timeout_s":120,"maximum_cases":4,"maximum_GPU_allocation_MiB":512,
        "original_agreement_limits":limits,"original_tolerances_unchanged":True,
        "trace_definition":"First unequal finite numeric input, independent of existing accuracy thresholds; report earliest phase and representative cell plus unequal-cell count. Equal signed zeros count equal.",
        "recording":"Incoming populations, rho/u, momenta Pi tensor, raw Pi norm, old OMEGA and actual model parameters recorded around unchanged official collision. Boundary rho/u and FD derivative arrays recorded immediately before passing the same arrays to unchanged local CY reconstruction. Both updates' resulting OMEGA is stored.",
        "stages":["after_initialize","before_collision","after_collision","after_stream_before_boundaries","after_boundary_processors","after_completed"],
        "validity":"Original completed-state finite/range/Mach/density checks run at initialization and every complete step; temporary pressure raw moments between streaming and reconstruction remain provisional.",
        "controls":"Same extended descriptor with original unrecorded collision/boundary callbacks, using unsplit collideAndStream at matched steps. Compare per-backend fields under original agreement limits; instrumentation sensitivity prevents causal conclusions.",
        "storage":"Overwrite one binary communication snapshot per child; remove snapshots on exit. Keep compact per-stage extrema, first-event 3x3 context and one following step, configs, geometry and logs. No per-step permanent full-field dumps.",
        "limits_of_inference":"A short early trace may locate only normal arithmetic roundoff, not explain every long-time difference. Synchronization/diagnostic storage changes are disclosed and controls checked. No full-flow/stenosis verification claim."}
    (BUILD/"criteria.json").write_text(json.dumps(criteria,indent=2)+"\n")
    sources=[ROOT/name for name in ("src/cy_update_probe.cpp","src/cy_update_recording.h","src/cy_update_boundary.h","src/cy_update_capture.h",
        "src/cy_stability_boundary.h","src/cy_steady_fields.h","scripts/run_cy_update_probe.py","scripts/analyze_cy_update_evidence.py",
        "scripts/record_cy_update_preparation.py","scripts/build_cy_update_probe.sh","scripts/cy_steady_postprocess.py","run_cy_update_probe.sh",
        "build/cy_steady/cpu/core.a","build/cy_steady/gpu/core.a","alternative_openlb/build/deps/libtinyxml.a","alternative_openlb/build/deps/libz.a")]
    # The capture header name is explicit rather than inferred from a generated
    # filename, so metadata cannot silently omit a diagnostic dependency.
    for path in sources:
        if not path.is_file():raise FileNotFoundError(path)
    for backend in ("cpu","gpu"):
        binary=BUILD/("probe_"+backend)
        if not binary.is_file():raise FileNotFoundError(binary)
        for source in sources[:6]:
            if source.stat().st_mtime>binary.stat().st_mtime:raise RuntimeError("Source newer than compiled binary: "+str(source))
    images=subprocess.check_output(["/home/exouser/software/cuda-12.8/bin/cuobjdump","--list-elf",str(BUILD/"probe_gpu")],text=True)
    if "sm_80" not in images:raise RuntimeError("sm80 CUDA image missing")
    evidence=json.loads((BUILD/"saved_evidence.json").read_text())
    sources +=[BUILD/name for name in ("probe_cpu","probe_gpu","criteria.json","saved_evidence.json","protected_before.json")]
    sources +=[Path(path) for path in evidence["input_sha256"]]
    headers=ROOT/"alternative_openlb/source/src"
    sources +=sorted(headers.rglob("*.h"))+sorted(headers.rglob("*.hh"))
    prepared={"status":"PREPARED_AND_COMPILED_NOT_EXECUTED","prepared_at_UTC":datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "flow_simulations_executed_by_agent":False,"trace_executed":False,"double_precision":True,
        "source_commit":"4b911c38b0f94b52eaed8639900aefa38910b687","GPU_images":images.splitlines(),
        "build_command":"bash scripts/build_cy_update_probe.sh > build/cy_update_probe/compile.log 2>&1",
        "record_command":"PYTHONDONTWRITEBYTECODE=1 python scripts/record_cy_update_preparation.py",
        "launcher":"bash "+str(ROOT/"run_cy_update_probe.sh"),
        "physics":"Same N50 30x3mm channel, rho1060, pressure1.4/0Pa, exact CY constants, dt2e-5s and zero initial velocity; no body force or lattice-law changes. Short diagnostic duration only.",
        "compiler":"O3, double, OpenMP8 host, GPU_CUDA sm80 non-VMM branching; no fast-math. Original solvers and numerical law unchanged; new descriptor contains extra diagnostic fields.",
        "checks":"AST/bash syntax; 86-field schema/index checks; protocol framing on non-simulation child; compile/link and CUDA image inspection. No OpenLB executable launched.",
        "protected_original_files_unchanged":True,"protected_file_count":len(protected),
        "executable_source_hashes":{str(path):sha(path) for path in sources}}
    (BUILD/"preparation.json").write_text(json.dumps(prepared,indent=2)+"\n")
    tmp=BUILD/"tmp"
    if tmp.exists() and not any(tmp.iterdir()):tmp.rmdir()
    print("Trace compiled and recorded; no flow simulation executed. Protected originals:",len(protected))


if __name__=="__main__":main()
