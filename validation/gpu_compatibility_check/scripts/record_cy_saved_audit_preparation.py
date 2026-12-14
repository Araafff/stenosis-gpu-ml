"""Record audit fixes/probe builds without executing any numerical probe."""
from pathlib import Path
import ast
import datetime
import json
import subprocess
from cy_steady_postprocess import sha

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT/"build/cy_saved_audit"


def main():
    for name in ("cy_steady_postprocess.py","run_cy_steady.py","audit_cy_saved_results.py","run_cy_numerics_probe.py","record_cy_saved_audit_preparation.py"):
        ast.parse((ROOT/"scripts"/name).read_text())
    for name in ("run_cy_saved_audit.sh","run_cy_numerics_probe.sh","scripts/build_cy_identical_input_probe.sh"):
        subprocess.run(["bash","-n",str(ROOT/name)],check=True)
    protected=json.loads((BUILD/"protected_before.json").read_text())
    changed=[path for path,digest in protected.items() if not Path(path).is_file() or sha(path)!=digest]
    if changed:raise RuntimeError("Protected original output/build/source changed: "+repr(changed))
    old_path=ROOT/"build/cy_steady/preparation.json"
    prepared=json.loads(old_path.read_text())
    allowed={str(ROOT/"scripts/cy_steady_postprocess.py"),str(ROOT/"scripts/run_cy_steady.py")}
    actual_changes=[]
    for path,digest in prepared["executable_source_hashes"].items():
        actual=sha(path)
        if actual!=digest:
            if path not in allowed:raise RuntimeError("Unexpected prepared artifact change: "+path)
            actual_changes.append({"path":path,"old_sha256":digest,"new_sha256":actual})
            prepared["executable_source_hashes"][path]=actual
    prepared.update(status="METADATA_POSTPROCESSING_CORRECTION_ONLY",original_preparation=str(old_path),
                    metadata_correction="Compare all physical/numerical settings separately from backend/threads/fixed_steps; validate completed steps and final physical time against histories. Evaluate every predeclared CPU/GPU criterion.",
                    correction_changes=actual_changes,solver_binaries_rebuilt=False,
                    simulations_executed_during_this_correction=False,tolerances_changed=False,
                    original_outputs_preserved=True,updated_at_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat())
    (BUILD/"steady_preparation_corrected.json").write_text(json.dumps(prepared,indent=2)+"\n")
    audits=sorted((ROOT/"output").glob("cy_saved_audit_*"))
    if not audits:raise RuntimeError("Run the saved-data audit before recording probe inputs")
    audit=audits[-1];result=json.loads((audit/"result.json").read_text())
    if result["status"]!="FAILED_CPU_GPU_AGREEMENT_METADATA_FIXED" or not result["source_run_unchanged"]:
        raise RuntimeError("Usable preserved audit is required")
    artifacts=[ROOT/name for name in ("src/cy_identical_input_probe.cpp","scripts/build_cy_identical_input_probe.sh",
        "scripts/run_cy_numerics_probe.py","scripts/cy_steady_postprocess.py","scripts/record_cy_saved_audit_preparation.py",
        "run_cy_numerics_probe.sh")]
    artifacts += [BUILD/name for name in ("probe/probe_cpu","probe/probe_gpu","protected_before.json")]
    artifacts += [audit/"probe_inputs.csv",audit/"result.json"]
    source_run=Path(result["source_run"])
    artifacts += [source_run/"N50/cpu/run_configuration.json",source_run/"N50/gpu/run_configuration.json"]
    image=subprocess.check_output(["/home/exouser/software/cuda-12.8/bin/cuobjdump","--list-elf",str(BUILD/"probe/probe_gpu")],text=True)
    if "sm_80" not in image:raise RuntimeError("CUDA probe device image missing")
    manifest={"status":"PREPARED_AND_COMPILED_NOT_EXECUTED","input_audit":str(audit),
              "algebra_criteria":{"rtol":1e-12,"atol":1e-12,
                                  "scope":"Separate identical-input scalar/FD arithmetic check; never substitutes for original 1e-9 stored viscosity/OMEGA limits."},
              "flow_simulations_executed":False,"probe_executed":False,"double_precision":True,
              "maximum_rows":256,"timeout_s_per_backend":30,
              "source_commit":"4b911c38b0f94b52eaed8639900aefa38910b687",
              "build_command":"bash scripts/build_cy_identical_input_probe.sh > build/cy_saved_audit/probe_compile.log 2>&1",
              "compiler_options":"O3, same double-precision source, no fast-math, no changes to physical law or existing flow builds",
              "GPU_device_images":image.splitlines(),"protected_original_files_unchanged":True,
              "executable_source_hashes":{str(path):sha(path) for path in artifacts}}
    (BUILD/"probe_preparation.json").write_text(json.dumps(manifest,indent=2)+"\n")
    tmp=BUILD/"probe/tmp"
    if tmp.exists() and not any(tmp.iterdir()):tmp.rmdir()
    print("Metadata fix recorded; original outputs unchanged. Algebra probe compiled, not executed.")
    print("Saved-data audit:",audit)


if __name__=="__main__":main()
