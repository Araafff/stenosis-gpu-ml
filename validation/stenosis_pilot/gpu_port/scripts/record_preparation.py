"""Check/record a prepared boundary port. Never execute OpenLB cases."""
from pathlib import Path
import ast
import datetime
import hashlib
import json
import subprocess
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
ALT=ROOT.parents[1]/"gpu_compatibility_check/alternative_openlb"


def sha(path):
    with Path(path).open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()


def main():
    for name in ("scripts/run_tests.py","scripts/record_preparation.py"):ast.parse((ROOT/name).read_text())
    for name in ("scripts/build.sh","run_gpu_boundary_test.sh"):subprocess.run(["bash","-n",str(ROOT/name)],check=True)
    protected=json.loads((ROOT/"build/protected_inputs.json").read_text())
    changed=[path for path,digest in protected.items() if not Path(path).is_file() or sha(path)!=digest]
    if changed:raise RuntimeError("Original relevant source/config/build input changed: "+repr(changed))
    previous=ROOT/"build/before_smooth_startup"
    previous_results=json.loads((previous/"earlier_results_sha256.json").read_text())
    changed=[path for path,digest in previous_results.items() if not Path(path).is_file() or sha(path)!=digest]
    if changed:raise RuntimeError("Earlier boundary-test output changed: "+repr(changed))
    criteria=json.loads((ROOT/"config/test_criteria.json").read_text())
    old_criteria=json.loads((previous/"config/test_criteria.json").read_text())
    for key in old_criteria:
        if key not in ("steps","physical_duration_s") and criteria[key]!=old_criteria[key]:raise RuntimeError("Original validity/agreement/physics criterion changed: "+key)
    assert criteria["steps"]==12288 and criteria["inlet_startup"]["ramp_steps"]==8192 and criteria["inlet_startup"]["full_target_steps"]==4096
    assert criteria["dt_s"]==old_criteria["dt_s"]==1.6e-5
    np.testing.assert_allclose(criteria["physical_duration_s"],criteria["steps"]*criteria["dt_s"],rtol=0,atol=1e-15)
    x=np.arange(8193,dtype=float)/8192
    factor=x*x*x*(10+x*(-15+6*x))
    assert factor[0]==0 and factor[-1]==1 and np.all(np.diff(factor)>=0) and np.all((factor>=0)&(factor<=1))
    inlet_audit={}
    for model in ("Newtonian","CY"):
        values=np.loadtxt(ROOT/f"config/inlets/{model}_N50.dat")
        np.testing.assert_allclose(values[:,0],np.arange(51)*.003/50,rtol=0,atol=1e-13)
        assert values.shape==(51,2) and values[0,1]==0 and values[-1,1]==0 and np.isfinite(values).all() and np.all(values[:,1]>=0)
        q=float(values[1:-1,1].sum()*.003/50)
        np.testing.assert_allclose(q,3e-5,rtol=1e-11,atol=0)
        inlet_audit[model]={"full_target_Q_m2_s":q,"full_target_max_u_m_s":float(values[:,1].max()),"ramp_target_Q_m2_s":[float(factor[j]*q) for j in (0,4096,8192)],"profile_sha256":sha(ROOT/f"config/inlets/{model}_N50.dat")}
    pin=json.loads((ROOT/"config/openlb_pin.json").read_text())
    commit=subprocess.check_output(["git","-C",str(ALT/"source"),"rev-parse","HEAD"],text=True).strip()
    if commit!=pin['commit']:raise RuntimeError("Alternative OpenLB commit changed")
    dirty=subprocess.check_output(["git","-C",str(ALT/"source"),"status","--porcelain"],text=True)
    if dirty:raise RuntimeError("Pinned OpenLB source has local modifications; inspect before recording provenance")
    original=ROOT.parent
    for local,source in (("src/geometry_and_wss.h","src/geometry_and_wss.h"),("src/legacy_end_boundaries.h","src/local_end_boundaries.h"),("config/pilot_config.h","build/pilot_config.h")):
        if sha(ROOT/local)!=sha(original/source):raise RuntimeError("Preserved input copy differs: "+local)
    expected=(original/"src/pilot_dynamics.h").read_text().replace("olb::descriptors::SCALAR_FIELD","olb::descriptors::FIELD_BASE<1>")
    if (ROOT/"src/pilot_dynamics.h").read_text()!=expected:raise RuntimeError("Collision copy differs beyond the scalar-field API migration")
    sources=list((ROOT/"src").glob("*.h"))+list((ROOT/"src").glob("*.cpp"))+list((ROOT/"config").rglob("*"))
    sources=[p for p in sources if p.is_file()]
    for mode in ("legacy","cpu","gpu"):
        binary=ROOT/"build"/("boundary_"+mode)
        if not binary.is_file() or not binary.stat().st_mode&0o111:raise RuntimeError("Missing compiled executable: "+str(binary))
        for source in sources:
            if source.suffix in (".h",".cpp") and source.stat().st_mtime>binary.stat().st_mtime:raise RuntimeError("Source newer than executable: "+str(source))
    images=subprocess.check_output(["/home/exouser/software/cuda-12.8/bin/cuobjdump","--list-elf",str(ROOT/"build/boundary_gpu")],text=True)
    if "sm_80" not in images:raise RuntimeError("CUDA sm80 image not found")
    artifacts=sources+[ROOT/name for name in ("scripts/run_tests.py","scripts/build.sh","scripts/record_preparation.py","run_gpu_boundary_test.sh",
        "build/boundary_cpu","build/boundary_gpu","build/boundary_legacy","build/protected_inputs.json","build/before_smooth_startup/earlier_results_sha256.json")]
    artifacts +=[Path(path) for path in protected]
    for relative in ("src/dynamics/nonNewtonianBGKdynamics.h","src/boundary/setBouzidiBoundary.h","src/boundary/interpolatedVelocity2D.h","src/boundary/interpolatedPressure2D.h","src/boundary/boundaryPostProcessors2D.h","src/boundary/boundaryPostProcessors2D.hh","src/utilities/finiteDifference2D.h","src/core/platform/gpu/cyclicAccessor.h","src/core/platform/gpu/cuda/column.hh","src/core/superLattice.hh","src/core/blockLattice.h","src/dynamics/momenta/elements.h","src/dynamics/momenta/aliases.h","src/dynamics/momenta/definitionRule.h"):
        artifacts.append(ALT/"source"/relative)
    record={"status":"PREPARED_AND_COMPILED_ONLY","prepared_at_UTC":datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "simulations_executed":False,"tests_executed":False,"full_pilot_verification":False,
        "alternative_source":str(ALT/"source"),"alternative_commit":commit,"alternative_working_tree_clean":True,
        "CUDA_device_images":images.splitlines(),"precision":"double","GPU_memory_strategy":"CUDA Branching (non-VMM), static_assert plus runtime block/allocation checks",
        "port_changes":["Host-only endpoint callbacks replaced with any_platform typed momenta/equilibrium processors; local CY strain/viscosity/stress equation preserved.",
                        "Corner priority remains zero as in original pilot; official Bouzidi wall processor, analytic Shape/distance and positions preserved.",
                        "Original collision recording wrapper unchanged except SCALAR_FIELD -> FIELD_BASE<1>, required by pinned alternative OpenLB API.",
                        "Extra auxiliary execution counters and independently bracketed Bouzidi population audit; these fields do not alter physical populations or viscosity.",
                        "Identical native PreCollide C2 inlet ramp updates only installed FixedVelocityMomentumGeneric::VELOCITY from unchanged target; a scalar parameter upload does not overwrite device populations or viscosity. No bulk Evaluation/Simulation transfers during startup."],
        "test_scope":"N50 original base domain, 12288 transient steps per case (8192 ramp,4096 full target; matched snapshots8192,10240,12288); straight and40% geometry, Newtonian constant-law limit andCY, original callbacksCPU/portedCPU/portedGPU. These are boundary-port tests, not complete pilot verification.",
        "compile_command":"bash scripts/build.sh > build/compilation.log 2>&1","compile_exit_code":0,
        "record_command":"PYTHONDONTWRITEBYTECODE=1 python scripts/record_preparation.py",
        "launch_command":"bash "+str(ROOT/"run_gpu_boundary_test.sh"),
        "checks":"C++ compile/link and CUDA image inspection; bash/AST syntax; inlet data compatibility/flux and schema checks; no OpenLB executable launched.",
        "startup_change_record":str(ROOT/"config/startup_changes.json"),"ramp_schedule_monotone_bounded_endpoints_checked":True,"inlet_profile_audit":inlet_audit,"earlier_run_outputs_unchanged":True,"earlier_run_files_verified":len(previous_results),"original_limits_and_agreement_tolerances_unchanged":True,
        "protected_original_inputs_unchanged":True,"protected_original_input_count":len(protected),
        "preservation":"All writes are confined to gpu_port; original CPU source/builds, simulation results and both OpenLB installations are untouched.",
        "artifact_sha256":{str(p):sha(p) for p in artifacts}}
    (ROOT/"build/preparation.json").write_text(json.dumps(record,indent=2)+"\n")
    temporary=ROOT/"build/tmp"
    if temporary.exists() and not any(temporary.iterdir()):temporary.rmdir()
    print("Three boundary-test executables compiled. No simulations/tests executed. Original relevant inputs unchanged:",len(protected))


if __name__=="__main__":main()
