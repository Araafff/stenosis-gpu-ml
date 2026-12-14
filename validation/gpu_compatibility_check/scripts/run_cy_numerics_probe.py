"""Run a bounded identical-input algebra probe only, never a flow simulation."""
from pathlib import Path
import datetime
import json
import subprocess
import traceback
import numpy as np
from cy_steady_postprocess import read_csv, sha

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build/cy_saved_audit"


def main():
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    out = ROOT / "output" / ("cy_identical_input_run_" + stamp)
    out.mkdir(exist_ok=False)
    result = {"status": "RUNNING", "flow_simulation_executed": False,
              "OpenLB_GPU_flow_verification": False, "original_steady_agreement_status": "FAILED_CPU_GPU_AGREEMENT",
              "steady_tolerances_changed": False, "double_precision": True, "stages": [],
              "purpose": "Separate identical-input law/FD arithmetic differences from differences between distinct saved CPU/GPU velocity stencils. This cannot test update ordering or long-time trajectory divergence."}
    def save():
        (out/"result.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    try:
        prepared = json.loads((BUILD/"probe_preparation.json").read_text())
        for path,digest in prepared["executable_source_hashes"].items():
            if not Path(path).is_file() or sha(path)!=digest:
                raise ValueError("Prepared artifact changed: "+path)
        audit = Path(prepared["input_audit"])
        configuration = json.loads((Path(json.loads((audit/"result.json").read_text())["source_run"])/"N50/cpu/run_configuration.json").read_text())
        expected={"N":50,"dx_m":.003/50,"dt_s":.001/50,"rho_kg_m3":1060,"mu_zero_Pa_s":.16,"mu_inf_Pa_s":.0035,"lambda_s":8.2,"a":.64,"n":.2128}
        if any(configuration.get(key)!=value for key,value in expected.items()):
            raise ValueError("Saved case does not match the compiled N50 algebra parameters")
        (out/"probe_inputs.csv").write_bytes((audit/"probe_inputs.csv").read_bytes())
        (out/"preparation.json").write_bytes((BUILD/"probe_preparation.json").read_bytes())
        for backend in ("cpu","gpu"):
            command=["timeout","--signal=TERM","--kill-after=5s","30",str(BUILD/"probe"/("probe_"+backend)),str(out/"probe_inputs.csv"),str(out/(backend+".csv"))]
            stage={"backend":backend,"command":command};result["stages"].append(stage);save()
            print("Identical-input algebra only:",backend,flush=True)
            with (out/(backend+".log")).open("w") as log:
                code=subprocess.run(command,cwd=out,stdout=log,stderr=subprocess.STDOUT).returncode
            stage["exit_code"]=code
            if code:raise RuntimeError(backend+" algebra executable failed; see its log")
            if backend=="gpu" and "GPU_ALGEBRA_KERNEL_EXECUTED" not in (out/"gpu.log").read_text():
                raise RuntimeError("CUDA algebra execution was not confirmed; fallback refused")
        cpu,gpu=(read_csv(out/(label+".csv")) for label in ("cpu","gpu"))
        if not np.isfinite(cpu.to_numpy()).all() or not np.isfinite(gpu.to_numpy()).all():
            raise ValueError("Nonfinite algebra output")
        if len(cpu)!=len(gpu) or not 0<len(cpu)<=256:
            raise ValueError("Input/output row-count mismatch")
        np.testing.assert_array_equal(cpu.row,gpu.row)
        np.testing.assert_array_equal(cpu.gamma_s_1,gpu.gamma_s_1)
        result["identical_input_comparison"]={}
        for column in ("mu_Pa_s","omega","FD_gamma_s_1","FD_mu_Pa_s","FD_omega"):
            delta=abs(cpu[column].to_numpy()-gpu[column].to_numpy())
            limit=prepared["algebra_criteria"]["atol"]+prepared["algebra_criteria"]["rtol"]*abs(cpu[column].to_numpy())
            i=int(np.argmax(delta));result["identical_input_comparison"][column]={"maximum_absolute_difference":float(delta[i]),"input_row_at_maximum":i,"passed":bool(np.all(delta<=limit))}
        passed=all(item["passed"] for item in result["identical_input_comparison"].values())
        result.update(status="PASS_IDENTICAL_INPUT_ALGEBRA_ONLY" if passed else "IDENTICAL_INPUT_ALGEBRA_DIFFERS",algebra_agreement_passed=passed)
        result["interpretation"]="Even a passing identical-input probe leaves the original strict steady viscosity/OMEGA comparison failed. It isolates only these sampled primitive operations; full-flow accumulated arithmetic/update differences remain outside this probe."
    except Exception as error:
        result.update(status="ERROR",error=f"{type(error).__name__}: {error}")
        (out/"error.log").write_text(traceback.format_exc())
    finally:
        protected=json.loads((BUILD/"protected_before.json").read_text())
        changed=[path for path,digest in protected.items() if not Path(path).is_file() or sha(path)!=digest]
        result["protected_files_unchanged"]=not changed
        if changed:result.update(status="FAIL_PRESERVATION",changed_paths=changed)
        save();print("Result:",result["status"],"\nOutput:",out,flush=True)
        print("No flow simulation. Original steady result and tolerances remain unchanged.",flush=True)
    return 0 if result["status"]=="PASS_IDENTICAL_INPUT_ALGEBRA_ONLY" else 2


if __name__=="__main__":
    raise SystemExit(main())
