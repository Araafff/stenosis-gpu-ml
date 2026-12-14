"""Read existing algebra/steady outputs; never launch or modify a simulation."""
from pathlib import Path
import datetime
import json
import numpy as np
import pandas as pd
from cy_steady_postprocess import read_csv,sha
from audit_cy_saved_results import boundary_fd,location,law

ROOT=Path(__file__).resolve().parents[1]
BUILD=ROOT/"build/cy_update_probe"
STEADY=ROOT/"output/cy_steady_run_20261129T231629_721159Z"
ALGEBRA=ROOT/"output/cy_identical_input_run_20261130T010532_694087Z"


def main():
    out=ROOT/"output"/("cy_update_evidence_"+datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ"))
    out.mkdir(exist_ok=False)
    original={str(p):sha(p) for folder in (STEADY,ALGEBRA) for p in folder.rglob("*") if p.is_file()}
    alg_a,alg_b=[read_csv(ALGEBRA/(label+".csv")) for label in ("cpu","gpu")]
    np.testing.assert_array_equal(alg_a.row,alg_b.row)
    np.testing.assert_array_equal(alg_a.gamma_s_1,alg_b.gamma_s_1)
    algebra_saved=json.loads((ALGEBRA/"result.json").read_text())
    algebra_criteria=json.loads((ALGEBRA/"preparation.json").read_text())["algebra_criteria"]
    algebra={"saved_status":algebra_saved["status"],"rows_per_backend":len(alg_a),
             "sampling":"16 discrete saved inputs from eight coordinates, sampled from the distinct CPU and GPU steady fields; not a continuous range sweep and not a collision/update test.",
             "criteria":algebra_criteria,"tested_ranges_and_errors":{}}
    for column in ("gamma_s_1","mu_Pa_s","omega","FD_gamma_s_1","FD_mu_Pa_s","FD_omega"):
        delta=abs(alg_a[column]-alg_b[column]).to_numpy();i=int(np.argmax(delta))
        algebra["tested_ranges_and_errors"][column]={"CPU_minimum":float(alg_a[column].min()),"CPU_maximum":float(alg_a[column].max()),
            "maximum_absolute_error":float(delta[i]),"row_at_maximum":i,
            "all_rows_passed":bool(np.all(delta<=algebra_criteria["atol"]+algebra_criteria["rtol"]*abs(alg_a[column].to_numpy())))}
        if column in algebra_saved["identical_input_comparison"]:
            assert float(delta[i])==algebra_saved["identical_input_comparison"][column]["maximum_absolute_difference"]
    a,b=[read_csv(STEADY/f"N50/{label}/raw_field.csv").sort_values(["ix","iy"]).reset_index(drop=True) for label in ("cpu","gpu")]
    c=json.loads((STEADY/"N50/cpu/run_configuration.json").read_text())
    x,y=[read_csv(ALGEBRA/(label+".csv")) for label in ("cpu","gpu")]
    result={"status":"SAVED_EVIDENCE_INSUFFICIENT_FOR_FIRST_CAUSE","simulations_executed":False,
            "steady_run":str(STEADY),"algebra_run":str(ALGEBRA),"tolerances_changed":False,
            "algebra_test":{"rows":len(x),"tested_ranges_CPU":{},"max_absolute_differences":{},
                            "limitation":"Sixteen sampled saved inputs; neither full steady shear range nor collision/streaming/update ordering was tested."},
            "steady_differences":{},"stress_data_limitation":"No tensor components or populations were exported in the original final fields. Pi norm below is inferred algebraically from exported stress gamma/rho/OMEGA; constitutive stress norm is inferred from sqrt(2)*stored_mu*gamma. Neither is an independent stress measurement."}
    np.testing.assert_array_equal(x.row,y.row)
    for key in ("gamma_s_1","mu_Pa_s","omega","FD_gamma_s_1","FD_mu_Pa_s","FD_omega"):
        result["algebra_test"]["tested_ranges_CPU"][key]={"min":float(x[key].min()),"max":float(x[key].max())}
        result["algebra_test"]["max_absolute_differences"][key]=float(abs(x[key]-y[key]).max())
    for f in (a,b):
        f["Pi_neq_Frobenius_lattice_INFERRED"]=f.shear_rate_stress_per_s*c["dt_s"]*f.rho_lattice/(np.sqrt(2)*1.5*f.omega)
        f["constitutive_stress_Frobenius_Pa_INFERRED"]=np.sqrt(2)*f.dynamic_viscosity_Pa_s*f.shear_rate_stress_per_s
    table=[]
    for key in ("rho_lattice","density_kg_per_m3","shear_rate_stress_per_s","dynamic_viscosity_Pa_s","omega","Pi_neq_Frobenius_lattice_INFERRED","constitutive_stress_Frobenius_Pa_INFERRED"):
        delta=abs(a[key]-b[key]).to_numpy();den=abs(a[key].to_numpy())
        relative=np.divide(delta,den,out=np.full_like(delta,np.nan),where=den!=0)
        i=int(np.argmax(delta));j=int(np.nanargmax(relative))
        item={"max_absolute":float(delta[i]),"max_absolute_location":location(a,i),"max_relative":float(relative[j]),
              "max_relative_location":location(a,j),"CPU_at_max_absolute":float(a[key].iloc[i]),"GPU_at_max_absolute":float(b[key].iloc[i]),
              "by_material":{}}
        for material in (1,2,3,4):
            ids=np.flatnonzero(a.material.to_numpy()==material);k=int(ids[np.argmax(delta[ids])])
            item["by_material"][str(material)]={"max_absolute":float(delta[k]),"location":location(a,k)}
        result["steady_differences"][key]=item
        table.append({"quantity":key,"max_absolute":item["max_absolute"],"max_relative":item["max_relative"],**location(a,i)})
    result["algebra"]=algebra
    result["steady_shear_range"]={label:{"min_s_1":float(f.shear_rate_stress_per_s.min()),"max_s_1":float(f.shear_rate_stress_per_s.max())} for label,f in (("cpu",a),("gpu",b))}
    i=int(np.argmax(abs(a.dynamic_viscosity_Pa_s-b.dynamic_viscosity_Pa_s)));where=location(a,i)
    fd=[boundary_fd(f,c,where["ix"],where["iy"]) for f in (a,b)]
    observed=float(a.dynamic_viscosity_Pa_s.iloc[i]-b.dynamic_viscosity_Pa_s.iloc[i])
    predicted=fd[0]["mu_Pa_s"]-fd[1]["mu_Pa_s"]
    result["outlet_evidence"]={"location":where,"CPU_FD":fd[0],"GPU_FD":fd[1],"observed_mu_difference_Pa_s":observed,
                               "different_inputs_prediction_Pa_s":predicted,"prediction_residual_Pa_s":observed-predicted}
    result["stage_assessment"]={"same_completed_timestep":160000,"same_final_time_s":3.2,
        "same_export_stage":"after completed collideAndStream/PostStream reconstruction, synchronized",
        "bulk":"Stored viscosity comes from incoming collision stress and previous OMEGA; exported stress gamma is recomputed after collision/streaming. These are not a saved same-input pair.",
        "boundary":"Stored boundary OMEGA comes from local FD gradients at reconstruction. Saved outlet velocity stencils reproduce the observed discrepancy to roundoff.",
        "causal_limit":"Algebra on identical sampled inputs agrees at roundoff; different final shear inputs explain boundary mu. Existing data lacks chronological incoming populations/stress and actual boundary arrays, so it cannot identify first trajectory divergence or conclusively attribute it to arithmetic versus update ordering."}
    factor=c["rho_kg_m3"]*c["dx_m"]**2/(3*c["dt_s"])
    result["mu_OMEGA_identity_max_absolute_Pa_s"]={label:float(abs(f.dynamic_viscosity_Pa_s-factor*(1/f.omega-.5)).max()) for label,f in (("cpu",a),("gpu",b))}
    pd.DataFrame(table).to_csv(out/"difference_summary.csv",index=False,float_format="%.17g")
    result["original_inputs_unchanged"]=all(sha(path)==digest for path,digest in original.items())
    if not result["original_inputs_unchanged"]:raise RuntimeError("Original output changed")
    result["input_sha256"]=original
    content=json.dumps(result,indent=2,allow_nan=False)+"\n";(out/"result.json").write_text(content);(BUILD/"saved_evidence.json").write_text(content)
    lines=["Saved CY update evidence (no simulations executed)",f"Steady: {STEADY}",f"Algebra: {ALGEBRA}",
           "Algebra tested 16 rows. Ranges/errors are listed in result.json; do not extrapolate this to all shear rates.",
           result["stress_data_limitation"]]
    lines.extend(f"Algebra {name}: tested [{row['CPU_minimum']:.17g}, {row['CPU_maximum']:.17g}], maximum CPU/GPU error {row['maximum_absolute_error']:.17g}." for name,row in algebra["tested_ranges_and_errors"].items())
    for row in table:lines.append(f"{row['quantity']}: max absolute={row['max_absolute']:.17g}, max relative={row['max_relative']:.17g}, at ix={row['ix']},iy={row['iy']},material={row['material']} (relative maximum can occur at another cell; JSON records both).")
    lines += [result["stage_assessment"]["bulk"],result["stage_assessment"]["boundary"],result["stage_assessment"]["causal_limit"],
              "No tolerance changed and no full steady CPU/GPU PASS declared. Prepare first-input trace; do not repeat the same algebra test."]
    (out/"explanation.txt").write_text("\n".join(lines)+"\n")
    assert json.loads((out/"result.json").read_text())["original_inputs_unchanged"]
    print("Evidence saved:",out,"\nOriginal inputs unchanged; no flow simulation run.")


if __name__=="__main__":main()
