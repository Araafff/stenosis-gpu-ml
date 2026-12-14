"""User-launched transient boundary-port tests; never full pilot verification."""
from pathlib import Path
import csv
import datetime
import fcntl
import hashlib
import json
import math
import os
import subprocess
import time
import traceback
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]


def sha(path):
    with Path(path).open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()


def read_csv(path):
    # Explicit float conversion keeps the C++ 17-digit values intact.
    with Path(path).open() as stream:names=next(csv.reader(stream))
    return pd.read_csv(path,converters={name:float for name in names})


def safe(value):
    if isinstance(value,dict):return {k:safe(v) for k,v in value.items()}
    if isinstance(value,list):return [safe(v) for v in value]
    if isinstance(value,np.generic):return safe(value.item())
    if isinstance(value,float) and not math.isfinite(value):return "NaN" if math.isnan(value) else "+Inf" if value>0 else "-Inf"
    return value


def compare(first,second,criteria,mu_scale,filename="final_fields.csv"):
    ac,bc=(json.loads((folder/"configuration.json").read_text()) for folder in (first,second))
    for key in ("model","geometry","N","nx","ny","steps","dx_m","dt_s","final_time_s","ramp_steps","ramp_time_s","full_target_steps","full_target_time_s","ramp_law","H_m","xmin_m","xmax_m","rho_kg_m3","inlet_q_m2_s","outlet_gauge_pressure_Pa","reduction_fraction","mu0_Pa_s","muinf_Pa_s","lambda_s","a","n","double_precision","body_force"):
        if ac[key]!=bc[key]:raise ValueError("Matched-case configuration differs: "+key)
    a,b=(read_csv(folder/filename).sort_values(["ix","iy"]).reset_index(drop=True) for folder in (first,second))
    np.testing.assert_array_equal(a[["ix","iy","x_m","y_m","material"]],b[["ix","iy","x_m","y_m","material"]])
    velocity=a[["ux_m_s","uy_m_s"]].to_numpy();other=b[["ux_m_s","uy_m_s"]].to_numpy()
    scale=max(float(np.linalg.norm(velocity)),criteria["velocity_scale_m_s"]*np.sqrt(len(a)))
    values={"velocity_scaled_L2":{"value":float(np.linalg.norm(velocity-other)/scale),"limit":criteria["velocity_scaled_L2"]}}
    point_rows=[]
    columns={"ux_m_s":criteria["velocity_scale_m_s"],"uy_m_s":criteria["velocity_scale_m_s"],
             "rho_lattice":1.,"gamma_poststream_s_1":criteria["shear_scale_s_1"],"mu_after_boundary_Pa_s":mu_scale,
             "omega_after_boundary":1.,"gamma_collision_s_1":criteria["shear_scale_s_1"],
             "mu_collision_Pa_s":mu_scale,"omega_collision":1.,"pressure_Pa":criteria["pressure_scale_Pa"]}
    for column,floor in columns.items():
        x,y=a[column].to_numpy(),b[column].to_numpy();d=abs(x-y)
        scales=np.maximum(abs(x),floor);limit=criteria["absolute_floor"][column]+criteria["relative"][column]*scales
        j=int(np.argmax(d));ratio=d/limit;k=int(np.argmax(ratio));r=a.iloc[j]
        values[column]={"max_absolute":float(d[j]),"max_scaled_relative":float(np.max(d/scales)),"max_tolerance_ratio":float(ratio[k]),
                        "passed":bool(np.all(d<=limit)),"max_absolute_location":{"x_m":float(r.x_m),"y_m":float(r.y_m),"material":int(r.material)},
                        "worst_ratio_location":{"x_m":float(a.x_m.iloc[k]),"y_m":float(a.y_m.iloc[k]),"material":int(a.material.iloc[k])}}
        point_rows.append({"field":column,"max_absolute_difference":d[j],"max_scaled_relative_difference":np.max(d/scales),"maximum_tolerance_ratio":ratio[k],"x_m":r.x_m,"y_m":r.y_m,"material":r.material,"passed":bool(np.all(d<=limit))})
    values["velocity_scaled_L2"]["passed"]=values["velocity_scaled_L2"]["value"]<=values["velocity_scaled_L2"]["limit"]
    values["all_passed"]=all(v["passed"] for v in values.values())
    return values,pd.DataFrame(point_rows)


def validate_case(folder,model,geometry,variant,criteria):
    c=json.loads((folder/"configuration.json").read_text());s=json.loads((folder/"case_status.json").read_text())
    expected_mu0=.0035 if model=="Newtonian" else .16
    physical={"N":50,"nx":1001,"ny":51,"steps":criteria["steps"],"dx_m":.003/50,"dt_s":.04/50**2,"H_m":.003,"xmin_m":0,"xmax_m":.06,
              "rho_kg_m3":1060.,"inlet_q_m2_s":3e-5,"outlet_gauge_pressure_Pa":0,"reduction_fraction":0 if geometry=="straight" else .4,
              "mu0_Pa_s":expected_mu0,"muinf_Pa_s":.0035,"lambda_s":8.2,"a":.64,"n":.2128}
    for key,value in physical.items():np.testing.assert_allclose(c[key],value,rtol=1e-14,atol=1e-16,err_msg=key)
    assert c["double_precision"] and c["body_force"] is False and c["model"]==model and c["geometry"]==geometry
    assert c["initial_max_u_m_s"]<1e-12 and c["device_wall_fraction_error"]<=1e-9 and c["host_wall_fraction_error"]<=1e-9
    assert s["completed_steps"]==criteria["steps"] and s["completed_states_checked"]==criteria["steps"]+1
    assert c["ramp_steps"]==criteria["inlet_startup"]["ramp_steps"] and c["full_target_steps"]==criteria["inlet_startup"]["full_target_steps"]
    assert s["ramp_steps_completed"]==c["ramp_steps"] and s["full_target_steps_completed"]==c["full_target_steps"]
    assert s["final_inlet_factor"]==1 and s["full_target_checkpoints"]==criteria["inlet_startup"]["full_target_checkpoints"]
    np.testing.assert_allclose(s["physical_time_s"],criteria["steps"]*physical["dt_s"],rtol=0,atol=1e-15)
    assert s["maximum_Mach"]<.05 and s["maximum_density_span"]<.01 and s["maximum_wall_residual_ratio"]<=1
    for key in ("ramp_time_s","full_target_time_s"):
        count=c["ramp_steps"] if key=="ramp_time_s" else c["full_target_steps"]
        np.testing.assert_allclose(c[key],count*physical["dt_s"],rtol=0,atol=1e-15)
    np.testing.assert_allclose(c["final_time_s"],s["physical_time_s"],rtol=0,atol=1e-15)
    assert c["ramp_law"]=="quintic_C2_10s3-15s4+6s5"
    history=read_csv(folder/"diagnostics.csv")
    ramp_s=np.minimum(history.step.to_numpy()/c["ramp_steps"],1.)
    factor=ramp_s**3*(10.+ramp_s*(-15.+6.*ramp_s))
    np.testing.assert_allclose(history.inlet_ramp_factor,factor,rtol=0,atol=2e-15)
    np.testing.assert_allclose(history.expected_inlet_q_m2_s,factor*physical["inlet_q_m2_s"],rtol=1e-14,atol=1e-20)
    assert np.isfinite(history.to_numpy()).all() and history.step.iloc[-1]==c["steps"] and (np.diff(history.step)>0).all()
    assert (np.diff(history.inlet_ramp_factor)>=-1e-15).all()
    f=read_csv(folder/"final_fields.csv");g=read_csv(folder/"geometry.csv")
    if not np.isfinite(f.to_numpy()).all() or f.duplicated(["ix","iy"]).any():raise ValueError("Invalid/duplicate final fluid fields")
    active=g[g.material.isin([1,3,4])].sort_values(["ix","iy"]).reset_index(drop=True)
    H=physical["H_m"];z=(g.x_m.to_numpy()/H-8.)
    expected_bottom=np.where(abs(z)<1,physical["reduction_fraction"]*H/4*(1+np.cos(np.pi*z)),0.)
    np.testing.assert_allclose(g.bottom_wall_y_m,expected_bottom,rtol=0,atol=1e-13)
    np.testing.assert_allclose(g.top_wall_y_m,H-expected_bottom,rtol=0,atol=1e-13)
    ordered=f.sort_values(["ix","iy"]).reset_index(drop=True)
    np.testing.assert_array_equal(active[["ix","iy","x_m","y_m","material"]],ordered[["ix","iy","x_m","y_m","material"]])
    checkpoint_metrics={}
    for filename in ("full_target_start_fields.csv","full_target_mid_fields.csv","final_fields.csv"):
        f=read_csv(folder/filename)
        if not np.isfinite(f.to_numpy()).all() or f.duplicated(["ix","iy"]).any():raise ValueError("Invalid/duplicate full-target fields: "+filename)
        ordered=f.sort_values(["ix","iy"]).reset_index(drop=True)
        np.testing.assert_array_equal(active[["ix","iy","x_m","y_m","material"]],ordered[["ix","iy","x_m","y_m","material"]])
        assert len(f)>0 and (f.rho_lattice>0).all() and ((f.omega_after_boundary>0)&(f.omega_after_boundary<2)).all()
        profile=np.loadtxt(ROOT/f"config/inlets/{model}_N50.dat")
        inlet=f[f.material==3].sort_values("iy");outlet=f[f.material==4]
        np.testing.assert_allclose(inlet.ux_m_s,profile[1:-1,1],rtol=0,atol=1e-10)
        assert len(inlet)==len(outlet)==49 and abs(inlet.uy_m_s).max()<1e-10
        assert abs(outlet.rho_lattice-1).max()<1e-12
        inlet_q=float(np.sum(inlet.ux_m_s)*physical["dx_m"])
        assert abs(inlet_q-3e-5)/3e-5<1e-10
        omega=f.omega_after_boundary.to_numpy();mu=(1/omega-.5)*1060*physical["dx_m"]**2/(3*physical["dt_s"])
        np.testing.assert_allclose(mu,f.mu_after_boundary_Pa_s,rtol=1e-13,atol=1e-14)
        assert f.mu_after_boundary_Pa_s.min()>=.0035-1e-12 and f.mu_after_boundary_Pa_s.max()<=expected_mu0+1e-12
        gamma=f.gamma_collision_s_1.to_numpy()
        law=.0035+(expected_mu0-.0035)*(1+(8.2*gamma)**.64)**((.2128-1)/.64)
        error=float(abs(law-f.mu_collision_Pa_s.to_numpy()).max())
        if error>criteria["same_phase_law_atol_Pa_s"]+criteria["same_phase_law_rtol"]*expected_mu0:raise ValueError("Same-collision-stage viscosity law inconsistent")
        checkpoint_metrics[filename]={"inlet_q_m2_s":inlet_q,"collision_law_max_absolute_Pa_s":error,"fluid_cells":len(f)}
    links=read_csv(folder/"wall_link_audit.csv")
    assert len(links)==c["wall_links"] and np.isfinite(links.to_numpy()).all()
    np.testing.assert_allclose(links.analytical_fraction,links.configured_fraction,rtol=0,atol=1e-9)
    if geometry=="stenosis40" and s["stenosis_region_max_u_m_s"]<=criteria["minimum_excited_stenosis_velocity_m_s"]:raise ValueError("Curved region remained at rest: port test is inconclusive")
    return {"all_completed_states_valid":True,"boundaries_enforced":True,"geometry_links_preserved":True,
            "full_target_snapshots":checkpoint_metrics,"collision_law_max_absolute_Pa_s":error,"completed_steps":s["completed_steps"],"physical_time_s":s["physical_time_s"],
            "inlet_q_m2_s":inlet_q,"maximum_Mach":s["maximum_Mach"],"maximum_density_span":s["maximum_density_span"],
            "maximum_wall_population_residual_ratio":s["maximum_wall_residual_ratio"],"curved_region_max_u_m_s":s["stenosis_region_max_u_m_s"],
            "stage":"Completed collideAndStream after Bouzidi and end FD reconstruction; separate last-collision pair is labelled in raw fields.",
            "not_claimed":"Transient mass balance, steady convergence, WSS/grid/domain accuracy and full-pilot readiness are separate checks."}


def main():
    out=ROOT/"output"/("run_"+datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ"));out.mkdir(exist_ok=False)
    result={"status":"PREPARING","purpose":"boundary-port tests only","full_pilot_verification":False,"double_precision":True,"cases":{},"stages":[],"startup_change_record":"startup_changes.json"}
    def save(): (out/"result.json").write_text(json.dumps(safe(result),indent=2,allow_nan=False)+"\n")
    lock=None
    try:
        lock=(ROOT/"build/execution.lock").open("a");fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        prep=json.loads((ROOT/"build/preparation.json").read_text());criteria=json.loads((ROOT/"config/test_criteria.json").read_text())
        for path,digest in prep["artifact_sha256"].items():
            if not Path(path).is_file() or sha(path)!=digest:raise ValueError("Prepared artifact changed: "+path)
        for name,path in (("preparation.json",ROOT/"build/preparation.json"),("test_criteria.json",ROOT/"config/test_criteria.json"),("methods.json",ROOT/"config/methods.json"),("original_pilot.json",ROOT/"config/original_pilot.json"),("openlb_pin.json",ROOT/"config/openlb_pin.json"),("startup_changes.json",ROOT/"config/startup_changes.json")):(out/name).write_bytes(path.read_bytes())
        with (out/"hardware.log").open("w") as log:
            code=subprocess.run(["nvidia-smi","--query-gpu=name,uuid,driver_version,memory.total","--format=csv,noheader"],stdout=log,stderr=subprocess.STDOUT,timeout=15).returncode
        if code:raise RuntimeError("GPU hardware query failed; no case started")
        for geometry in ("straight","stenosis40"):
            for model in ("Newtonian","CY"):
                name=geometry+"_"+model;result["cases"][name]={};paths={}
                for variant in ("legacy","cpu","gpu"):
                    folder=out/name/variant;folder.mkdir(parents=True);paths[variant]=folder
                    command=["timeout","--signal=TERM","--kill-after=5s",str(criteria["per_case_timeout_s"]),str(ROOT/"build"/("boundary_"+variant)),model,geometry,str(ROOT/f"config/inlets/{model}_N50.dat")]
                    stage={"case":name,"variant":variant,"command":command,"cwd":str(folder)};result["stages"].append(stage);result["status"]="RUNNING";save()
                    print(name,variant,f"({criteria['steps']} bounded steps: {criteria['inlet_startup']['ramp_steps']} smooth ramp + {criteria['inlet_startup']['full_target_steps']} full target)",flush=True);start=time.perf_counter()
                    env=dict(os.environ,OMP_NUM_THREADS="8",OMP_DYNAMIC="FALSE",OMP_MAX_ACTIVE_LEVELS="1")
                    with (folder/"execution.log").open("w") as log:code=subprocess.run(command,cwd=folder,env=env,stdout=log,stderr=subprocess.STDOUT).returncode
                    stage.update(exit_code=code,process_wall_s=time.perf_counter()-start);save()
                    if code:
                        invalid=folder/"first_invalid.csv"
                        if invalid.is_file():
                            rows=list(csv.DictReader(invalid.open()))
                            if rows:stage["first_invalid_completed_state"]=rows[0]
                        raise RuntimeError(f"{name}/{variant} stopped (exit{code}); see execution.log/first_invalid.csv; later cases not started")
                    text=(folder/"execution.log").read_text();marker="GPU_BLOCK_ALLOCATION_CONFIRMED bytes=" if variant=="gpu" else "CPU_BLOCK_CONFIRMED threads=8"
                    if marker not in text or (variant=="gpu" and "NON_VMM_BRANCHING_COMPILED" not in text):raise RuntimeError("Actual required backend not confirmed; fallback refused")
                    info=validate_case(folder,model,geometry,variant,criteria);info["actual_GPU_execution_confirmed"]=variant=="gpu";result["cases"][name][variant]=info;save()
                    if variant in ("cpu","gpu"):
                        first,second,label=(paths["legacy"],paths["cpu"],"legacy_vs_ported_cpu") if variant=="cpu" else (paths["cpu"],paths["gpu"],"ported_cpu_vs_gpu")
                        comparisons={};tables=[]
                        for checkpoint,filename in zip(criteria["inlet_startup"]["full_target_checkpoints"],("full_target_start_fields.csv","full_target_mid_fields.csv","final_fields.csv")):
                            diff,table=compare(first,second,criteria["agreement"],.0035 if model=="Newtonian" else .16,filename)
                            comparisons[str(checkpoint)]=diff;table.insert(0,"completed_step",checkpoint);tables.append(table)
                        pd.concat(tables,ignore_index=True).to_csv(out/name/(label+".csv"),index=False,float_format="%.17g")
                        result["cases"][name][label]={"all_passed":all(d["all_passed"] for d in comparisons.values()),"full_target_checkpoints":comparisons};save()
                        if not result["cases"][name][label]["all_passed"]:raise RuntimeError(label+" exceeds unchanged predefined scale-aware tolerances at full target")
                print(name,"PASS_BOUNDARY_PORT_ONLY",flush=True)
        result['status']='PASS_BOUNDED_BOUNDARY_PORT_TESTS_ONLY'
    except Exception as error:
        result.update(status='FAILED_BOUNDARY_PORT_TEST',reason=f'{type(error).__name__}: {error}');(out/'error.log').write_text(traceback.format_exc())
    finally:
        protected=json.loads((ROOT/'build/protected_inputs.json').read_text());changed=[p for p,h in protected.items() if not Path(p).is_file() or sha(p)!=h]
        previous_results=json.loads((ROOT/'build/before_smooth_startup/earlier_results_sha256.json').read_text())
        previous_changed=[p for p,h in previous_results.items() if not Path(p).is_file() or sha(p)!=h]
        result['earlier_boundary_test_outputs_unchanged']=not previous_changed
        if previous_changed:changed+=previous_changed
        result['selected_original_source_config_build_inputs_unchanged']=not changed
        if changed:result.update(status='FAIL_PRESERVATION',changed_paths=changed)
        save();saved=json.loads((out/'result.json').read_text());print('\nResult:',saved['status'],'\nOutput:',out,flush=True)
        if 'reason' in saved:print('Reason:',saved['reason'],flush=True)
        print('Boundary-port transient tests only. No steady/full-pilot/dataset verification claimed.',flush=True)
        if lock is not None:lock.close()
    return 0 if result['status']=='PASS_BOUNDED_BOUNDARY_PORT_TESTS_ONLY' else 2


if __name__=='__main__':raise SystemExit(main())
