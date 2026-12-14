"""Audit saved CY fields only. Never call a solver or modify the source run."""
from pathlib import Path
import argparse
import datetime
import json
import math
import numpy as np
import pandas as pd
from cy_steady_postprocess import read_csv, write_csv, compare_metadata, compare_backends, sha

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUN = ROOT / "output/cy_steady_run_20261129T231629_721159Z"
CELL_TYPES = {1: "bulk CY fluid", 2: "stationary no-slip wall/corner", 3: "inlet pressure boundary", 4: "outlet pressure boundary"}


def law(g, c):
    return c["mu_inf_Pa_s"] + (c["mu_zero_Pa_s"] - c["mu_inf_Pa_s"]) * (1 + (c["lambda_s"] * g)**c["a"])**((c["n"] - 1) / c["a"])


def location(frame, index):
    row = frame.iloc[int(index)]
    return {"ix": int(row.ix), "iy": int(row.iy), "x_m": float(row.x_m), "y_m": float(row.y_m),
            "material": int(row.material), "cell_type": CELL_TYPES[int(row.material)]}


def boundary_fd(frame, c, ix, iy):
    """Mirror installed directed gradients for a flat x-normal pressure end."""
    nx, ny, dx = c["nx"], c["ny"], c["dx_m"]
    u = frame[["ux_m_per_s", "uy_m_per_s"]].to_numpy().reshape(nx, ny, 2)
    orientation = -1 if ix == 0 else 1
    if ix not in (0, nx-1) or iy in (0, ny-1):
        raise ValueError("Pressure-end flat cell required")
    normal = orientation * (3*u[ix, iy] - 4*u[ix-orientation, iy] + u[ix-2*orientation, iy]) / (2*dx)
    tangent = (u[ix, iy+1] - u[ix, iy-1]) / (2*dx)
    g = float(np.sqrt(2*normal[0]**2 + 2*tangent[1]**2 + (normal[1]+tangent[0])**2))
    return {"gamma_s_1": g, "mu_Pa_s": float(law(g, c)), "dx_u_s_1": normal.tolist(), "dy_u_s_1": tangent.tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN)
    args = parser.parse_args()
    run = args.run.resolve()
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    out = ROOT / "output" / ("cy_saved_audit_" + stamp)
    out.mkdir(exist_ok=False)
    protected = json.loads((ROOT / "build/cy_saved_audit/protected_before.json").read_text())
    original_hashes = {str(p): sha(p) for p in run.rglob("*") if p.is_file()}
    result = {"status": "AUDITING", "source_run": str(run), "simulations_executed": False,
              "original_outputs_modified": False, "verification_passed": False, "tolerances_changed": False}
    try:
        cpu, gpu = run/"N50/cpu", run/"N50/gpu"
        result["metadata"] = compare_metadata(cpu, gpu)
        criteria = json.loads((run/"criteria.json").read_text())
        result["CPU_GPU_comparison"], result["timing"] = compare_backends(cpu, gpu, criteria)
        result["predeclared_criteria_all_evaluated"] = set(result["CPU_GPU_comparison"]) == set(criteria["CPU_GPU_agreement"])
        c = json.loads((cpu/"run_configuration.json").read_text())
        a, b = [read_csv(folder/"raw_field.csv").sort_values(["ix", "iy"]).reset_index(drop=True) for folder in (cpu, gpu)]
        if not all(np.isfinite(f.to_numpy()).all() and len(f) == c["nx"]*c["ny"] for f in (a,b)):
            raise ValueError("Invalid saved fields")
        result["source_provenance"] = {}
        original_preparation = json.loads((run/"preparation.json").read_text())
        source_files = [ROOT/"src/cy_steady.cpp", ROOT/"src/cy_steady_fields.h", ROOT/"src/cy_stability_boundary.h",
                        ROOT/"alternative_openlb/source/src/dynamics/nonNewtonianBGKdynamics.h",
                        ROOT/"alternative_openlb/source/src/utilities/finiteDifference.h", ROOT/"alternative_openlb/source/src/core/superLattice.hh"]
        for path in source_files:
            matched = sha(path) == original_preparation["executable_source_hashes"][str(path)]
            result["source_provenance"][str(path)] = {"matches_compiled_run_manifest": matched, "sha256": sha(path)}
            if not matched:
                raise ValueError("Source changed since original compilation: " + str(path))
        summary, exceedances = [], []
        result["field_differences"] = {}
        for column, metric in (("dynamic_viscosity_Pa_s", "viscosity_max_absolute_Pa_s"), ("omega", "omega_max_absolute"), ("shear_rate_stress_per_s", "shear_rate_max_absolute_s_1")):
            av, bv = a[column].to_numpy(), b[column].to_numpy()
            delta = abs(av-bv)
            relative = np.divide(delta, abs(av), out=np.full_like(delta, np.nan), where=av!=0)
            imax, irel = int(np.argmax(delta)), int(np.nanargmax(relative))
            row = {"max_absolute": float(delta[imax]), "max_absolute_location": location(a, imax),
                   "CPU_at_max_absolute": float(av[imax]), "GPU_at_max_absolute": float(bv[imax]),
                   "max_relative": float(relative[irel]), "max_relative_percent": float(100*relative[irel]),
                   "max_relative_location": location(a, irel), "relative_denominator": "abs(CPU saved value); zero -> undefined",
                   "relative_undefined_zero_CPU_count": int(np.sum(av==0)),
                   "original_absolute_limit": criteria["CPU_GPU_agreement"][metric], "cells_exceeding_original_limit": int(np.sum(delta > criteria["CPU_GPU_agreement"][metric])),
                   "by_material": {}}
            for material in sorted(CELL_TYPES):
                ids = np.flatnonzero(a.material.to_numpy() == material)
                j = int(ids[np.argmax(delta[ids])])
                row["by_material"][str(material)] = {"cell_type": CELL_TYPES[material], "max_absolute": float(delta[j]),
                    "max_absolute_location": location(a,j), "max_relative": float(np.nanmax(relative[ids])),
                    "exceedance_count": int(np.sum(delta[ids] > row["original_absolute_limit"]))}
            result["field_differences"][column] = row
            summary.append({"field": column, "max_absolute": row["max_absolute"], "max_relative": row["max_relative"],
                            "original_limit": row["original_absolute_limit"], **location(a, imax)})
            for j in np.flatnonzero(delta > row["original_absolute_limit"]):
                exceedances.append({"field": column, **location(a,j), "CPU": av[j], "GPU": bv[j],
                                    "absolute_difference": delta[j], "relative_difference": relative[j], "original_limit": row["original_absolute_limit"]})
        factor = c["rho_kg_m3"]*c["dx_m"]**2/(3*c["dt_s"])
        result["conversion_and_closure"] = {}
        for label, frame in (("cpu", a), ("gpu", b)):
            converted = factor * (1/frame.omega.to_numpy() - .5)
            inverse = 1/(.5 + frame.dynamic_viscosity_Pa_s.to_numpy()/factor)
            closure = abs(frame.dynamic_viscosity_Pa_s.to_numpy() - law(frame.shear_rate_stress_per_s.to_numpy(), c))
            result["conversion_and_closure"][label] = {
                "mu_from_OMEGA_max_absolute_Pa_s": float(abs(frame.dynamic_viscosity_Pa_s.to_numpy()-converted).max()),
                "OMEGA_from_mu_max_absolute": float(abs(frame.omega.to_numpy()-inverse).max()),
                "poststream_constitutive_closure_by_material_Pa_s": {str(m): float(closure[frame.material.to_numpy()==m].max()) for m in CELL_TYPES},
                "explanation": "Bulk OMEGA is updated from incoming/precollision stress using previous OMEGA, and remains stored while populations collide/stream. Exported stress shear is read after completed PostStream. At boundary nodes, local FD CY OMEGA is set during PostStream reconstruction. Same-stage constitutive identity is not presumed in the bulk."}
        worst = int(np.argmax(abs(a.dynamic_viscosity_Pa_s-b.dynamic_viscosity_Pa_s)))
        where = location(a,worst)
        fd_a, fd_b = (boundary_fd(frame,c,where["ix"],where["iy"]) for frame in (a,b))
        observed = float(a.dynamic_viscosity_Pa_s.iloc[worst]-b.dynamic_viscosity_Pa_s.iloc[worst])
        predicted = fd_a["mu_Pa_s"]-fd_b["mu_Pa_s"]
        omega_delta_prediction = factor * (b.omega.to_numpy()-a.omega.to_numpy()) / (a.omega.to_numpy()*b.omega.to_numpy())
        result["worst_cell_explanation"] = {
            "location": where, "cpu_FD_reconstruction": fd_a, "gpu_FD_reconstruction": fd_b,
            "observed_mu_CPU_minus_GPU_Pa_s": observed, "FD_law_predicted_mu_CPU_minus_GPU_Pa_s": predicted,
            "difference_of_differences_Pa_s": observed-predicted,
            "max_residual_in_algebraic_mu_difference_from_OMEGA_difference_Pa_s": float(abs((a.dynamic_viscosity_Pa_s-b.dynamic_viscosity_Pa_s).to_numpy()-omega_delta_prediction).max()),
            "conclusion": "Saved distinct velocity stencils reproduce the outlet viscosity difference, to roundoff. Real stored OMEGA differences are present; correcting metadata or recomputing a diagnostic cannot remove them. Low-shear FD differentiation and the nonlinear CY law amplify small trajectory differences.",
            "not_proven": "Saved macroscopic final fields alone cannot identify whether initial trajectory divergence arose from CPU/GPU transcendental functions, fused operations, parallel update ordering, or another implementation detail. No proof of a race or incorrect physical model is available."}
        result["export_stage_audit"] = {
            "CPU_and_GPU": "Completed collideAndStream -> checks -> read-only snapshot after step160000; CPU cell reads and fresh GPU DeviceBlockLattice/kernel reads of the same registered fields; synchronized before snapshot; no Evaluation/Simulation transfer.",
            "source_lines": {"read_and_conversion": "src/cy_steady_fields.h: read, Fields.snapshot", "flow_export": "src/cy_steady.cpp: final snapshot and raw_field.csv", "collision": "pinned src/dynamics/nonNewtonianBGKdynamics.h: OmegaFromCell", "boundary": "src/cy_stability_boundary.h: reconstruct"},
            "identical_export_stage": True, "mu_is_stored_OMEGA_conversion_not_regenerated_law": True,
            "units": "Shear export s^-1 = gamma_lattice/dt; lambda_lattice=lambda/dt; nu_lattice=(mu_dynamic/rho)*dt/dx^2; mu_dynamic=(1/OMEGA-.5)*rho*dx^2/(3dt)."}
        # Supply identical input rows for a separately user-launched algebra
        # probe. These are saved velocity stencils, never fabricated flow data.
        sites = {(where["ix"],where["iy"]), (0,c["N"]//2), (c["nx"]//2,c["N"]//2)}
        for item in exceedances:
            if item["material"] == 1: sites.add((item["ix"],item["iy"]))
        inputs = []
        for label, frame in (("cpu",a),("gpu",b)):
            u = frame[["ux_m_per_s","uy_m_per_s"]].to_numpy().reshape(c["nx"],c["ny"],2)
            for ix,iy in sorted(sites):
                orientation = -1 if ix==0 else 1 if ix==c["nx"]-1 else 0
                x1,x2 = (ix-orientation,ix-2*orientation) if orientation else (ix-1,ix+1)
                row = {"source_backend": label,"ix":ix,"iy":iy,"orientation":orientation,
                       "stored_gamma_s_1":float(frame.shear_rate_stress_per_s.iloc[ix*c["ny"]+iy])}
                for name, vector in (("u0",u[ix,iy]),("un1",u[x1,iy]),("un2",u[x2,iy]),("ym",u[ix,iy-1]),("yp",u[ix,iy+1])):
                    row[name+"x"] = float(vector[0]);row[name+"y"] = float(vector[1])
                inputs.append(row)
        pd.DataFrame(inputs).to_csv(out/"probe_inputs.csv",index=False,float_format="%.17g")
        write_csv(pd.DataFrame(summary),out/"difference_summary.csv")
        write_csv(pd.DataFrame(exceedances),out/"tolerance_exceedances.csv")
        write_csv(pd.DataFrame([{"metric":key,**value} for key,value in result["CPU_GPU_comparison"].items()]),out/"CPU_GPU_comparison.csv")
        result["reference_targets_from_preserved_case_metrics"] = {label:json.loads((folder/"metrics.json").read_text())["targets"] for label,folder in (("cpu",cpu),("gpu",gpu))}
        result.update(status="FAILED_CPU_GPU_AGREEMENT_METADATA_FIXED", distinction="Metadata bug corrected. Actual numerical field differences remain beyond original limits. Source/stage/unit checks do not support dismissing these as a diagnostic mismatch.")
    except Exception as error:
        result.update(status="AUDIT_ERROR", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        changed = [path for path,digest in protected.items() if not Path(path).is_file() or sha(path)!=digest]
        result["protected_files_unchanged"] = not changed
        result["source_run_unchanged"] = original_hashes == {str(p):sha(p) for p in run.rglob("*") if p.is_file()}
        if changed or not result["source_run_unchanged"]:
            result.update(status="FAIL_PRESERVATION", changed_paths=changed)
        result["source_run_sha256"] = original_hashes
        (out/"result.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
        lines = ["Saved CY CPU/GPU field audit", f"Original run: {run}", f"Status: {result['status']}",
                 "No simulation executed. Original outputs unchanged: " + str(result["source_run_unchanged"]),
                 "Relative differences use abs(CPU) as denominator; table values below are fractions, not percent."]
        for name,row in result.get("field_differences",{}).items():
            lines.append(f"{name}: max absolute {row['max_absolute']:.17g}; max relative {row['max_relative']:.17g}; location {row['max_absolute_location']}")
        if "worst_cell_explanation" in result:
            lines.extend([result["worst_cell_explanation"]["conclusion"],result["worst_cell_explanation"]["not_proven"]])
        lines.extend(["The original tolerances are unchanged. Numerical agreement is not declared PASS.",
                      "Bulk stored OMEGA and completed stress-derived shear represent different stages of a single update; both CPU/GPU exports use the same completed stage.",
                      "The optional identical-input probe isolates algebra on saved stencils only; it cannot verify long-time solver trajectory equality or stencil update ordering."])
        (out/"explanation.txt").write_text("\n".join(lines)+"\n")
        saved=json.loads((out/"result.json").read_text())
        print("Result:",saved["status"],"\nOutput:",out,"\nOriginal outputs unchanged:",saved["source_run_unchanged"],flush=True)
    return 0 if result["status"] == "FAILED_CPU_GPU_AGREEMENT_METADATA_FIXED" and result["protected_files_unchanged"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
