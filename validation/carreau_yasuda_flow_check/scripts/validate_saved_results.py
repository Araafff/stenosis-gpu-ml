"""Independent cross-check of raw flow, comparisons, metrics, and preservation."""
import argparse
import json
from pathlib import Path
import subprocess
import numpy as np
from PIL import Image
from reference import ROOT, CONFIG, L, H, RHO, MU0, MUINF, G, reference_at_y, scalar_values, viscosity
from io_utils import read_csv, reopen_table, sha256


def main(resolution=None):
    before = json.loads((ROOT / "logs/protected_files_before.json").read_text())
    assert all(Path(p).is_file() and sha256(Path(p)) == h for p,h in before.items()), "Protected file changed"
    inventory = {str(p) for directory in (ROOT.parent/"viscosity_check", ROOT.parent/"newtonian_flow_check",
                                        Path("/home/exouser/software/olb-1.9r0"))
                 for p in directory.rglob("*") if p.is_file()}
    inventory.update(str(p) for p in ROOT.parent.iterdir() if p.is_file())
    assert inventory == set(before), "Protected file inventory changed"
    reference_check = json.loads((ROOT / "results/reference_accuracy.json").read_text())
    assert reference_check["status"] == "PASS"
    exact = scalar_values()
    case_results = []
    for n in ([resolution] if resolution is not None else CONFIG["resolutions"]):
        directory = ROOT / f"results/N{n}"
        c, status, metrics = [json.loads((directory/name).read_text()) for name in
                              ("run_configuration.json", "run_status.json", "metrics.json")]
        field = read_csv(directory/"raw_field.csv").sort_values(["x_m", "y_m"])
        nx, ny, dx, dt = c["nx"], c["ny"], c["dx_m"], c["dt_s"]
        assert len(field) == nx*ny and not field.duplicated(["x_m", "y_m"]).any()
        xs, ys = np.sort(field.x_m.unique()), np.sort(field.y_m.unique())
        np.testing.assert_allclose([xs[0],xs[-1],ys[0],ys[-1]], [0,L,0,H], rtol=0, atol=1e-14)
        np.testing.assert_allclose(np.diff(xs), dx, rtol=1e-12, atol=1e-17)
        np.testing.assert_allclose(np.diff(ys), dx, rtol=1e-12, atol=1e-17)
        matrix = lambda col: field[col].to_numpy().reshape(nx,ny)
        ux, uy, rho, pressure, mu, omega = [matrix(col) for col in
            ("ux_m_per_s","uy_m_per_s","density_kg_per_m3","gauge_pressure_Pa","dynamic_viscosity_Pa_s","omega")]
        assert np.isfinite(field.select_dtypes("number")).all().all()
        assert np.abs(ux[:,[0,-1]]).max() < 1e-12 and np.abs(uy[:,[0,-1]]).max() < 1e-12
        np.testing.assert_allclose(mu, (1/omega-.5)/3*RHO*dx**2/dt, rtol=1e-13, atol=1e-15)
        assert mu.min() >= MUINF*(1-1e-9) and mu.max() <= MU0*(1+1e-9)
        np.testing.assert_allclose(pressure, (rho/RHO-1)*c["pressure_conversion_Pa"]/3,
                                   rtol=1e-11, atol=1e-12)
        pressures = read_csv(directory/"pressure_profile.csv")
        np.testing.assert_array_equal(pressures.x_m, xs)
        np.testing.assert_allclose(pressures.mean_gauge_pressure_Pa, pressure[:,1:-1].mean(axis=1),
                                   rtol=1e-13, atol=1e-12)
        mass = read_csv(directory/"mass_flow.csv")
        for name, ix in (("inlet",0),("outlet",nx-1),("middle",(nx-1)//2)):
            record = mass.loc[mass.section == name].iloc[0]
            np.testing.assert_allclose(record.mass_flow_kg_per_m_s, np.trapezoid(rho[ix]*ux[ix], ys),
                                       rtol=1e-12, atol=1e-15)
            np.testing.assert_allclose(record.volume_flow_m2_per_s, np.trapezoid(ux[ix], ys),
                                       rtol=1e-12, atol=1e-17)
        wall = read_csv(directory/"wall_shear_raw.csv")
        for side, indices in (("bottom",(0,1,2)),("top",(ny-1,ny-2,ny-3))):
            samples = wall.loc[wall.wall == side]
            ix = np.searchsorted(xs, samples.x_m)
            u0,u1,u2 = [ux[ix,j] for j in indices]
            np.testing.assert_array_equal(u0, samples.u_wall_m_per_s)
            np.testing.assert_array_equal(u1, samples.u_1_m_per_s)
            np.testing.assert_array_equal(u2, samples.u_2_m_per_s)
            np.testing.assert_array_equal(mu[ix,indices[0]], samples.local_wall_viscosity_Pa_s)
            np.testing.assert_allclose(samples.WSS_Pa, mu[ix,indices[0]]*np.abs((-3*u0+4*u1-u2)/(2*dx)),
                                       rtol=1e-12, atol=1e-14)
        history = read_csv(directory/"convergence_history.csv")
        np.testing.assert_allclose(np.diff(history.time_s), .1, atol=1e-12, rtol=0)
        count = 0
        for change, recorded in zip(history.relative_L2_velocity_change, history.consecutive_checks):
            count = count+1 if change < 1e-8 else 0
            assert count == recorded
        assert count >= 5 and status["converged"] and metrics["converged"]
        assert history.max_Mach.max() == status["maximum_monitored_Mach"] < .05
        assert c["initial_max_speed_m_per_s"] < 1e-12
        saved = {name:reopen_table(directory/name) for name in (
            "velocity_comparison","shear_rate_comparison","viscosity_comparison",
            "pressure_comparison","wall_shear_comparison","bulk_comparison","mass_flux_comparison")}
        v,g,m = [saved[k] for k in ("velocity_comparison","shear_rate_comparison","viscosity_comparison")]
        refu, refg, refmu = reference_at_y(v.y_m.to_numpy())
        np.testing.assert_allclose(refu, v.reference_velocity_m_per_s, rtol=1e-13, atol=1e-16)
        np.testing.assert_allclose(refg, g.reference_shear_rate_per_s, rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(refmu, m.reference_dynamic_viscosity_Pa_s, rtol=1e-13, atol=1e-15)
        middle = (nx-1)//2
        np.testing.assert_array_equal(v.OpenLB_velocity_m_per_s, ux[middle])
        np.testing.assert_array_equal(g.OpenLB_shear_rate_per_s, matrix("shear_rate_stress_per_s")[middle])
        np.testing.assert_array_equal(m.OpenLB_dynamic_viscosity_Pa_s, mu[middle])
        l2 = lambda a,b: np.linalg.norm(np.asarray(a)-np.asarray(b))/np.linalg.norm(b)
        independently_checked = {
            "velocity_relative_L2_error": l2(v.OpenLB_velocity_m_per_s,refu),
            "mean_velocity_relative_error": abs(np.trapezoid(ux[middle],ys)/H-exact["U_mean_m_per_s"])/exact["U_mean_m_per_s"],
            "shear_rate_relative_L2_error": l2(g.OpenLB_shear_rate_per_s,refg),
            "viscosity_relative_L2_error": l2(m.OpenLB_dynamic_viscosity_Pa_s,refmu),
        }
        pc = saved["pressure_comparison"]
        mask = (pc.x_m >= .2*L-1e-14) & (pc.x_m <= .8*L+1e-14)
        slope = np.polyfit(pc.x_m[mask], pc.OpenLB_gauge_pressure_Pa[mask],1)[0]
        independently_checked["pressure_gradient_relative_error"] = abs(-slope-G)/G
        inlet, outlet = [mass.loc[mass.section == section,"mass_flow_kg_per_m_s"].item()
                         for section in ("inlet","outlet")]
        independently_checked["mass_imbalance"] = abs(inlet-outlet)/(.5*(abs(inlet)+abs(outlet)))
        for side in ("bottom","top"):
            actual = wall.loc[wall.wall == side,"WSS_Pa"].mean()
            independently_checked[side+"_WSS_relative_error"] = abs(actual-exact["wall_WSS_Pa"])/exact["wall_WSS_Pa"]
        for key,value in independently_checked.items():
            np.testing.assert_allclose(value, metrics[key], rtol=1e-9, atol=1e-14)
        closure = np.max(np.abs(m.OpenLB_dynamic_viscosity_Pa_s-viscosity(g.OpenLB_shear_rate_per_s)))
        assert closure < 1e-6, "Constitutive update has not settled to its numerical shear field"
        for path,digest in metrics["raw_files_sha256"].items():
            assert sha256(Path(path)) == digest
        case_results.append({"N":n,"raw_field_rows":len(field),"converged":True,
                             "raw_pressure_averages_mass_fluxes_and_WSS_verified":True,
                             "plain_comparison_CSV_Excel_verified":True,
                             "metrics_recomputed_from_raw_outputs":True,
                             "constitutive_closure_max_absolute_Pa_s":float(closure)})
    plots = []
    for name in (() if resolution is not None else ("velocity_profile_comparison","viscosity_profile_comparison",
                 "shear_rate_profile_comparison","grid_refinement_errors")):
        png, pdf = [ROOT/f"figures/{name}.{suffix}" for suffix in ("png","pdf")]
        with Image.open(png) as im:
            assert im.size == (2250,1500) and all(abs(d-300)<.01 for d in im.info["dpi"])
        image_listing = subprocess.check_output(["pdfimages","-list",str(pdf)], text=True)
        assert len(image_listing.strip().splitlines()) == 2
        plots.append({"name":name,"PNG_300_dpi":True,"PDF_vector":True})
    targets_passed = (metrics["all_accuracy_targets_passed"] if resolution is not None else
                      json.loads((ROOT/"results/verification_status.json").read_text())["overall_required_target_verification_passed"])
    result = {"status":"PASS","protected_files_unchanged":len(before),"cases":case_results,"plots":plots,
              "required_accuracy_targets_passed":targets_passed}
    log = "saved_results_validation.json" if resolution is None else f"N{resolution}_saved_results_validation.json"
    (ROOT/"logs"/log).write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))
    if not result["required_accuracy_targets_passed"]:
        raise SystemExit("Saved data verified, but required accuracy targets failed. No successful flow verification claim.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--resolution",type=int)
    main(parser.parse_args().resolution)
