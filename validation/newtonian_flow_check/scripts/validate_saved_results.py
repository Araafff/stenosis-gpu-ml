"""Independent saved-field, comparison, convergence, and preservation checks."""
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
import pandas as pd
from PIL import Image
from analytical_reference import ROOT, CONFIG, L, H, RHO, MU, G, velocity, pressure, values
from postprocess import reopen_comparison


def main():
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    original = json.loads((ROOT / "logs/protected_files_before.json").read_text())
    assert all(Path(p).is_file() and sha(p) == digest for p, digest in original.items()), "A protected input/source file changed"
    protected_roots = [ROOT.parent / "viscosity_check", Path("/home/exouser/software/olb-1.9r0")]
    current_paths = {str(p) for directory in protected_roots for p in directory.rglob("*") if p.is_file()}
    current_paths.add(str(ROOT.parent / "Figure_1A_Graph_Data.xlsx"))
    assert current_paths == set(original), "Protected directory file inventory changed"
    case_checks = []
    for n in CONFIG["resolutions"]:
        directory = ROOT / f"results/N{n}"
        c = json.loads((directory / "run_configuration.json").read_text())
        m = json.loads((directory / "metrics.json").read_text())
        status = json.loads((directory / "run_status.json").read_text())
        raw = pd.read_csv(directory / "raw_field.csv", float_precision="round_trip").sort_values(["x_m", "y_m"])
        nx, ny = c["nx"], c["ny"]
        assert len(raw) == nx*ny and not raw.duplicated(["x_m", "y_m"]).any()
        xs, ys = np.sort(raw.x_m.unique()), np.sort(raw.y_m.unique())
        assert len(xs) == nx and len(ys) == ny
        np.testing.assert_allclose([xs[0], xs[-1], ys[0], ys[-1]], [0, L, 0, H], rtol=0, atol=1e-14)
        np.testing.assert_allclose(np.diff(xs), c["dx_m"], rtol=1e-12, atol=1e-17)
        np.testing.assert_allclose(np.diff(ys), c["dx_m"], rtol=1e-12, atol=1e-17)
        ux = raw.ux_m_per_s.to_numpy().reshape(nx, ny)
        uy = raw.uy_m_per_s.to_numpy().reshape(nx, ny)
        rho = raw.density_kg_per_m3.to_numpy().reshape(nx, ny)
        p = raw.gauge_pressure_Pa.to_numpy().reshape(nx, ny)
        np.testing.assert_allclose(p, (rho/RHO-1)*c["pressure_conversion_Pa"]/3, rtol=1e-11, atol=1e-12)
        assert np.abs(ux[:, [0, -1]]).max() < 1e-12 and np.abs(uy[:, [0, -1]]).max() < 1e-12
        pressures = pd.read_csv(directory / "pressure_profile.csv", float_precision="round_trip")
        np.testing.assert_array_equal(pressures.x_m, xs)
        np.testing.assert_allclose(pressures.mean_gauge_pressure_Pa, p[:, 1:-1].mean(axis=1), rtol=1e-13, atol=1e-12)
        mass = pd.read_csv(directory / "mass_flow.csv", float_precision="round_trip")
        for name, ix in (("inlet", 0), ("outlet", nx-1), ("middle", (nx-1)//2)):
            record = mass.loc[mass.section == name].iloc[0]
            np.testing.assert_allclose(record.mass_flow_kg_per_m_s,
                                       np.trapezoid(rho[ix]*ux[ix], ys), rtol=1e-12, atol=1e-15)
            np.testing.assert_allclose(record.volume_flow_m2_per_s,
                                       np.trapezoid(ux[ix], ys), rtol=1e-12, atol=1e-17)
        shear = pd.read_csv(directory / "wall_shear_raw.csv", float_precision="round_trip")
        for wall, offsets in (("bottom", (0, 1, 2)), ("top", (ny-1, ny-2, ny-3))):
            wall_rows = shear.loc[shear.wall == wall]
            x_indices = np.searchsorted(xs, wall_rows.x_m.to_numpy())
            np.testing.assert_array_equal(xs[x_indices], wall_rows.x_m)
            u0, u1, u2 = [ux[x_indices, iy] for iy in offsets]
            for actual, expected in ((wall_rows.u_wall_m_per_s, u0),
                                     (wall_rows.u_1_m_per_s, u1), (wall_rows.u_2_m_per_s, u2)):
                np.testing.assert_array_equal(actual, expected)
            np.testing.assert_allclose(wall_rows.WSS_Pa, MU*np.abs((-3*u0+4*u1-u2)/(2*c["dx_m"])),
                                       rtol=1e-12, atol=1e-14)
        history = pd.read_csv(directory / "convergence_history.csv", float_precision="round_trip")
        count = 0
        for change, stored in zip(history.relative_L2_velocity_change, history.consecutive_checks):
            count = count+1 if change < 1e-8 else 0
            assert count == stored
        assert count >= 5 and status["converged"] and m["converged"]
        assert history.max_Mach.max() == status["maximum_monitored_Mach"] < .05
        assert c["initial_max_speed_m_per_s"] < 1e-12
        v = reopen_comparison(directory / "velocity_comparison")
        pc = reopen_comparison(directory / "pressure_comparison")
        wc = reopen_comparison(directory / "wall_shear_comparison")
        np.testing.assert_array_equal(v.OpenLB_velocity_m_per_s, ux[(nx-1)//2])
        np.testing.assert_allclose(v.analytical_velocity_m_per_s, velocity(v.y_m), rtol=1e-14, atol=1e-17)
        np.testing.assert_allclose(pc.analytical_gauge_pressure_Pa, pressure(pc.x_m), rtol=1e-14, atol=1e-15)
        v_error = np.linalg.norm(v.OpenLB_velocity_m_per_s-v.analytical_velocity_m_per_s)/np.linalg.norm(v.analytical_velocity_m_per_s)
        inside = pc.loc[(pc.x_m >= .2*L-1e-14) & (pc.x_m <= .8*L+1e-14)]
        slope = np.polyfit(inside.x_m, inside.OpenLB_gauge_pressure_Pa, 1)[0]
        np.testing.assert_allclose(v_error, m["relative_L2_velocity_error"], rtol=1e-13, atol=1e-16)
        np.testing.assert_allclose(abs(-slope-G)/G, m["relative_interior_pressure_gradient_error"], rtol=1e-10, atol=1e-15)
        for wall in ("bottom", "top"):
            actual = shear.loc[shear.wall == wall, "WSS_Pa"].mean()
            np.testing.assert_allclose(actual, wc.loc[wc.wall == wall, "OpenLB_WSS_Pa"].item(), rtol=1e-14)
        assert all(sha(path) == digest for path, digest in m["raw_files_sha256"].items())
        case_checks.append({"N": n, "raw_field_rows": len(raw), "converged": True,
                            "pressure_averages_verified_from_raw_field": True,
                            "mass_fluxes_verified_from_raw_field": True,
                            "WSS_stencils_verified_from_raw_field": True,
                            "plain_CSV_and_single_sheet_Excel_verified": True,
                            "error_metrics_independently_verified": True})
    plot_checks = []
    for name in ("velocity_profile_comparison", "pressure_profile_comparison", "grid_refinement_errors"):
        png, pdf = [ROOT / f"figures/{name}.{suffix}" for suffix in ("png", "pdf")]
        with Image.open(png) as im:
            assert im.size == (2250, 1500)
            assert all(abs(d-300) < .01 for d in im.info["dpi"])
        result = subprocess.check_output(["pdfimages", "-list", str(pdf)], text=True)
        assert len(result.strip().splitlines()) == 2, "PDF contains a raster image"
        plot_checks.append({"figure": name, "PNG_300_dpi": True, "PDF_vector_no_raster": True})
    audit = json.loads((ROOT / "logs/plot_audit.json").read_text())
    assert audit["input_files_unchanged"]
    verification = json.loads((ROOT / "results/verification_status.json").read_text())
    assert verification["overall_project_verification_passed"], "Project verification targets failed"
    result = {"status": "PASS", "protected_files_unchanged": len(original),
              "case_checks": case_checks, "plot_checks": plot_checks,
              "overall_project_verification_passed": True}
    (ROOT / "logs/saved_results_validation.json").write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
