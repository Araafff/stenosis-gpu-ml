"""Create comparisons from saved raw OpenLB data, then reopen before errors."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import Workbook, load_workbook
from analytical_reference import ROOT, CONFIG, L, H, RHO, MU, G, velocity, pressure, values


def read_csv(path):
    return pd.read_csv(path, float_precision="round_trip")


def write_comparison(frame, path):
    frame.to_csv(path.with_suffix(".csv"), index=False, float_format="%.17g")
    wb = Workbook()
    ws = wb.active
    ws.title = "Comparison"
    ws.append(list(frame.columns))
    for row in frame.itertuples(index=False, name=None):
        ws.append(list(row))
    wb.save(path.with_suffix(".xlsx"))
    wb.close()


def reopen_comparison(path):
    csv_frame = read_csv(path.with_suffix(".csv"))
    wb = load_workbook(path.with_suffix(".xlsx"), data_only=False)
    assert len(wb.worksheets) == 1
    ws = wb.active
    content = list(ws.values)
    assert list(content[0]) == list(csv_frame.columns)
    assert len(content)-1 == len(csv_frame)
    assert not ws._charts and not ws.tables
    assert all(not c.has_style and c.data_type != "f" for row in ws for c in row)
    excel_frame = pd.DataFrame(content[1:], columns=content[0])
    for name in csv_frame:
        if pd.api.types.is_numeric_dtype(csv_frame[name]):
            assert np.isfinite(csv_frame[name]).all()
            np.testing.assert_allclose(csv_frame[name], excel_frame[name].astype(float),
                                       rtol=5e-15, atol=1e-17)
        else:
            assert list(csv_frame[name]) == list(excel_frame[name])
    wb.close()
    return csv_frame


def process_case(n):
    directory = ROOT / f"results/N{n}"
    configuration = json.loads((directory / "run_configuration.json").read_text())
    status = json.loads((directory / "run_status.json").read_text())
    raw_paths = [directory / name for name in (
        "raw_field.csv", "velocity_profiles.csv", "pressure_profile.csv",
        "wall_shear_raw.csv", "mass_flow.csv", "convergence_history.csv")]
    digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    before = {str(p): digest(p) for p in raw_paths}
    field, profiles, pressures, shear, mass, history = [read_csv(p) for p in raw_paths]
    nx, ny, dx = configuration["nx"], configuration["ny"], configuration["dx_m"]
    assert nx == 10*n+1 and ny == n+1 and len(field) == nx*ny
    assert not field.duplicated(["x_m", "y_m"]).any()
    assert np.isfinite(field.select_dtypes("number")).all().all()
    assert (field.density_kg_per_m3 > 0).all()
    assert configuration["initial_max_speed_m_per_s"] < 1e-12
    assert configuration["bottom_wall_y_m"] == 0 and configuration["top_wall_y_m"] == H
    assert np.isclose(configuration["tau"], .5+3*(MU/RHO)*configuration["dt_s"]/dx**2)
    material_counts = field.material.value_counts()
    assert material_counts[3] == material_counts[4] == n-1
    assert material_counts[2] == 2*nx
    assert history.time_s.iloc[-1] == status["physical_time_s"]
    np.testing.assert_allclose(np.diff(history.time_s), CONFIG["monitor_interval_s"], atol=1e-12)
    actual_converged = bool(status["converged"] and len(history) >= 5 and
                            (history.relative_L2_velocity_change.iloc[-5:] <
                             CONFIG["relative_velocity_change_tolerance"]).all())
    assert actual_converged == status["converged"]
    assert history.max_Mach.max() < .05

    middle = profiles.loc[profiles.station == "middle"].sort_values("y_m").reset_index(drop=True)
    assert len(middle) == ny and middle.x_m.nunique() == 1
    np.testing.assert_allclose(middle.x_m, L/2, rtol=0, atol=1e-14)
    field_middle = field.loc[np.isclose(field.x_m, middle.x_m.iloc[0], rtol=0, atol=dx/10)].sort_values("y_m")
    np.testing.assert_array_equal(middle.ux_m_per_s, field_middle.ux_m_per_s)
    analytical = velocity(middle.y_m.to_numpy())
    u_max = values()["maximum_velocity_m_per_s"]
    velocity_frame = pd.DataFrame({
        "y_m": middle.y_m,
        "y_over_H": middle.y_m/H,
        "analytical_velocity_m_per_s": analytical,
        "OpenLB_velocity_m_per_s": middle.ux_m_per_s,
        "absolute_difference_m_per_s": np.abs(middle.ux_m_per_s-analytical),
        "difference_percent_of_analytical_Umax": 100*np.abs(middle.ux_m_per_s-analytical)/u_max,
    })
    write_comparison(velocity_frame, directory / "velocity_comparison")
    pressure_frame = pd.DataFrame({
        "x_m": pressures.x_m,
        "analytical_gauge_pressure_Pa": pressure(pressures.x_m),
        "OpenLB_gauge_pressure_Pa": pressures.mean_gauge_pressure_Pa,
        "absolute_difference_Pa": np.abs(pressures.mean_gauge_pressure_Pa-pressure(pressures.x_m)),
    })
    write_comparison(pressure_frame, directory / "pressure_comparison")
    # Independent check of every C++ wall gradient against its saved numerical stencil.
    gradient = (-3*shear.u_wall_m_per_s+4*shear.u_1_m_per_s-shear.u_2_m_per_s)/(2*dx)
    np.testing.assert_allclose(gradient, shear.wall_normal_gradient_per_s, rtol=1e-13, atol=1e-12)
    np.testing.assert_allclose(MU*np.abs(gradient), shear.WSS_Pa, rtol=1e-13, atol=1e-14)
    exact_wss = values()["wall_shear_magnitude_Pa"]
    shear_rows = []
    for wall in ("bottom", "top"):
        actual = shear.loc[shear.wall == wall, "WSS_Pa"].mean()
        shear_rows.append({"wall": wall, "analytical_WSS_Pa": exact_wss,
                           "OpenLB_WSS_Pa": actual,
                           "absolute_difference_Pa": abs(actual-exact_wss),
                           "relative_difference_percent": 100*abs(actual-exact_wss)/exact_wss})
    write_comparison(pd.DataFrame(shear_rows), directory / "wall_shear_comparison")

    # Reopen all saved comparison files; all error metrics below use these values.
    v = reopen_comparison(directory / "velocity_comparison")
    p = reopen_comparison(directory / "pressure_comparison")
    w = reopen_comparison(directory / "wall_shear_comparison")
    np.testing.assert_array_equal(v.OpenLB_velocity_m_per_s, middle.ux_m_per_s)
    np.testing.assert_array_equal(p.OpenLB_gauge_pressure_Pa, pressures.mean_gauge_pressure_Pa)
    relative_l2 = np.linalg.norm(v.OpenLB_velocity_m_per_s-v.analytical_velocity_m_per_s)/np.linalg.norm(v.analytical_velocity_m_per_s)
    linf = v.absolute_difference_m_per_s.max()/u_max
    interior = p.loc[(p.x_m >= .2*L-1e-14) & (p.x_m <= .8*L+1e-14)]
    slope, intercept = np.polyfit(interior.x_m, interior.OpenLB_gauge_pressure_Pa, 1)
    gradient_error = abs(-slope-G)/G
    inlet_mass = mass.loc[mass.section == "inlet", "mass_flow_kg_per_m_s"].item()
    outlet_mass = mass.loc[mass.section == "outlet", "mass_flow_kg_per_m_s"].item()
    imbalance = abs(inlet_mass-outlet_mass)/(.5*(abs(inlet_mass)+abs(outlet_mass)))
    development = {}
    for name in ("one_third", "two_thirds"):
        station = profiles.loc[profiles.station == name].sort_values("y_m")
        np.testing.assert_array_equal(station.y_m, middle.y_m)
        development[name] = {
            "actual_x_m": float(station.x_m.iloc[0]),
            "relative_L2_difference_from_midchannel": float(np.linalg.norm(station.ux_m_per_s.to_numpy()-v.OpenLB_velocity_m_per_s.to_numpy())/np.linalg.norm(v.OpenLB_velocity_m_per_s)),
            "relative_L2_error_against_analytical": float(np.linalg.norm(station.ux_m_per_s.to_numpy()-v.analytical_velocity_m_per_s.to_numpy())/np.linalg.norm(v.analytical_velocity_m_per_s)),
        }
    density_min, density_max = field.density_kg_per_m3.min(), field.density_kg_per_m3.max()
    metrics = {"N": n, "nx": nx, "ny": ny, "dx_m": dx,
               "dt_s": configuration["dt_s"], "tau": configuration["tau"],
               "backend": configuration["backend"], "threads": configuration["threads"],
               "converged": actual_converged, "physical_time_s": status["physical_time_s"],
               "steps": status["steps"], "wall_clock_s": status["wall_clock_s"],
               "relative_L2_velocity_error": float(relative_l2),
               "max_abs_velocity_error_over_analytical_Umax": float(linf),
               "numerical_Umax_m_per_s": float(v.OpenLB_velocity_m_per_s.max()),
               "numerical_Umean_m_per_s": float(np.trapezoid(v.OpenLB_velocity_m_per_s, v.y_m)/H),
               "interior_pressure_gradient_Pa_per_m": float(-slope),
               "interior_pressure_intercept_Pa": float(intercept),
               "relative_interior_pressure_gradient_error": float(gradient_error),
               "interior_pressure_profile_relative_L2_error": float(np.linalg.norm(interior.OpenLB_gauge_pressure_Pa-interior.analytical_gauge_pressure_Pa)/np.linalg.norm(interior.analytical_gauge_pressure_Pa)),
               "bottom_WSS_Pa": float(w.loc[w.wall == "bottom", "OpenLB_WSS_Pa"].item()),
               "top_WSS_Pa": float(w.loc[w.wall == "top", "OpenLB_WSS_Pa"].item()),
               "relative_bottom_WSS_error": float(w.loc[w.wall == "bottom", "relative_difference_percent"].item()/100),
               "relative_top_WSS_error": float(w.loc[w.wall == "top", "relative_difference_percent"].item()/100),
               "inlet_mass_flow_kg_per_m_s": float(inlet_mass),
               "outlet_mass_flow_kg_per_m_s": float(outlet_mass),
               "relative_mass_imbalance": float(imbalance),
               "maximum_monitored_Mach": status["maximum_monitored_Mach"],
               "density_min_kg_per_m3": float(density_min),
               "density_max_kg_per_m3": float(density_max),
               "density_range_relative_to_reference": float((density_max-density_min)/RHO),
               "maximum_transverse_velocity_over_Umax": float(field.uy_m_per_s.abs().max()/u_max),
               "development_profiles": development,
               "development_within_one_percent": all(s["relative_L2_difference_from_midchannel"] < .01 for s in development.values()),
               "numerical_WSS_method": "Second-order one-sided wall-normal derivative (-3*u_wall+4*u_1-u_2)/(2*dx), multiplied by physical dynamic mu; means over x/L in [0.2,0.8].",
               "pressure_fit_region_m": [.2*L, .8*L],
               "mass_flow_convention": "Positive streamwise mass flux per unit depth, trapezoidal integral of numerical rho_phys*u_x over 0<=y<=H.",
               "raw_files_sha256": before}
    metrics["targets"] = {
        "velocity_L2_below_1_percent": bool(relative_l2 < .01),
        "pressure_gradient_below_1_percent": bool(gradient_error < .01),
        "bottom_WSS_below_3_percent": bool(metrics["relative_bottom_WSS_error"] < .03),
        "top_WSS_below_3_percent": bool(metrics["relative_top_WSS_error"] < .03),
        "mass_imbalance_below_0_1_percent": bool(imbalance < .001),
    }
    metrics["all_accuracy_targets_passed"] = all(metrics["targets"].values())
    assert before == {str(path): digest(path) for path in raw_paths}
    (directory / "metrics.json").write_text(json.dumps(metrics, indent=2)+"\n")
    print(json.dumps({k: value for k, value in metrics.items() if k != "raw_files_sha256"}, indent=2))
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--resolution", type=int, required=True)
    args = parser.parse_args()
    process_case(args.resolution)
