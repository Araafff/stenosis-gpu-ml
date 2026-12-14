"""Compare saved physical OpenLB outputs with the independent 1D reference."""
import argparse
import json
import numpy as np
import pandas as pd
from reference import ROOT, CONFIG, L, H, RHO, G, MU0, MUINF, reference_at_y, scalar_values, viscosity
from io_utils import read_csv, write_table, reopen_table, sha256


def process_case(n):
    directory = ROOT / f"results/N{n}"
    paths = [directory / f for f in ("raw_field.csv", "velocity_profiles.csv", "pressure_profile.csv",
                                     "wall_shear_raw.csv", "mass_flow.csv", "convergence_history.csv")]
    before = {str(p): sha256(p) for p in paths}
    field, profiles, pressures, wall_raw, mass, history = [read_csv(p) for p in paths]
    config = json.loads((directory / "run_configuration.json").read_text())
    np.testing.assert_allclose(config["dt_s"], CONFIG["dt_times_resolution_s"]/n, rtol=1e-15)
    (directory/"physical_configuration.json").write_text(json.dumps(CONFIG,indent=2)+"\n")
    status = json.loads((directory / "run_status.json").read_text())
    exact = scalar_values()
    nx, ny, dx, dt = config["nx"], config["ny"], config["dx_m"], config["dt_s"]
    assert nx == 10*n+1 and ny == n+1 and len(field) == nx*ny
    assert not field.duplicated(["x_m", "y_m"]).any()
    assert np.isfinite(field.select_dtypes("number")).all().all()
    assert (field.density_kg_per_m3 > 0).all()
    assert config["initial_max_speed_m_per_s"] < 1e-12
    assert config["bottom_wall_y_m"] == 0 and config["top_wall_y_m"] == H
    assert (field.material == 3).sum() == (field.material == 4).sum() == n-1
    np.testing.assert_allclose(np.diff(history.time_s), .1, rtol=0, atol=1e-12)
    assert status["converged"] and (history.relative_L2_velocity_change.iloc[-5:] < 1e-8).all()
    assert history.consecutive_checks.iloc[-1] >= 5 and history.max_Mach.max() < .05
    ordered = field.sort_values(["x_m", "y_m"])
    xs, ys = np.sort(field.x_m.unique()), np.sort(field.y_m.unique())
    ux = ordered.ux_m_per_s.to_numpy().reshape(nx, ny)
    uy = ordered.uy_m_per_s.to_numpy().reshape(nx, ny)
    dux_dx, dux_dy = np.gradient(ux, xs, ys, edge_order=2)
    duy_dx, duy_dy = np.gradient(uy, xs, ys, edge_order=2)
    gradient_shear = np.sqrt(2*dux_dx**2+2*duy_dy**2+(dux_dy+duy_dx)**2)
    middle = profiles.loc[profiles.station == "middle"].sort_values("y_m").reset_index(drop=True)
    assert len(middle) == ny
    np.testing.assert_array_equal(middle.ux_m_per_s, ux[(nx-1)//2])
    y = middle.y_m.to_numpy()
    center_index = int(np.argmin(np.abs(y-H/2)))
    reference_u, reference_g, reference_mu = reference_at_y(y)
    frames = {
        "velocity_comparison": pd.DataFrame({
            "y_m": y, "y_over_H": y/H,
            "reference_velocity_m_per_s": reference_u,
            "OpenLB_velocity_m_per_s": middle.ux_m_per_s,
            "absolute_difference_m_per_s": np.abs(middle.ux_m_per_s-reference_u),
            "difference_percent_of_reference_Umax": 100*np.abs(middle.ux_m_per_s-reference_u)/exact["U_max_m_per_s"]}),
        "shear_rate_comparison": pd.DataFrame({
            "y_m": y, "y_over_H": y/H,
            "reference_shear_rate_per_s": reference_g,
            "OpenLB_shear_rate_per_s": middle.shear_rate_stress_per_s,
            "velocity_gradient_shear_rate_per_s": gradient_shear[(nx-1)//2],
            "absolute_difference_per_s": np.abs(middle.shear_rate_stress_per_s-reference_g),
            "difference_percent_of_reference_wall_shear_rate": 100*np.abs(middle.shear_rate_stress_per_s-reference_g)/exact["wall_shear_rate_per_s"]}),
        "viscosity_comparison": pd.DataFrame({
            "y_m": y, "y_over_H": y/H,
            "reference_dynamic_viscosity_Pa_s": reference_mu,
            "OpenLB_dynamic_viscosity_Pa_s": middle.dynamic_viscosity_Pa_s,
            "absolute_difference_Pa_s": np.abs(middle.dynamic_viscosity_Pa_s-reference_mu),
            "absolute_relative_difference_percent": 100*np.abs(middle.dynamic_viscosity_Pa_s-reference_mu)/reference_mu}),
        "pressure_comparison": pd.DataFrame({
            "x_m": pressures.x_m,
            "reference_gauge_pressure_Pa": CONFIG["inlet_gauge_pressure_Pa"]-G*pressures.x_m,
            "OpenLB_gauge_pressure_Pa": pressures.mean_gauge_pressure_Pa,
            "absolute_difference_Pa": np.abs(pressures.mean_gauge_pressure_Pa-(CONFIG["inlet_gauge_pressure_Pa"]-G*pressures.x_m))}),
    }
    grad = (-3*wall_raw.u_wall_m_per_s+4*wall_raw.u_1_m_per_s-wall_raw.u_2_m_per_s)/(2*dx)
    np.testing.assert_allclose(grad, wall_raw.wall_normal_gradient_per_s, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(wall_raw.local_wall_viscosity_Pa_s*np.abs(grad), wall_raw.WSS_Pa,
                               rtol=1e-13, atol=1e-14)
    wall_rows = []
    for wall in ("bottom", "top"):
        samples = wall_raw.loc[wall_raw.wall == wall]
        actual = samples.WSS_Pa.mean()
        wall_rows.append({"wall": wall, "reference_WSS_Pa": exact["wall_WSS_Pa"],
                          "OpenLB_WSS_Pa": actual, "absolute_difference_Pa": abs(actual-exact["wall_WSS_Pa"]),
                          "absolute_relative_difference_percent": 100*abs(actual-exact["wall_WSS_Pa"])/exact["wall_WSS_Pa"],
                          "mean_numerical_wall_viscosity_Pa_s": samples.local_wall_viscosity_Pa_s.mean(),
                          "mean_numerical_wall_gradient_per_s": samples.wall_normal_gradient_per_s.abs().mean()})
    frames["wall_shear_comparison"] = pd.DataFrame(wall_rows)
    inside = pressures.loc[(pressures.x_m >= .2*L-1e-14) & (pressures.x_m <= .8*L+1e-14)]
    slope, intercept = np.polyfit(inside.x_m, inside.mean_gauge_pressure_Pa, 1)
    mean_u = np.trapezoid(middle.ux_m_per_s, y)/H
    q = mean_u*H
    middle_mass = mass.loc[mass.section == "middle", "mass_flow_kg_per_m_s"].item()
    scalar_rows = []
    for quantity, unit, ref, actual in (
        ("mean_velocity", "m/s", exact["U_mean_m_per_s"], mean_u),
        ("volume_flux_per_unit_depth", "m2/s", exact["volume_flux_m2_per_s"], q),
        ("mass_flux_per_unit_depth", "kg/(m s)", exact["mass_flux_kg_per_m_s"], middle_mass),
        ("interior_pressure_gradient_magnitude", "Pa/m", G, -slope),
    ):
        scalar_rows.append({"quantity": quantity, "unit": unit, "reference_value": ref,
                            "OpenLB_value": actual, "absolute_difference": abs(actual-ref),
                            "absolute_relative_difference_percent": 100*abs(actual-ref)/abs(ref)})
    frames["bulk_comparison"] = pd.DataFrame(scalar_rows)
    mass_comparison = []
    for record in mass.itertuples(index=False):
        actual = record.mass_flow_kg_per_m_s
        ref = exact["mass_flux_kg_per_m_s"]
        mass_comparison.append({"section": record.section, "x_m": record.x_m,
                                "reference_mass_flux_kg_per_m_s": ref,
                                "OpenLB_mass_flux_kg_per_m_s": actual,
                                "absolute_difference_kg_per_m_s": abs(actual-ref),
                                "absolute_relative_difference_percent": 100*abs(actual-ref)/ref})
    frames["mass_flux_comparison"] = pd.DataFrame(mass_comparison)
    for name, frame in frames.items():
        write_table(frame, directory / name)
    # Every metric below uses the reopened comparison files.
    saved = {name: reopen_table(directory / name) for name in frames}
    v, g, mu, p, w, bulk = [saved[name] for name in (
        "velocity_comparison", "shear_rate_comparison", "viscosity_comparison", "pressure_comparison",
        "wall_shear_comparison", "bulk_comparison")]
    np.testing.assert_array_equal(v.OpenLB_velocity_m_per_s, middle.ux_m_per_s)
    np.testing.assert_array_equal(g.OpenLB_shear_rate_per_s, middle.shear_rate_stress_per_s)
    np.testing.assert_array_equal(mu.OpenLB_dynamic_viscosity_Pa_s, middle.dynamic_viscosity_Pa_s)
    l2 = lambda numerical, ref: float(np.linalg.norm(np.asarray(numerical)-np.asarray(ref))/np.linalg.norm(ref))
    u_error = l2(v.OpenLB_velocity_m_per_s, v.reference_velocity_m_per_s)
    mean_record = bulk.loc[bulk.quantity == "mean_velocity"].iloc[0]
    pressure_record = bulk.loc[bulk.quantity == "interior_pressure_gradient_magnitude"].iloc[0]
    inlet = mass.loc[mass.section == "inlet", "mass_flow_kg_per_m_s"].item()
    outlet = mass.loc[mass.section == "outlet", "mass_flow_kg_per_m_s"].item()
    mass_error = abs(inlet-outlet)/(.5*(abs(inlet)+abs(outlet)))
    development = {}
    extracted = []
    for name in ("one_third", "middle", "two_thirds"):
        profile = profiles.loc[profiles.station == name].sort_values("y_m").copy()
        ix = np.argmin(np.abs(xs-profile.x_m.iloc[0]))
        profile["velocity_gradient_shear_rate_per_s"] = gradient_shear[ix]
        profile["gauge_pressure_Pa"] = ordered.gauge_pressure_Pa.to_numpy().reshape(nx, ny)[ix]
        extracted.append(profile)
        if name != "middle":
            development[name] = {"actual_x_m": float(profile.x_m.iloc[0]),
                                 "relative_L2_velocity_difference_from_middle": l2(profile.ux_m_per_s, v.OpenLB_velocity_m_per_s),
                                 "relative_L2_velocity_error_against_reference": l2(profile.ux_m_per_s, v.reference_velocity_m_per_s)}
    pd.concat(extracted).to_csv(directory / "developed_profiles.csv", index=False, float_format="%.17g")
    metrics = {"N": n, "nx": nx, "ny": ny, "dx_m": dx, "dt_s": dt,
        "tau_infinity": config["tau_infinity"], "tau_zero": config["tau_zero"],
        "backend": config["backend"], "threads": config["threads"],
        "converged": bool(status["converged"]), "physical_time_s": status["physical_time_s"],
        "steps": status["steps"], "wall_clock_s": status["wall_clock_s"],
        "velocity_relative_L2_error": u_error,
        "velocity_max_error_over_reference_Umax": float(v.absolute_difference_m_per_s.max()/exact["U_max_m_per_s"]),
        "numerical_Umax_m_per_s": float(v.OpenLB_velocity_m_per_s.max()),
        "numerical_Umean_m_per_s": float(mean_record.OpenLB_value),
        "mean_velocity_relative_error": float(mean_record.absolute_relative_difference_percent/100),
        "numerical_volume_flux_m2_per_s": float(bulk.loc[bulk.quantity == "volume_flux_per_unit_depth", "OpenLB_value"].item()),
        "shear_rate_relative_L2_error": l2(g.OpenLB_shear_rate_per_s, g.reference_shear_rate_per_s),
        "viscosity_relative_L2_error": l2(mu.OpenLB_dynamic_viscosity_Pa_s, mu.reference_dynamic_viscosity_Pa_s),
        "finite_difference_shear_rate_relative_L2_error": l2(g.velocity_gradient_shear_rate_per_s, g.reference_shear_rate_per_s),
        "numerical_interior_pressure_gradient_Pa_per_m": float(pressure_record.OpenLB_value),
        "pressure_gradient_relative_error": float(pressure_record.absolute_relative_difference_percent/100),
        "pressure_intercept_Pa": float(intercept),
        "bottom_WSS_Pa": float(w.loc[w.wall == "bottom", "OpenLB_WSS_Pa"].item()),
        "top_WSS_Pa": float(w.loc[w.wall == "top", "OpenLB_WSS_Pa"].item()),
        "bottom_WSS_relative_error": float(w.loc[w.wall == "bottom", "absolute_relative_difference_percent"].item()/100),
        "top_WSS_relative_error": float(w.loc[w.wall == "top", "absolute_relative_difference_percent"].item()/100),
        "inlet_mass_flux_kg_per_m_s": float(inlet), "outlet_mass_flux_kg_per_m_s": float(outlet),
        "mass_imbalance": float(mass_error), "maximum_monitored_Mach": status["maximum_monitored_Mach"],
        "density_min_kg_per_m3": float(field.density_kg_per_m3.min()),
        "density_max_kg_per_m3": float(field.density_kg_per_m3.max()),
        "viscosity_min_Pa_s": float(field.dynamic_viscosity_Pa_s.min()),
        "viscosity_max_Pa_s": float(field.dynamic_viscosity_Pa_s.max()),
        "centerline_stress_shear_rate_per_s": float(middle.shear_rate_stress_per_s.iloc[center_index]),
        "centerline_velocity_gradient_shear_rate_per_s": float(gradient_shear[(nx-1)//2,center_index]),
        "centerline_dynamic_viscosity_Pa_s": float(middle.dynamic_viscosity_Pa_s.iloc[center_index]),
        "midchannel_max_constitutive_closure_absolute_difference_Pa_s": float(np.max(np.abs(
            middle.dynamic_viscosity_Pa_s.to_numpy()-viscosity(middle.shear_rate_stress_per_s.to_numpy())))),
        "development_profiles": development, "raw_files_sha256": before,
        "relative_error_scales": "Velocity differences use reference Umax; shear differences use reference wall shear; L2 norms avoid wall/center division by zero. Viscosity pointwise errors divide by strictly positive reference viscosity.",
        "wall_shear_method": "Second-order numerical one-sided wall gradient times actual local wall dynamic viscosity reconstructed from OMEGA, averaged over x/L in [0.2,0.8]."}
    targets = CONFIG["targets"]
    metrics["targets"] = {
        "velocity_L2_below_1_percent": u_error < targets["velocity_relative_L2"],
        "mean_velocity_below_1_percent": metrics["mean_velocity_relative_error"] < targets["mean_velocity_relative_error"],
        "pressure_gradient_below_1_percent": metrics["pressure_gradient_relative_error"] < targets["pressure_gradient_relative_error"],
        "bottom_WSS_below_3_percent": metrics["bottom_WSS_relative_error"] < targets["wall_WSS_relative_error"],
        "top_WSS_below_3_percent": metrics["top_WSS_relative_error"] < targets["wall_WSS_relative_error"],
        "mass_imbalance_below_0_1_percent": mass_error < targets["mass_imbalance"],
    }
    metrics["all_accuracy_targets_passed"] = all(metrics["targets"].values())
    assert before == {str(p): sha256(p) for p in paths}
    (directory / "metrics.json").write_text(json.dumps(metrics, indent=2)+"\n")
    print(json.dumps({k:v for k,v in metrics.items() if k != "raw_files_sha256"}, indent=2))
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--resolution", type=int, required=True)
    process_case(parser.parse_args().resolution)
