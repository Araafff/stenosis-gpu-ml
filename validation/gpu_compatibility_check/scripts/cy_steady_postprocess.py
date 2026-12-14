"""Read completed saved fields; compare with the preserved independent 1D law."""
from pathlib import Path
import csv
import hashlib
import json
import numpy as np
import pandas as pd


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_csv(path):
    # Python float parsing preserves 17-digit stored values across pandas
    # versions without relying on deprecated parser precision options.
    with Path(path).open() as stream:
        columns = next(csv.reader(stream))
    text_or_bool = {"station", "wall", "section", "backend", "metric", "passed", "field", "cell_type"}
    return pd.read_csv(path, converters={name: float for name in columns if name not in text_or_bool})


def write_csv(frame, path):
    frame.to_csv(path, index=False, float_format="%.17g")
    saved = read_csv(path)
    if list(saved.columns) != list(frame.columns) or len(saved) != len(frame):
        raise RuntimeError("Saved comparison shape changed: " + str(path))
    for name in frame.select_dtypes("number"):
        np.testing.assert_array_equal(saved[name], frame[name])


def relative_l2(actual, reference):
    denominator = np.linalg.norm(reference)
    if not denominator > 0:
        raise RuntimeError("Zero reference norm")
    return float(np.linalg.norm(np.asarray(actual) - reference) / denominator)


def analyze_case(folder, reference, criteria, expected):
    folder = Path(folder)
    paths = [folder / name for name in ("raw_field.csv", "run_configuration.json", "run_status.json", "convergence_history.csv")]
    before = {str(path): sha(path) for path in paths}
    field = read_csv(paths[0]).sort_values(["ix", "iy"]).reset_index(drop=True)
    config, status = (json.loads(path.read_text()) for path in paths[1:3])
    history = read_csv(paths[3])
    n, nx, ny = expected["N"], expected["nx"], expected["ny"]
    dx, dt = expected["dx_m"], expected["dt_s"]
    H, L, rho = expected["H_m"], expected["L_m"], expected["density_kg_per_m3"]
    configuration_keys = {
        "N": n, "nx": nx, "ny": ny, "H_m": H, "L_m": L,
        "rho_kg_m3": rho, "pin_Pa": expected["inlet_gauge_pressure_Pa"],
        "pout_Pa": expected["outlet_gauge_pressure_Pa"], "mu_zero_Pa_s": expected["mu_0_Pa_s"],
        "mu_inf_Pa_s": expected["mu_inf_Pa_s"], "lambda_s": expected["lambda_s"],
        "a": expected["a"], "n": expected["n"], "dx_m": dx, "dt_s": dt,
        "tau_zero": expected["tau_zero"], "tau_inf": expected["tau_inf"],
        "lambda_lattice": expected["lambda_lattice"], "rho_in_lattice": expected["rho_in_lattice"],
        "rho_out_lattice": 1, "initial_velocity_m_s": 0,
        "body_force": False, "double_precision": True, "local_CY_boundary": True,
    }
    for key, value in configuration_keys.items():
        if isinstance(value, bool):
            assert config.get(key) is value, key
        else:
            np.testing.assert_allclose(config[key], value, rtol=1e-14, atol=1e-16, err_msg=key)
    if len(field) != nx * ny or field.duplicated(["ix", "iy"]).any():
        raise RuntimeError("Missing or duplicate cells")
    if not np.isfinite(field.to_numpy()).all():
        raise RuntimeError("Nonfinite final fields")
    np.testing.assert_array_equal(field.ix.to_numpy(), np.repeat(np.arange(nx), ny))
    np.testing.assert_array_equal(field.iy.to_numpy(), np.tile(np.arange(ny), nx))
    np.testing.assert_allclose(field.x_m.to_numpy(), field.ix.to_numpy() * dx, rtol=0, atol=1e-14)
    np.testing.assert_allclose(field.y_m.to_numpy(), field.iy.to_numpy() * dx, rtol=0, atol=1e-14)
    assert (field.material == 3).sum() == (field.material == 4).sum() == n - 1
    assert (field.rho_lattice > 0).all() and (field.raw_rho_lattice > 0).all()
    assert ((field.omega > 0) & (field.omega < 2)).all()
    assert (field.dynamic_viscosity_Pa_s >= expected["mu_inf_Pa_s"] - 1e-12).all()
    assert (field.dynamic_viscosity_Pa_s <= expected["mu_0_Pa_s"] + 1e-12).all()
    np.testing.assert_allclose(field.dynamic_viscosity_Pa_s, (1 / field.omega - .5) * rho * dx**2 / (3 * dt), rtol=1e-13, atol=1e-14)
    np.testing.assert_allclose(field.rho_lattice, field.raw_rho_lattice, rtol=0, atol=1e-10)
    np.testing.assert_allclose(field.ux_m_per_s, field.raw_ux_m_per_s, rtol=0, atol=1e-10)
    np.testing.assert_allclose(field.uy_m_per_s, field.raw_uy_m_per_s, rtol=0, atol=1e-10)
    np.testing.assert_allclose(field.gauge_pressure_Pa, (field.rho_lattice - 1) * rho * (dx / dt)**2 / 3, rtol=1e-12, atol=1e-12)
    assert status["converged"] and status["completed_states_checked"] == status["steps"] + 1
    assert status["steps"] <= expected["maximum_steps"] and status["maximum_Mach"] < .05
    assert status["maximum_relative_density_range"] < .01
    np.testing.assert_allclose(history.time_s, history.step * dt, rtol=0, atol=1e-12)
    np.testing.assert_allclose(np.diff(history.time_s), .1, rtol=0, atol=1e-12)
    assert int(history.step.iloc[-1]) == status["steps"] and status["consecutive_passes"] >= 5
    for key in ("velocity_relative_L2_change", "viscosity_relative_L2_change", "bottom_WSS_relative_L2_change", "top_WSS_relative_L2_change", "pressure_drop_change_over_reference"):
        assert len(history) >= 5 and (history[key].iloc[-5:] < criteria["convergence"][key]).all(), key
    ux, uy, mu, gamma, pressure, density = [field[name].to_numpy().reshape(nx, ny) for name in (
        "ux_m_per_s", "uy_m_per_s", "dynamic_viscosity_Pa_s", "shear_rate_stress_per_s", "gauge_pressure_Pa", "density_kg_per_m3")]
    xs, ys = np.arange(nx) * dx, np.arange(ny) * dx
    # Obtain exact profile from the original independent brentq/quad module.
    reference_u, reference_g, reference_mu = reference.reference_at_y(ys)
    exact = reference.scalar_values(True)
    du_dx, du_dy = np.gradient(ux, xs, ys, edge_order=2)
    dv_dx, dv_dy = np.gradient(uy, xs, ys, edge_order=2)
    gradient_g = np.sqrt(2 * du_dx**2 + 2 * dv_dy**2 + (du_dy + dv_dx)**2)
    middle = (nx - 1) // 2
    profiles = []
    for label, ix in (("one_third", round((nx - 1) / 3)), ("middle", middle), ("two_thirds", round(2 * (nx - 1) / 3))):
        profiles.append(pd.DataFrame({
            "station": label, "x_m": xs[ix], "y_m": ys, "y_over_H": ys / H,
            "reference_ux_m_s": reference_u, "OpenLB_ux_m_s": ux[ix], "OpenLB_uy_m_s": uy[ix],
            "velocity_absolute_difference_m_s": abs(ux[ix] - reference_u),
            "velocity_difference_over_reference_Umax": abs(ux[ix] - reference_u) / exact["U_max_m_per_s"],
            "reference_gamma_s_1": reference_g, "OpenLB_stress_gamma_s_1": gamma[ix],
            "OpenLB_gradient_gamma_s_1": gradient_g[ix], "reference_mu_Pa_s": reference_mu,
            "OpenLB_mu_Pa_s": mu[ix], "mu_absolute_difference_Pa_s": abs(mu[ix] - reference_mu),
            "mu_law_at_saved_stress_gamma_Pa_s": reference.viscosity(gamma[ix]),
        }))
    wall = []
    for ix in range(2 * n, 8 * n + 1):
        for side, label in ((0, "bottom"), (1, "top")):
            iy, sign = (0, 1) if side == 0 else (ny - 1, -1)
            u0, u1, u2 = (ux[ix, iy + j * sign] for j in range(3))
            gradient = (-3 * u0 + 4 * u1 - u2) / (2 * dx)
            value = mu[ix, iy] * abs(gradient)
            wall.append({"x_m": xs[ix], "wall": label, "u_wall_m_s": u0, "u_1_m_s": u1, "u_2_m_s": u2,
                         "gradient_s_1": gradient, "local_wall_mu_Pa_s": mu[ix, iy], "OpenLB_WSS_Pa": value,
                         "reference_WSS_Pa": exact["wall_WSS_Pa"], "absolute_difference_Pa": abs(value - exact["wall_WSS_Pa"])})
    wall = pd.DataFrame(wall)
    pressure_mean = pressure[:, 1:-1].mean(axis=1)
    slope, intercept = np.polyfit(xs[2*n:8*n+1], pressure_mean[2*n:8*n+1], 1)
    mean = np.trapezoid(ux[middle], ys) / H
    flux = []
    for label, ix in (("inlet", 0), ("middle", middle), ("outlet", nx-1)):
        flux.append({"section": label, "x_m": xs[ix], "volume_flux_m2_s": float(np.trapezoid(ux[ix], ys)),
                     "mass_flux_kg_per_m_s": float(np.trapezoid(density[ix] * ux[ix], ys))})
    flux = pd.DataFrame(flux)
    inlet, outlet = flux.mass_flux_kg_per_m_s.iloc[[0, 2]]
    mass_scale = .5 * (abs(inlet) + abs(outlet))
    if mass_scale <= 0:
        raise RuntimeError("Zero flux cannot establish mass balance")
    actual_bottom, actual_top = (float(wall.loc[wall.wall == label, "OpenLB_WSS_Pa"].mean()) for label in ("bottom", "top"))
    metrics = {
        "N": n, "steps": status["steps"], "physical_time_s": status["physical_time_s"], "converged": True,
        "numerical_Umax_m_s": float(ux[middle].max()), "numerical_Umean_m_s": float(mean),
        "numerical_volume_flux_m2_s": float(mean * H), "reference": exact,
        "velocity_relative_L2_error": float(np.linalg.norm(np.column_stack((ux[middle] - reference_u, uy[middle]))) / np.linalg.norm(reference_u)),
        "mean_velocity_relative_error": float(abs(mean - exact["U_mean_m_per_s"]) / exact["U_mean_m_per_s"]),
        "shear_rate_relative_L2_error": relative_l2(gamma[middle], reference_g),
        "viscosity_relative_L2_error": relative_l2(mu[middle], reference_mu),
        "numerical_pressure_gradient_Pa_m": float(-slope),
        "pressure_gradient_relative_error": float(abs(-slope - exact["pressure_gradient_Pa_per_m"]) / exact["pressure_gradient_Pa_per_m"]),
        "numerical_interior_pressure_drop_Pa": float(pressure_mean[2*n] - pressure_mean[8*n]),
        "reference_interior_pressure_drop_Pa": float(exact["pressure_gradient_Pa_per_m"] * (xs[8*n] - xs[2*n])),
        "interior_pressure_drop_relative_error": float(abs((pressure_mean[2*n] - pressure_mean[8*n]) - exact["pressure_gradient_Pa_per_m"] * (xs[8*n] - xs[2*n])) / (exact["pressure_gradient_Pa_per_m"] * (xs[8*n] - xs[2*n]))),
        "bottom_WSS_Pa": actual_bottom, "top_WSS_Pa": actual_top,
        "bottom_WSS_relative_error": abs(actual_bottom - exact["wall_WSS_Pa"]) / exact["wall_WSS_Pa"],
        "top_WSS_relative_error": abs(actual_top - exact["wall_WSS_Pa"]) / exact["wall_WSS_Pa"],
        "mass_imbalance": float(abs(inlet - outlet) / mass_scale), "mass_imbalance_denominator": "0.5*(abs(inlet)+abs(outlet))",
        "inlet_mass_flux_kg_per_m_s": float(inlet), "outlet_mass_flux_kg_per_m_s": float(outlet),
        "maximum_Mach": status["maximum_Mach"], "maximum_density_range": status["maximum_relative_density_range"],
        "midchannel_constitutive_absolute_difference_Pa_s": float(abs(mu[middle] - reference.viscosity(gamma[middle])).max()),
        "whole_field_constitutive_absolute_difference_Pa_s": float(abs(mu - reference.viscosity(gamma)).max()),
        "timing": {key: status[key] for key in ("advance_synchronized_s", "first_step_s", "diagnostics_s", "final_output_s", "total_program_s", "MLUPS_advance")},
        "development_velocity_L2_difference_from_middle": {label: relative_l2(ux[ix], ux[middle]) for label, ix in (("one_third", round((nx-1)/3)), ("two_thirds", round(2*(nx-1)/3)))},
        "methods": "Middle-profile velocity vector L2 and mean/trapezoid; pressure least-squares gradient over x/L=[.2,.8]; WSS from numerical second-order wall gradient times stored local wall viscosity, averaged over that interior region. All fields are completed PostStream states. No reference WSS inserted into numerical columns.",
        "raw_files_sha256": before,
    }
    metrics["targets"] = {key: {"value": metrics[key], "strict_limit": limit, "passed": metrics[key] < limit} for key, limit in criteria["accuracy"].items()}
    metrics["all_accuracy_targets_passed"] = all(item["passed"] for item in metrics["targets"].values())
    write_csv(pd.concat(profiles, ignore_index=True), folder / "profile_comparison.csv")
    write_csv(wall, folder / "wall_shear_comparison.csv")
    write_csv(flux, folder / "mass_flux.csv")
    write_csv(pd.DataFrame({"x_m": xs, "mean_pressure_Pa": pressure_mean,
        "reference_pressure_Pa": expected["inlet_gauge_pressure_Pa"] - exact["pressure_gradient_Pa_per_m"] * xs,
        "fitted_pressure_Pa": slope * xs + intercept}), folder / "pressure_comparison.csv")
    if before != {str(path): sha(path) for path in paths}:
        raise RuntimeError("Postprocessing modified raw outputs")
    (folder / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n")
    saved = json.loads((folder / "metrics.json").read_text())
    assert saved["targets"] == metrics["targets"]
    return saved


def compare_metadata(cpu, gpu):
    """Compare physics and completed states, separating execution controls."""
    folders = [Path(cpu), Path(gpu)]
    configs = [json.loads((folder / "run_configuration.json").read_text()) for folder in folders]
    statuses = [json.loads((folder / "run_status.json").read_text()) for folder in folders]
    execution_controls = {"backend", "threads", "fixed_steps"}
    physical_keys = {
        "N", "nx", "ny", "H_m", "L_m", "rho_kg_m3", "pin_Pa", "pout_Pa",
        "mu_zero_Pa_s", "mu_inf_Pa_s", "lambda_s", "a", "n", "dx_m", "dt_s",
        "tau_zero", "tau_inf", "lambda_lattice", "rho_in_lattice", "rho_out_lattice",
        "initial_velocity_m_s", "body_force", "double_precision", "local_CY_boundary",
    }
    for label, config, status in zip(("cpu", "gpu"), configs, statuses):
        missing = physical_keys - config.keys()
        if missing:
            raise ValueError(f"{label} missing physical settings: {sorted(missing)}")
        steps = status.get("steps")
        if isinstance(steps, bool) or not isinstance(steps, int) or steps <= 0:
            raise ValueError(f"{label} invalid completed step count: {steps!r}")
        if not status.get("converged") or status.get("completed_states_checked") != steps + 1:
            raise ValueError(f"{label} did not converge with every completed state checked")
        if config.get("fixed_steps", 0) not in (0, steps):
            raise ValueError(f"{label} fixed_steps differs from completed steps")
        if not np.isclose(status["physical_time_s"], steps * config["dt_s"], rtol=0, atol=1e-12):
            raise ValueError(f"{label} final time differs from steps*dt")
        history = read_csv(folders[0 if label == "cpu" else 1] / "convergence_history.csv")
        if history.empty or history.step.iloc[-1] != steps or not np.isclose(history.time_s.iloc[-1], status["physical_time_s"], rtol=0, atol=1e-12):
            raise ValueError(f"{label} final convergence record differs from completed state")
    ac, bc = ({k: v for k, v in config.items() if k not in execution_controls} for config in configs)
    differences = {key: {"cpu": ac.get(key), "gpu": bc.get(key)}
                   for key in ac.keys() | bc.keys() if key not in ac or key not in bc or ac[key] != bc[key]}
    if differences:
        raise ValueError("Physical/numerical configuration mismatch: " + json.dumps(differences, sort_keys=True))
    if statuses[0]["steps"] != statuses[1]["steps"] or statuses[0]["physical_time_s"] != statuses[1]["physical_time_s"]:
        raise ValueError("CPU/GPU completed step count or final physical time differs")
    return {"passed": True, "physical_and_numerical_settings": ac,
            "completed_steps": statuses[0]["steps"], "final_time_s": statuses[0]["physical_time_s"],
            "execution_controls": {label: {key: config.get(key) for key in sorted(execution_controls)}
                                   for label, config in zip(("cpu", "gpu"), configs)},
            "interpretation": "fixed_steps is a requested stopping control; actual completed steps and final time are compared separately. Backend/thread settings are execution metadata."}


def compare_backends(cpu, gpu, criteria):
    a, b = (read_csv(Path(folder) / "raw_field.csv").sort_values(["ix", "iy"]).reset_index(drop=True) for folder in (cpu, gpu))
    np.testing.assert_array_equal(a[["ix", "iy", "material"]], b[["ix", "iy", "material"]])
    np.testing.assert_array_equal(a[["x_m", "y_m"]], b[["x_m", "y_m"]])
    metadata = compare_metadata(cpu, gpu)
    ac = json.loads((Path(cpu) / "run_configuration.json").read_text())
    ast, bst = (json.loads((Path(folder) / "run_status.json").read_text()) for folder in (cpu, gpu))
    assert ast["steps"] == bst["steps"] and ast["physical_time_s"] == bst["physical_time_s"]
    assert ast["converged"] and bst["converged"]
    velocity = a[["ux_m_per_s", "uy_m_per_s"]].to_numpy()
    delta = velocity - b[["ux_m_per_s", "uy_m_per_s"]].to_numpy()
    if np.linalg.norm(velocity) <= 1e-15:
        raise RuntimeError("Zero velocity cannot establish CPU/GPU agreement")
    values = {"velocity_relative_L2": float(np.linalg.norm(delta) / np.linalg.norm(velocity)), "velocity_max_absolute_m_s": float(abs(delta).max())}
    for metric, column in (("density_max_absolute_lattice", "rho_lattice"), ("pressure_max_absolute_Pa", "gauge_pressure_Pa"),
                           ("viscosity_max_absolute_Pa_s", "dynamic_viscosity_Pa_s"), ("omega_max_absolute", "omega"), ("shear_rate_max_absolute_s_1", "shear_rate_stress_per_s")):
        values[metric] = float(abs(a[column] - b[column]).max())
    # Check all existing criteria, including numerical wall stresses and bulk
    # quantities; no tolerances are changed and no configured check is skipped.
    n, nx, ny = ac["N"], ac["nx"], ac["ny"]
    dx, H = ac["dx_m"], ac["H_m"]
    derived = []
    for frame in (a, b):
        ux, mu, pressure = (frame[key].to_numpy().reshape(nx, ny) for key in
                            ("ux_m_per_s", "dynamic_viscosity_Pa_s", "gauge_pressure_Pa"))
        walls = []
        for side in (0, 1):
            j, sign = (0, 1) if side == 0 else (ny - 1, -1)
            grad = (-3 * ux[:, j] + 4 * ux[:, j + sign] - ux[:, j + 2 * sign]) / (2 * dx)
            walls.append(mu[2*n:8*n+1, j] * abs(grad[2*n:8*n+1]))
        mean = np.trapezoid(ux[(nx - 1)//2], np.arange(ny) * dx) / H
        gradient = -np.polyfit(np.arange(2*n, 8*n+1) * dx, pressure[2*n:8*n+1, 1:-1].mean(axis=1), 1)[0]
        derived.append((walls, mean, gradient))
    extra = {
        "bottom_WSS_max_absolute_Pa": float(abs(derived[0][0][0] - derived[1][0][0]).max()),
        "top_WSS_max_absolute_Pa": float(abs(derived[0][0][1] - derived[1][0][1]).max()),
        "mean_velocity_absolute_m_s": float(abs(derived[0][1] - derived[1][1])),
        "pressure_gradient_absolute_Pa_per_m": float(abs(derived[0][2] - derived[1][2])),
    }
    values.update({key: value for key, value in extra.items() if key in criteria["CPU_GPU_agreement"]})
    if set(values) != set(criteria["CPU_GPU_agreement"]):
        raise ValueError("Missing or unknown predeclared CPU/GPU agreement criteria")
    comparisons = {key: {"value": value, "limit": criteria["CPU_GPU_agreement"][key], "passed": value <= criteria["CPU_GPU_agreement"][key]} for key, value in values.items()}
    timings = {"CPU_advance_s": ast["advance_synchronized_s"], "GPU_advance_s": bst["advance_synchronized_s"],
               "CPU_over_GPU_advance_time_ratio": ast["advance_synchronized_s"] / bst["advance_synchronized_s"],
               "matched_steps": ast["steps"], "matched_physical_time_s": ast["physical_time_s"],
               "metadata_comparison": metadata,
               "interpretation": "Measured N50 CPU8 scalar/OpenMP versus GPU_CUDA advancement, with per-step completion synchronization. Compilation, setup, diagnostics and file output excluded. This is not a dataset-scale speedup claim."}
    return comparisons, timings
