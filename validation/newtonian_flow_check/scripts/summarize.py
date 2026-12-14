"""Summarize the three saved, independently postprocessed simulation cases."""
import json
import numpy as np
import pandas as pd
from analytical_reference import ROOT, CONFIG, values


def main():
    cases = [json.loads((ROOT / f"results/N{n}/metrics.json").read_text())
             for n in CONFIG["resolutions"]]
    summaries = []
    for m in cases:
        row = {k: v for k, v in m.items() if isinstance(v, (int, float, str, bool))}
        row.update({f"target_{k}": v for k, v in m["targets"].items()})
        for name, station in m["development_profiles"].items():
            row[f"{name}_x_m"] = station["actual_x_m"]
            row[f"{name}_relative_L2_difference_from_middle"] = station["relative_L2_difference_from_midchannel"]
        summaries.append(row)
    path = ROOT / "results/grid_convergence_summary.csv"
    pd.DataFrame(summaries).to_csv(path, index=False, float_format="%.17g")
    saved = pd.read_csv(path, float_precision="round_trip")
    assert list(saved.N) == CONFIG["resolutions"]
    for key in ("relative_L2_velocity_error", "relative_interior_pressure_gradient_error",
                "relative_bottom_WSS_error", "relative_top_WSS_error", "relative_mass_imbalance"):
        np.testing.assert_allclose(saved[key], [m[key] for m in cases], rtol=1e-15, atol=0)
    exact = values()
    fine = cases[-1]
    passed = bool(all(m["converged"] and m["development_within_one_percent"] for m in cases)
                  and fine["all_accuracy_targets_passed"]
                  and all(m["maximum_monitored_Mach"] < .05 for m in cases))
    lines = [
        "NEWTONIAN STRAIGHT-CHANNEL FLOW VERIFICATION",
        "===========================================", "",
        "Reference: Deville, M. O. (2022), Exact Solutions of the Navier–Stokes Equations,",
        "An Introduction to the Mechanics of Incompressible Fluids, section 3.1.2.",
        "https://doi.org/10.1007/978-3-031-04683-4_3", "",
        "Analytical plane-Poiseuille reference (SI):",
        "  L=0.030 m; H=0.003 m; rho=1060 kg/m^3; mu=0.0035 Pa s.",
        "  nu=mu/rho; inlet gauge pressure=1.4 Pa; outlet gauge pressure=0 Pa.",
        "  G=(p_in-p_out)/L; u(y)=G*y*(H-y)/(2*mu).",
        "  U_mean=G*H^2/(12*mu); U_max=G*H^2/(8*mu); |tau_w|=G*H/2.",
        "  p(x)=p_in-G*x.",
        *[f"  {k}: {v:.15g}" for k, v in exact.items()], "",
        "Geometry and numerical method:",
        "  OpenLB 1.9r0; BGK D2Q9, double precision; CPU_SIMD AVX2 + OpenMP (8 threads).",
        "  Zero initial velocity. No forcing. No analytical interior velocity initialization.",
        "  Actual pressure boundaries at x=0 and x=L (InterpolatedPressure).",
        "  Stationary on-node no-slip walls at y=0 and y=H (InterpolatedVelocity).",
        "  Corner nodes remain no-slip. Effective wall spacing is H on every grid.",
        "  dx=H/N; dt=0.005/N; tau=0.5+3*nu*dt/dx^2.",
        "  rho_lat=1+3*p_gauge/[rho_phys*(dx/dt)^2]; p_gauge=(rho_lat-1)*pressure_scale/3.",
        "  Pressures are cross-section averages over non-wall numerical nodes.",
        "  Pressure-gradient regression uses actual x in [0.006,0.024] m; no fitted geometry.",
        "  Numerical WSS uses the second-order one-sided derivative",
        "  mu*abs((-3*u_wall+4*u_1-u_2)/(2*dx)), averaged over x/L in [0.2,0.8].",
        "  Mass flux is the trapezoidal integral of numerical rho_phys*u_x, per unit depth.", "",
        "Convergence:",
        "  Relative L2 velocity-field change over exactly 0.1 s must be <1e-8 for five",
        "  consecutive checks. Norm denominator is the current whole-field velocity norm.",
        "  Maximum physical simulation time: 20 s; reaching it is a convergence failure.",
        "  All comparisons were created from raw OpenLB outputs and reopened before errors.",
        "  Velocity pointwise differences are normalized by analytical U_max, never wall velocity.",
    ]
    for m in cases:
        n = m["N"]
        history = pd.read_csv(ROOT / f"results/N{n}/convergence_history.csv")
        lines.extend([
            "", f"N{n}", "-" * len(f"N{n}"),
            f"Nodes: {m['nx']} x {m['ny']} = {m['nx']*m['ny']}; wall intervals: {n}.",
            f"dx={m['dx_m']:.17g} m; dt={m['dt_s']:.17g} s; tau={m['tau']:.17g}.",
            f"Converged: {m['converged']}; time={m['physical_time_s']:.12g} s; steps={m['steps']}.",
            f"Execution wall time: {m['wall_clock_s']:.3f} s.",
            "Last five relative velocity changes: " + ", ".join(f"{x:.9e}" for x in history.relative_L2_velocity_change.iloc[-5:]),
            f"Computed midchannel U_mean: {m['numerical_Umean_m_per_s']:.12g} m/s (analytical 0.010).",
            f"Computed midchannel U_max: {m['numerical_Umax_m_per_s']:.12g} m/s (analytical 0.015).",
            f"Relative L2 velocity error: {m['relative_L2_velocity_error']:.12g} ({100*m['relative_L2_velocity_error']:.9g}%).",
            f"Maximum absolute velocity error / analytical U_max: {m['max_abs_velocity_error_over_analytical_Umax']:.12g} ({100*m['max_abs_velocity_error_over_analytical_Umax']:.9g}%).",
            f"Computed interior pressure-gradient magnitude: {m['interior_pressure_gradient_Pa_per_m']:.12g} Pa/m.",
            f"Relative pressure-gradient error: {m['relative_interior_pressure_gradient_error']:.12g} ({100*m['relative_interior_pressure_gradient_error']:.9g}%).",
            f"Interior pressure-profile relative L2 error: {m['interior_pressure_profile_relative_L2_error']:.12g}.",
            f"Computed bottom WSS: {m['bottom_WSS_Pa']:.12g} Pa; relative error {100*m['relative_bottom_WSS_error']:.9g}%.",
            f"Computed top WSS: {m['top_WSS_Pa']:.12g} Pa; relative error {100*m['relative_top_WSS_error']:.9g}%.",
            f"Inlet mass flux: {m['inlet_mass_flow_kg_per_m_s']:.12g} kg/(m s).",
            f"Outlet mass flux: {m['outlet_mass_flow_kg_per_m_s']:.12g} kg/(m s).",
            f"Relative mass imbalance: {m['relative_mass_imbalance']:.12g} ({100*m['relative_mass_imbalance']:.9g}%).",
            f"Maximum monitored Mach number: {m['maximum_monitored_Mach']:.12g} (<0.05).",
            f"Final numerical density range: [{m['density_min_kg_per_m3']:.12g}, {m['density_max_kg_per_m3']:.12g}] kg/m^3.",
            f"Final density excursion / reference density: {100*m['density_range_relative_to_reference']:.9g}%.",
            f"Monitored transient lattice-density extrema: [{history.rho_lattice_min.min():.12g}, {history.rho_lattice_max.max():.12g}].",
            f"Maximum transverse speed / analytical U_max: {m['maximum_transverse_velocity_over_Umax']:.12g}.",
        ])
        for name, station in m["development_profiles"].items():
            lines.append(f"Additional profile {name}: actual x={station['actual_x_m']:.12g} m; "
                         f"L2 difference from middle={100*station['relative_L2_difference_from_midchannel']:.9g}%; "
                         f"L2 error against analytical={100*station['relative_L2_error_against_analytical']:.9g}%.")
        lines.append("Developed-profile check (difference from middle <1%): " +
                     ("PASS" if m["development_within_one_percent"] else "FAIL"))

    target_rows = [
        ("Relative L2 velocity", fine["relative_L2_velocity_error"], .01),
        ("Interior pressure gradient", fine["relative_interior_pressure_gradient_error"], .01),
        ("Bottom WSS", fine["relative_bottom_WSS_error"], .03),
        ("Top WSS", fine["relative_top_WSS_error"], .03),
        ("Inlet/outlet mass imbalance", fine["relative_mass_imbalance"], .001),
    ]
    lines.extend(["", "FINEST-GRID PROJECT ACCURACY TARGETS", "===================================",
                  "These are project targets, not clinical thresholds.",
                  f"{'Quantity':<30} {'Measured (%)':>16} {'Target (%)':>13} {'Status':>8}"])
    for name, error, target in target_rows:
        lines.append(f"{name:<30} {100*error:16.9g} {'<'+format(100*target,'.5g'):>13} {'PASS' if error < target else 'FAIL':>8}")
        if error >= target:
            lines.append(f"FAILED TARGET: {name} is {100*error:.12g}%, which is not below {100*target:g}%. "
                         "The measured numerical result is retained; verification is not complete.")
    lines.extend(["", "GRID-REFINEMENT FINDINGS", "======================="])
    trends = {}
    for key, name in (
        ("relative_L2_velocity_error", "Velocity L2"),
        ("relative_interior_pressure_gradient_error", "Interior pressure gradient"),
        ("relative_bottom_WSS_error", "Bottom WSS"),
        ("relative_top_WSS_error", "Top WSS"),
        ("relative_mass_imbalance", "Mass imbalance"),
    ):
        errors = [m[key] for m in cases]
        decreases = bool(all(b < a for a, b in zip(errors, errors[1:])))
        trends[key] = {"strictly_decreases": decreases, "errors": errors}
        lines.append(f"{name} (%), N50 -> N100 -> N200: " +
                     " -> ".join(f"{100*e:.10g}" for e in errors) +
                     f". Strictly decreases: {'YES' if decreases else 'NO'}.")
    lines.extend([
        "No convergence order is imposed or inferred from these three runs.",
        "Acoustic scaling holds Mach number and pressure-induced density excursion nearly fixed",
        "while tau varies with N. Standard BGK is weakly compressible with constant kinematic",
        "viscosity; the residual velocity error is consistent with a compressibility/boundary",
        "error floor. A separate Mach-number study would be needed to isolate that floor.",
        "The imposed 1.4 Pa pressure drop is an input condition. Agreement with it alone",
        "is not pressure verification; the independently computed interior gradient and",
        "pressure profile were compared with the analytical solution.", "",
        "Overall project verification: " + ("PASS" if passed else "FAIL / INCOMPLETE"),
        "Scope: Newtonian channel flow only. Carreau–Yasuda flow and stenosis are separate tasks.",
    ])
    text_path = ROOT / "figures/flow_verification_comparison.txt"
    text = "\n".join(lines)+"\n"
    text_path.write_text(text)
    assert text_path.read_text() == text
    report = {"all_required_runs_converged": all(m["converged"] for m in cases),
              "finest_grid_accuracy_targets_passed": fine["all_accuracy_targets_passed"],
              "overall_project_verification_passed": passed, "grid_refinement": trends,
              "finest_grid_targets": fine["targets"], "finest_grid_N": fine["N"]}
    (ROOT / "results/verification_status.json").write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps(report, indent=2))
    print(f"Saved {path}\nSaved {text_path}")
    return 0 if passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
