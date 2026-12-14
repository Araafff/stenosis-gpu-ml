"""Report saved comparisons honestly, including any failed target or trend."""
import json
import numpy as np
import pandas as pd
from reference import ROOT, CONFIG, scalar_values
from io_utils import read_csv

ERRORS = [
    ("velocity_relative_L2_error", "Velocity relative L2"),
    ("mean_velocity_relative_error", "Mean velocity"),
    ("shear_rate_relative_L2_error", "Shear rate relative L2"),
    ("viscosity_relative_L2_error", "Viscosity relative L2"),
    ("pressure_gradient_relative_error", "Interior pressure gradient"),
    ("bottom_WSS_relative_error", "Bottom WSS"),
    ("top_WSS_relative_error", "Top WSS"),
    ("mass_imbalance", "Inlet/outlet mass imbalance"),
]


def main():
    cases = [json.loads((ROOT / f"results/N{n}/metrics.json").read_text())
             for n in CONFIG["resolutions"]]
    rows = []
    for case in cases:
        row = {k:v for k,v in case.items() if isinstance(v, (int, float, bool)) or k == "backend"}
        row.update({f"target_{k}":v for k,v in case["targets"].items()})
        rows.append(row)
    summary = ROOT / "results/grid_convergence_summary.csv"
    pd.DataFrame(rows).to_csv(summary, index=False, float_format="%.17g")
    saved = read_csv(summary)
    assert saved.N.tolist() == CONFIG["resolutions"]
    for key, _ in ERRORS:
        np.testing.assert_allclose(saved[key], [case[key] for case in cases], rtol=1e-15, atol=0)
    exact = json.loads((ROOT / "results/reference_values.json").read_text())
    reference_accuracy = json.loads((ROOT / "results/reference_accuracy.json").read_text())
    fine = cases[-1]
    all_converged = all(c["converged"] for c in cases)
    passed = bool(all_converged and reference_accuracy["status"] == "PASS"
                  and fine["all_accuracy_targets_passed"]
                  and all(c["maximum_monitored_Mach"] < .05 for c in cases))
    text = [
        "CARREAU–YASUDA STRAIGHT-CHANNEL FLOW VERIFICATION",
        "================================================", "",
        "Constitutive source: Liu et al. (2021), Frontiers in Physiology 12:718540.",
        "https://doi.org/10.3389/fphys.2021.718540", "",
        "CASE AND PHYSICAL UNITS",
        "L=0.030 m; H=0.003 m; rho_ref=1060 kg/m^3; inlet/outlet gauge pressures=1.4/0 Pa.",
        "Stationary no-slip walls y=0,H; pressure planes x=0,L; zero initial velocity.",
        "No body force, imposed interior velocity, fitted wall shift, or viscosity clipping.",
        "mu(g)=mu_inf+(mu_0-mu_inf)*(1+(lambda*g)^a)^((n-1)/a).",
        "mu_0=0.16 Pa s; mu_inf=0.0035 Pa s; lambda=8.2 s; a=0.64; n=0.2128.", "",
        "INDEPENDENT ONE-DIMENSIONAL REFERENCE",
        "h=H/2; G=(p_in-p_out)/L. Solve mu(g)*g=G*r, g(0)=0, for r in [0,h].",
        "u(r)=integral_r^h g(s) ds; Umean=(1/h)*integral_0^h u(r) dr; |tau_wall|=G*h.",
        "Independent brentq root finding and adaptive quadrature read no OpenLB outputs.",
        *[f"{key}: {value:.15g}" for key,value in exact.items()],
        f"Reference tolerance-tightening status: {reference_accuracy['status']}.",
        f"Maximum reference velocity change on tightening: {reference_accuracy['max_velocity_change_on_tolerance_tightening_m_per_s']:.12e} m/s.",
        f"Newtonian-limit maximum absolute velocity error: {reference_accuracy['Newtonian_limit_max_absolute_error_m_per_s']:.12e} m/s.",
        "Given approximate reference values were used only as checks, never as numerical outputs.", "",
        "NUMERICAL METHOD AND CONVERSIONS",
        "OpenLB 1.9r0: installed CarreauYasudaBGKdynamics, D2Q9<OMEGA>, double precision.",
        "Existing CPU_SIMD AVX2 blocks with OpenMP; installed CY uses scalar collision fallback.",
        "Local viscosity is updated from the computed non-equilibrium stress, using installed CY functions.",
        "Both pressure and no-slip boundary momenta use installed OpenLB APIs with external local-CY",
        "finite-difference reconstruction; the stock shared-OMEGA reconstruction is not used.",
        "nu_lat=(mu/rho_ref)*dt/dx^2; lambda_lat=lambda/dt; g_lat=g_phys*dt; omega=1/(0.5+3*nu_lat).",
        "Numerical dynamic viscosity is reconstructed from the actual local cell omega.",
        "The full physical viscosity range is retained; no upper-tau or viscosity clipping is applied.",
        "Pressure conversion: rho_lat=1+3*p_gauge/[rho_ref*(dx/dt)^2].",
        "Numerical WSS is actual local wall viscosity times the second-order one-sided numerical",
        "wall gradient (-3*u_wall+4*u_1-u_2)/(2*dx), averaged over x/L in [0.2,0.8].",
        "Mass/volume fluxes are per unit depth, with trapezoidal cross-channel integration.",
        "Pressure-gradient fitting uses computed cross-section averages in x/L in [0.2,0.8].", "",
        "CONVERGENCE AND ERROR DEFINITIONS",
        "Relative whole-field velocity change must be <1e-8 for five consecutive 0.1-s checks.",
        f"Maximum physical runtime is {CONFIG['maximum_time_s']:g} s. Reaching it is nonconvergence.",
        "CSV and single-sheet numeric Excel comparison files are reopened before computing errors.",
        "Velocity and shear-rate L2 errors use norms of the entire nonzero reference profile.",
        "Pointwise velocity differences use reference Umax; shear differences use reference wall shear.",
        "Viscosity percentage differences divide by its positive reference value. No wall-velocity",
        "or centerline-shear zero denominator is used. Mass imbalance divides by mean absolute inlet/outlet flux.",
    ]
    for c in cases:
        text.extend([
            "", f"N{c['N']}", "-"*len(f"N{c['N']}"),
            f"Nodes: {c['nx']} x {c['ny']}; dx={c['dx_m']:.17g} m; dt={c['dt_s']:.17g} s.",
            f"Full-law tau range: [{c['tau_infinity']:.12g}, {c['tau_zero']:.12g}].",
            f"Backend: {c['backend']}; OpenMP threads={c['threads']}.",
            f"Converged: {c['converged']}; time={c['physical_time_s']:.12g} s; steps={c['steps']}; wall time={c['wall_clock_s']:.3f} s.",
            f"Numerical Umax={c['numerical_Umax_m_per_s']:.12g} m/s; reference={exact['U_max_m_per_s']:.12g} m/s.",
            f"Numerical Umean={c['numerical_Umean_m_per_s']:.12g} m/s; reference={exact['U_mean_m_per_s']:.12g} m/s.",
            f"Numerical volume flux={c['numerical_volume_flux_m2_per_s']:.12g} m2/s; reference={exact['volume_flux_m2_per_s']:.12g} m2/s.",
            f"Maximum velocity difference / reference Umax: {100*c['velocity_max_error_over_reference_Umax']:.10g}%.",
            *[f"{name}: {100*c[key]:.10g}%." for key,name in ERRORS],
            f"Finite-difference velocity-gradient shear-rate L2 error: {100*c['finite_difference_shear_rate_relative_L2_error']:.10g}%.",
            f"Numerical interior pressure gradient={c['numerical_interior_pressure_gradient_Pa_per_m']:.12g} Pa/m; reference={G_text(exact)} Pa/m.",
            f"Numerical bottom/top WSS={c['bottom_WSS_Pa']:.12g}/{c['top_WSS_Pa']:.12g} Pa; reference={exact['wall_WSS_Pa']:.12g} Pa.",
            f"Inlet/outlet mass flux={c['inlet_mass_flux_kg_per_m_s']:.12g}/{c['outlet_mass_flux_kg_per_m_s']:.12g} kg/(m s).",
            f"Maximum monitored Mach={c['maximum_monitored_Mach']:.12g}; required <0.05.",
            f"Final density range=[{c['density_min_kg_per_m3']:.12g},{c['density_max_kg_per_m3']:.12g}] kg/m3.",
            f"Actual dynamic viscosity range=[{c['viscosity_min_Pa_s']:.12g},{c['viscosity_max_Pa_s']:.12g}] Pa s.",
            f"Midchannel centerline shear (stress/velocity gradient)={c['centerline_stress_shear_rate_per_s']:.12g}/{c['centerline_velocity_gradient_shear_rate_per_s']:.12g} s^-1; reference is zero.",
            f"Midchannel centerline viscosity={c['centerline_dynamic_viscosity_Pa_s']:.12g} Pa s; zero-shear reference is 0.16 Pa s.",
            f"Maximum midchannel constitutive closure residual={c['midchannel_max_constitutive_closure_absolute_difference_Pa_s']:.12e} Pa s.",
        ])
        for station, d in c["development_profiles"].items():
            text.append(f"Profile {station}: actual x={d['actual_x_m']:.12g} m; velocity L2 difference from middle="
                        f"{100*d['relative_L2_velocity_difference_from_middle']:.10g}%; reference L2 error="
                        f"{100*d['relative_L2_velocity_error_against_reference']:.10g}%.")
    thresholds = [("velocity_relative_L2_error", "Velocity relative L2", .01),
                  ("mean_velocity_relative_error", "Mean velocity", .01),
                  ("pressure_gradient_relative_error", "Interior pressure gradient", .01),
                  ("bottom_WSS_relative_error", "Bottom WSS", .03),
                  ("top_WSS_relative_error", "Top WSS", .03),
                  ("mass_imbalance", "Mass imbalance", .001)]
    text.extend(["", "FINEST-GRID TARGET DECISIONS", "===========================",
                 f"{'Quantity':<31} {'Measured (%)':>16} {'Target (%)':>12} {'Decision':>10}"])
    for key, name, limit in thresholds:
        result = fine[key] < limit
        text.append(f"{name:<31} {100*fine[key]:16.10g} {'<'+format(100*limit,'.5g'):>12} {'PASS' if result else 'FAIL':>10}")
        if not result:
            text.append(f"FAILED TARGET: {name} is {100*fine[key]:.12g}%, not below {100*limit:g}%. Numerical data are retained; this prevents a successful verification claim.")
    trends = {}
    text.extend(["", "GRID-REFINEMENT FINDINGS", "======================="])
    for key, name in ERRORS:
        error = [c[key] for c in cases]
        decreases = all(b < a for a,b in zip(error,error[1:]))
        trends[key] = {"errors": error, "strictly_decreases": decreases}
        text.append(f"{name} (%), N50 -> N100 -> N200: " + " -> ".join(f"{100*v:.10g}" for v in error)
                    + f". Strictly decreases: {'YES' if decreases else 'NO'}.")
    text.extend([
        "No convergence order is assumed or forced. Finite Mach, nonuniform weakly compressible",
        "density, boundary discretization, and changing relaxation ranges can affect refinement trends.",
        "The numerical stress-based shear is the full 2D strain invariant; the independent 1D",
        "reference has zero shear at the center. Small numerical streamwise/normal gradients can",
        "produce nonzero centerline shear. With a=0.64 the viscosity is sensitive near zero shear,",
        "so a centerline viscosity below 0.16 Pa s need not indicate clipping; the local constitutive",
        "closure and numerical velocity-gradient diagnostic are also reported.",
        "Matching WSS alone is insufficient: its continuum value is fixed by pressure gradient and",
        "channel height. Velocity, mean flow, shear/viscosity profiles, interior pressure and mass",
        "balance are independently examined. The imposed pressure drop alone is not verification.", "",
        "Overall required-target verification: " + ("PASS" if passed else "FAIL / INCOMPLETE"),
        "Scope is the Carreau–Yasuda straight channel only. No stenosis simulation was performed.",
    ])
    report = ROOT / "figures/flow_verification_comparison.txt"
    report.write_text("\n".join(text)+"\n")
    assert report.read_text().endswith("No stenosis simulation was performed.\n")
    result = {"all_runs_converged": all_converged, "reference_accuracy_passed": reference_accuracy["status"] == "PASS",
              "finest_grid_targets": fine["targets"], "overall_required_target_verification_passed": passed,
              "grid_refinement": trends}
    (ROOT / "results/verification_status.json").write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps(result, indent=2))
    print(f"Saved {summary}\nSaved {report}")
    return 0 if passed else 2


def G_text(exact):
    return format(exact["pressure_gradient_Pa_per_m"], ".12g")


if __name__ == "__main__":
    raise SystemExit(main())
