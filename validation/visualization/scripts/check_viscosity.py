"""Print saved-field consistency diagnostics only; do not modify any data."""
import json
import sys

import numpy as np
import pandas as pd

from field_io import CASES, VALIDATION, read_metadata


def main():
    directory = CASES["Carreau–Yasuda"]
    config, _ = read_metadata(directory)
    physical = json.loads((directory.parents[1]/"config/benchmark.json").read_text())
    required = ["shear_rate_stress_per_s", "dynamic_viscosity_Pa_s", "omega", "x_m", "y_m"]
    table = pd.read_csv(directory/"raw_field.csv", converters={column: float for column in required})
    if not np.isfinite(table[required].to_numpy()).all() or (table.shear_rate_stress_per_s < 0).any():
        raise ValueError("Invalid saved viscosity/shear-rate field")
    g = table.shear_rate_stress_per_s.to_numpy()
    mu = table.dynamic_viscosity_Pa_s.to_numpy()
    muinf, mu0, lam, a, n = [physical[k] for k in ("mu_inf_Pa_s", "mu_0_Pa_s", "lambda_s", "a", "n")]
    expected = muinf+(mu0-muinf)*(1+(lam*g)**a)**((n-1)/a)
    difference = np.abs(mu-expected)
    reconstructed = (1/table.omega.to_numpy()-.5)/3 * physical["density_kg_per_m3"] * config["dx_m"]**2/config["dt_s"]
    np.testing.assert_allclose(reconstructed, mu, rtol=1e-13, atol=1e-15)
    print("\nSaved viscosity versus the exact Carreau–Yasuda law at SAVED shear rate:")
    print(f"Parameters: mu0={mu0:g}, mu_inf={muinf:g} Pa·s; lambda={lam:g} s; a={a:g}; n={n:g}.")
    xs = np.sort(table.x_m.unique())
    regions = [("Full field", np.ones(len(table), dtype=bool)),
               ("Inlet plane", table.x_m==xs[0]), ("First interior column", table.x_m==xs[1]),
               ("Last interior column", table.x_m==xs[-2]), ("Outlet plane", table.x_m==xs[-1]),
               ("Middle cross-section", table.x_m==xs[len(xs)//2])]
    for label, mask in regions:
        indices = np.flatnonzero(np.asarray(mask))
        index = indices[np.argmax(difference[indices])]
        row = table.iloc[index]
        print(f"  {label}: max |mu_saved-mu_law|={difference[index]:.12e} Pa·s "
              f"at (x,y)=({row.x_m*1000:.9g}, {row.y_m*1000:.9g}) mm, material={int(row.material)}")
        print(f"    mu_saved={mu[index]:.12g}, mu_law={expected[index]:.12g} Pa·s; "
              f"g_saved={g[index]:.12g} s^-1; relative difference={100*difference[index]/expected[index]:.9g}%")
    print(f"  Exported mu agrees with conversion of stored OMEGA: max difference={np.max(abs(mu-reconstructed)):.6e} Pa·s.")

    source_dir = VALIDATION/"carreau_yasuda_flow_check/src"
    olb = VALIDATION.parents[1]/"software/olb-1.9r0"
    exporter = (source_dir/"channel_flow.cpp").read_text()
    boundary = (source_dir/"cy_boundary.h").read_text()
    collision = (olb/"src/dynamics/nonNewtonianBGKdynamics.h").read_text()
    timestep = (olb/"src/core/superLattice.hh").read_text()
    confirmed = ("const V oldOmega = cell.template getField<descriptors::OMEGA>();" in collision
                 and "cell.template setField<descriptors::OMEGA>(newOmega)" in collision
                 and "return CollisionO().apply(cell, parameters)" in collision
                 and "lattice.collideAndStream();" in exporter and "const auto field=snapshot();" in exporter
                 and "lbm<D>::computePiNeqNormSqr(cell)" in exporter
                 and "_block[iC]->stream();" in timestep and "executePostProcessors(PostStream())" in timestep
                 and "cell.template setField<descriptors::OMEGA>(omega)" in boundary)
    print("\nOpenLB update-stage check:")
    print(f"  Exporter: {source_dir/'channel_flow.cpp'}")
    print(f"  Collision: {olb/'src/dynamics/nonNewtonianBGKdynamics.h'}")
    print(f"  Boundary reconstruction: {source_dir/'cy_boundary.h'}")
    if confirmed:
        print("  Confirmed: bulk OMEGA is updated from pre-collision stress and previous OMEGA, before collision/streaming.")
        print("  The final exporter converts that stored OMEGA to mu, but recomputes shear from post-stream populations.")
        print("  Boundary processors separately recompute OMEGA from numerical velocity gradients after streaming.")
        print("  Thus exported mu and stress-based shear are not guaranteed to be a synchronized constitutive pair.")
    else:
        print("  Source patterns changed; update-stage explanation could not be confirmed from installed files.")
    print("  Stage consistency globally: NOT established. The large near-end residual remains UNRESOLVED.")
    print("  Update-stage differences alone do not prove the cause or size of this residual.")
    print("  Velocity-only convergence and the small middle-section residual do not establish full-field viscosity/stress convergence.")
    print("  Synchronized stage-specific shear/viscosity diagnostics would be needed for a conclusive explanation;")
    print("  none are generated here. Saved values and previous verification results are unchanged.\n")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, AssertionError) as exc:
        print(f"ERROR: viscosity diagnostic: {exc}", file=sys.stderr)
        raise SystemExit(1)
