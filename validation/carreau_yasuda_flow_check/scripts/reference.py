"""Independent 1D root finding and quadrature; never reads OpenLB outputs."""
import json
from functools import lru_cache
from pathlib import Path
import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq

ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "config/benchmark.json").read_text())
L, H = CONFIG["L_m"], CONFIG["H_m"]
RHO = CONFIG["density_kg_per_m3"]
PIN, POUT = CONFIG["inlet_gauge_pressure_Pa"], CONFIG["outlet_gauge_pressure_Pa"]
G, h = (PIN-POUT)/L, H/2
MU0, MUINF = CONFIG["mu_0_Pa_s"], CONFIG["mu_inf_Pa_s"]
LAMBDA, A, NEXP = CONFIG["lambda_s"], CONFIG["a"], CONFIG["n"]


def viscosity(g, mu0=MU0, muinf=MUINF):
    return muinf+(mu0-muinf)*(1+(LAMBDA*np.asarray(g))**A)**((NEXP-1)/A)


def gamma(r, tight=True, mu0=MU0, muinf=MUINF):
    if r == 0:
        return 0.0
    stress = G*abs(float(r))
    return brentq(lambda g: float(viscosity(g, mu0, muinf))*g-stress,
                  0, stress/muinf*(1+1e-12),
                  xtol=1e-14 if tight else 1e-10,
                  rtol=1e-14 if tight else 1e-10)


@lru_cache(maxsize=8192)
def velocity_at_r(r, tight=True, mu0=MU0, muinf=MUINF):
    return quad(lambda s: gamma(s, tight, mu0, muinf), abs(r), h,
                epsabs=2e-15 if tight else 1e-11,
                epsrel=2e-12 if tight else 1e-8, limit=200)[0]


def reference_at_y(y):
    y = np.asarray(y, dtype=float)
    r = np.abs(y-h)
    g = np.array([gamma(float(v)) for v in r])
    u = np.array([velocity_at_r(min(float(v), h)) for v in r])
    return u, g, viscosity(g)


def scalar_values(tight=True):
    # Fubini's theorem: integral_0^h u(r) dr = integral_0^h s*g(s) ds.
    mean = quad(lambda s: s*gamma(s, tight), 0, h,
                epsabs=1e-18 if tight else 1e-14,
                epsrel=2e-12 if tight else 1e-8, limit=200)[0]/h
    return {"U_max_m_per_s": velocity_at_r(0.0, tight),
            "U_mean_m_per_s": mean, "wall_shear_rate_per_s": gamma(h, tight),
            "wall_viscosity_Pa_s": float(viscosity(gamma(h, tight))),
            "wall_WSS_Pa": G*h, "pressure_gradient_Pa_per_m": G,
            "volume_flux_m2_per_s": mean*H,
            "mass_flux_kg_per_m_s": RHO*mean*H}


def main():
    normal, tightened = scalar_values(False), scalar_values(True)
    for name in tightened:
        np.testing.assert_allclose(normal[name], tightened[name], rtol=2e-9, atol=2e-12)
    coordinates = np.linspace(0, H, 101)
    loose_u = np.array([velocity_at_r(float(abs(y-h)), False) for y in coordinates])
    tight_u, tight_g, tight_mu = reference_at_y(coordinates)
    assert np.max(np.abs(loose_u-tight_u)) < 2e-11
    for r in np.linspace(0, h, 201):
        g = gamma(float(r))
        assert abs(float(viscosity(g))*g-G*r) < 2e-13
    # A different integration nesting checks the mean independently.
    nested_mean = quad(lambda r: velocity_at_r(float(r)), 0, h,
                       epsabs=1e-15, epsrel=1e-10, limit=100)[0]/h
    np.testing.assert_allclose(nested_mean, tightened["U_mean_m_per_s"], rtol=1e-10, atol=1e-13)
    newtonian_errors = []
    for r in np.linspace(0, h, 21):
        numerical = velocity_at_r(float(r), True, MUINF, MUINF)
        analytical = G*(h*h-r*r)/(2*MUINF)
        newtonian_errors.append(abs(numerical-analytical))
    assert max(newtonian_errors) < 1e-13
    # Given approximate checks are never inserted into the reference or simulation.
    assert abs(tightened["U_max_m_per_s"]-.003943046263) < 1e-11
    assert abs(tightened["U_mean_m_per_s"]-.002970295319) < 1e-11
    report = {"status": "PASS", "method": "brentq inversion of mu(g)*g=G*r; adaptive quad integration",
              "normal": normal, "tightened": tightened,
              "max_velocity_change_on_tolerance_tightening_m_per_s": float(np.max(np.abs(loose_u-tight_u))),
              "mean_from_nested_integration_m_per_s": nested_mean,
              "Newtonian_limit_max_absolute_error_m_per_s": max(newtonian_errors),
              "tight_root_xtol": 1e-14, "tight_root_rtol": 1e-14,
              "tight_velocity_quadrature_epsabs": 2e-15,
              "tight_velocity_quadrature_epsrel": 2e-12}
    (ROOT / "results/reference_accuracy.json").write_text(json.dumps(report, indent=2)+"\n")
    (ROOT / "results/reference_values.json").write_text(json.dumps(tightened, indent=2)+"\n")
    import csv
    with (ROOT / "results/reference_profile.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["y_m", "y_over_H", "velocity_m_per_s", "shear_rate_per_s", "dynamic_viscosity_Pa_s"])
        writer.writerows(zip(coordinates, coordinates/H, tight_u, tight_g, tight_mu))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
