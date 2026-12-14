"""Independent SI plane-Poiseuille reference from Deville, section 3.1.2."""
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "config/benchmark.json").read_text())
L, H = CONFIG["L_m"], CONFIG["H_m"]
RHO, MU = CONFIG["density_kg_per_m3"], CONFIG["dynamic_viscosity_Pa_s"]
PIN, POUT = CONFIG["inlet_gauge_pressure_Pa"], CONFIG["outlet_gauge_pressure_Pa"]
G = (PIN-POUT)/L


def velocity(y):
    y = np.asarray(y)
    return G*y*(H-y)/(2*MU)


def pressure(x):
    return PIN-G*np.asarray(x)


def values():
    return {"pressure_gradient_magnitude_Pa_per_m": G,
            "mean_velocity_m_per_s": G*H**2/(12*MU),
            "maximum_velocity_m_per_s": G*H**2/(8*MU),
            "wall_shear_magnitude_Pa": G*H/2,
            "pressure_drop_Pa": PIN-POUT,
            "kinematic_viscosity_m2_per_s": MU/RHO,
            "volume_flow_per_unit_depth_m2_per_s": G*H**3/(12*MU),
            "mass_flow_per_unit_depth_kg_per_m_s": RHO*G*H**3/(12*MU)}


if __name__ == "__main__":
    reference = values()
    for name, expected in (("mean_velocity_m_per_s", .01),
                           ("maximum_velocity_m_per_s", .015),
                           ("wall_shear_magnitude_Pa", .07)):
        assert np.isclose(reference[name], expected, rtol=1e-14, atol=0)
    (ROOT / "results/analytical_reference.json").write_text(
        json.dumps(reference, indent=2) + "\n")
    print(json.dumps(reference, indent=2))
