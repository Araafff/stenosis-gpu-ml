# Newtonian plane-Poiseuille flow verification

Reference: Deville, M. O. (2022), “Exact Solutions of the Navier–Stokes
Equations,” *An Introduction to the Mechanics of Incompressible Fluids*,
section 3.1.2, equations 3.19–3.24.
https://doi.org/10.1007/978-3-031-04683-4_3

The benchmark is pressure driven, with L=0.030 m, H=0.003 m,
rho=1060 kg/m^3, mu=0.0035 Pa s, inlet pressure 1.4 Pa and outlet 0 Pa.
The effective no-slip walls are on-node at y=0 and y=H. Pressure planes
are x=0 and x=L; the four corner nodes retain no-slip wall conditions.
These positions are set before simulation and are not fitted afterward.
The initial field is at rest, and there is no body force or imposed
interior velocity profile.

The installed OpenLB 1.9r0 source is `/home/exouser/software/olb-1.9r0`.
The GPU build cannot run on the exposed vGPU because CUDA VMM is unsupported;
existing setup evidence is recorded in `logs/inspection.json`. This case uses
CPU_SIMD (AVX2), OpenMP, double precision, and BGK D2Q9. Its core library is
compiled into this case's `build/`, leaving the installation unchanged.

For each N: dx=H/N, dt=0.005/N s, nu=mu/rho,
tau=0.5+3*nu*dt/dx^2. This acoustic scaling keeps the expected Mach number
at 0.04330 on each grid and avoids the much larger cost of fixed-tau diffusive
scaling on a CPU. Relaxation times vary with resolution; no convergence
order will be assumed. Pressure uses the installed conversion
rho_lattice=1+3*p/(rho*(dx/dt)^2), with p a gauge pressure. The nonzero
lattice-density variation is measured and reported with the errors.

Both ends use OpenLB `boundary::InterpolatedPressure`; both walls use
`boundary::InterpolatedVelocity` with zero velocity. The installed
`examples/laminar/poiseuille2d/case.h` and boundary implementation were inspected.

Convergence is the relative L2 change of the entire numerical velocity field
over exactly 0.1 physical seconds, below 1e-8 for five consecutive checks.
The maximum physical time is 20 seconds. Analytic profiles are evaluated
independently in Python only after numerical data have been saved.

## Analytical reference

With `G=(p_in-p_out)/L` and `0 <= y <= H`:

```text
u(y)       = G*y*(H-y)/(2*mu)
U_mean     = G*H^2/(12*mu) = 0.010 m/s
U_max      = G*H^2/(8*mu)  = 0.015 m/s
|tau_wall| = G*H/2         = 0.070 Pa
p(x)       = p_in-G*x
G          = 46.6666666666667 Pa/m
nu         = 3.30188679245283e-6 m^2/s
```

`scripts/analytical_reference.py` implements these independently in Python.
The imposed 1.4 Pa pressure drop is an input. Pressure verification uses the
computed interior profile and its regression slope, not agreement with that
imposed drop alone.

## Build and reproduce

Run in the existing Conda environment `farzana`; Python dependencies are NumPy,
pandas, openpyxl, Matplotlib, and Pillow. Compiler: `/usr/bin/g++` 13.3.0,
C++20, `-O3 -mavx2 -mfma -fopenmp -pthread`, CPU_SISD/CPU_SIMD and OMP enabled.
`build.sh` reads `config/benchmark.json` into a generated header and builds
the five installed OpenLB core translation units in `build/core/`, archiving
them as `build/libolbcore_cpu.a`. The solver includes the installed `src/`
headers and links that local core plus the existing
`/home/exouser/software/olb-1.9r0/external/lib/libtinyxml2.a` and `libz.a`.
The full expanded compiler command is in `logs/compilation.log`.

Complete build, N50 then N100 then N200 simulation, saved-data postprocessing,
summary, plotting, and independent validation:

```bash
cd /home/exouser/project/validation/newtonian_flow_check
conda run -n farzana --no-capture-output env PYTHONDONTWRITEBYTECODE=1 python scripts/run_all.py
```

Exact individual commands used for the build and simulations:

```bash
bash scripts/build.sh
conda run -n farzana --no-capture-output env PYTHONDONTWRITEBYTECODE=1 python scripts/analytical_reference.py
conda run -n farzana --no-capture-output env PYTHONDONTWRITEBYTECODE=1 python scripts/run_case.py 50
conda run -n farzana --no-capture-output env PYTHONDONTWRITEBYTECODE=1 python scripts/postprocess.py --resolution 50
conda run -n farzana --no-capture-output env PYTHONDONTWRITEBYTECODE=1 python scripts/run_case.py 100
conda run -n farzana --no-capture-output env PYTHONDONTWRITEBYTECODE=1 python scripts/postprocess.py --resolution 100
conda run -n farzana --no-capture-output env PYTHONDONTWRITEBYTECODE=1 python scripts/run_case.py 200
conda run -n farzana --no-capture-output env PYTHONDONTWRITEBYTECODE=1 python scripts/postprocess.py --resolution 200
conda run -n farzana --no-capture-output env PYTHONDONTWRITEBYTECODE=1 python scripts/summarize.py
conda run -n farzana --no-capture-output env PYTHONDONTWRITEBYTECODE=1 python scripts/plot_comparison.py
conda run -n farzana --no-capture-output env PYTHONDONTWRITEBYTECODE=1 python scripts/validate_saved_results.py
```

`run_case.py` launches `build/channel_flow N results/N*` with
`OMP_NUM_THREADS=8 OMP_PROC_BIND=close OMP_PLACES=cores OLB_NUM_THREADS=1`.
Its complete command and `/usr/bin/time -v` statistics are in each execution log.
To regenerate comparisons and figures from already converged raw results:

```bash
conda run -n farzana --no-capture-output env PYTHONDONTWRITEBYTECODE=1 python scripts/run_all.py --postprocess-only
```

## Physical/lattice conversions and measured convergence

| N across H | Physical nodes x × y | dx (m) | dt (s) | BGK tau | Converged time (s) | Steps |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 50 | 501 × 51 | 0.000060 | 0.000100 | 0.775157232704403 | 8.9 | 89,000 |
| 100 | 1001 × 101 | 0.000030 | 0.000050 | 1.050314465408805 | 5.8 | 116,000 |
| 200 | 2001 × 201 | 0.000015 | 0.000025 | 1.600628930817610 | 5.8 | 232,000 |

Each grid has one cuboid with overlap 2, and every simulation starts from rest.
The actual effective walls are y=0 and y=0.003 m; actual pressure planes are
x=0 and x=0.030 m on every grid. Boundary node counts are checked before running.
The conversion speed dx/dt is 0.6 m/s; the pressure scale is 381.6 Pa.
Prescribed lattice densities are 1.0110062893081762 at the inlet and 1 at the
outlet. The final density range is 1060–1071.6666666667 kg/m^3 (1.10063% of the
reference density) on all three grids; transient extrema are in the histories.
Maximum monitored Mach numbers are 0.04324364, 0.04324267, and 0.04324269.
All are below 0.05. The last five velocity changes for every grid pass the
strict 1e-8 criterion; histories store the full check sequence.

## Measured accuracy

All values below are percentages, calculated from the reopened saved files.

| N | Relative L2 velocity | Max velocity difference / analytical Umax | Interior gradient | Bottom WSS | Top WSS | Mass imbalance |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 50 | 0.702894459 | 0.704334015 | 0.002494693 | 1.018838676 | 1.018838673 | 0.0000850277 |
| 100 | 0.673996698 | 0.680714206 | 0.000104173 | 0.593744863 | 0.593744863 | 0.0000024495 |
| 200 | 0.669480247 | 0.676992065 | 0.000602580 | 0.298605766 | 0.298605766 | 0.0000067235 |

The finest-grid project targets all pass: velocity L2 <1%, interior
pressure-gradient error <1%, each wall-shear error <3%, and relative mass
imbalance <0.1%. These are project targets, not clinical thresholds.
The finest numerical Umean is 0.00993315508606 m/s, Umax is
0.0148984511902 m/s, interior gradient is 46.6669478709 Pa/m, and mean
bottom/top WSS are both approximately 0.069790975964 Pa. Inlet/outlet mass
fluxes are 0.0317612699824 and 0.0317612678469 kg/(m s), per unit depth.

Velocity and both WSS errors decrease monotonically. The much smaller gradient
and mass-imbalance errors decrease from N50 overall but are not monotone between
N100 and N200. No convergence order is assumed or fitted. At fixed Mach number,
the density excursion stays approximately constant while tau changes; the
residual velocity error is consistent with weak-compressibility and pressure-
boundary effects. A separate Mach-number study would be needed to isolate
those effects, and is not part of this verification.

Additional profiles use actual lattice x coordinates nearest L/3 and 2L/3:
N50: 0.01002/0.01998 m; N100: 0.00999/0.02001 m;
N200: 0.010005/0.019995 m. Their relative L2 differences from midchannel
are about 0.18%, below the documented 1% developed-profile check. The small
streamwise profile changes are retained in the numerical outputs.

## Saved outputs and checks

For every `results/N*/`:

- `raw_field.csv`: all numerical nodes, physical coordinates, materials,
  both velocity components, gauge pressure, and physical density.
- `run_configuration.json`, `run_status.json`, `convergence_history.csv`:
  actual geometry/conversions/backend, convergence status, and monitoring history.
- `velocity_profiles.csv`: numerical profiles near L/3, L/2, and 2L/3.
- `pressure_profile.csv`: numerical averages over the non-wall nodes at each x.
- `wall_shear_raw.csv`: numerical wall-normal velocity stencil and WSS at
  x/L in [0.2,0.8]. WSS is `mu*abs((-3*u_wall+4*u_1-u_2)/(2*dx))`, a
  second-order one-sided derivative at the predefined on-node wall.
- `mass_flow.csv`: numerical mass/volume flux at inlet, outlet, and midchannel;
  trapezoidal integration includes zero-velocity wall endpoints.
- `velocity_comparison`, `pressure_comparison`, `wall_shear_comparison` as
  full-precision CSV and single-sheet plain numeric Excel files.
- `metrics.json`: accuracy, development, density, and target-check results.

`results/grid_convergence_summary.csv` combines all three grids;
`results/verification_status.json` records the target and trend decisions.
`figures/flow_verification_comparison.txt` contains the analytical and computed
values, errors, targets, and limitations in plain text.

Figures are `velocity_profile_comparison`, `pressure_profile_comparison`, and
`grid_refinement_errors`, each as a 300 dpi PNG and vector PDF. Comparison plots
use hollow analytical markers only and a dotted numerical line without markers.
For readability, analytical markers show 21 actual saved sample locations;
the numerical lines retain all samples. No values are shifted or rescaled to
separate the curves. PNGs are 2250×1500 pixels; PNG's integer pixels/metre
metadata encodes 300 dpi as 299.9994 dpi. PDFs contain vector lines/markers and
embedded serif text, without raster images. No major or minor grid lines are used.

`logs/saved_results_validation.json` records independent checks of the raw-field
pressure averages, mass fluxes, and wall-gradient stencils, reopened CSV/Excel
files, convergence histories, and figure formats. Preservation hashes cover all
2,154 existing files in the installed OpenLB tree, `viscosity_check/`, and the
reference Excel file; all match. Rejected initial coarse boundary diagnostics
are retained separately under `logs/N50_initial_boundary_case/` and are excluded
from all reported simulation results. The final pressure-plane selector and
pre-run boundary-node assertions resolve that issue.

The requested Newtonian channel verification passes its convergence and accuracy
checks. No unresolved implementation or failed target remains. This establishes
the stated project accuracy for this channel setup; Carreau–Yasuda flow and
stenosis remain separate later tasks.
