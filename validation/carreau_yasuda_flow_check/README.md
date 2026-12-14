# Carreau–Yasuda straight-channel verification

Liu H et al. (2021), *Frontiers in Physiology* 12:718540,
https://doi.org/10.3389/fphys.2021.718540, supplies the constitutive law:

```text
mu(g) = mu_inf + (mu_0-mu_inf)*(1+(lambda*g)^a)^((n-1)/a)
mu_0 = 0.16 Pa s; mu_inf = 0.0035 Pa s; lambda = 8.2 s
a = 0.64; n = 0.2128
```

Geometry and conditions: L=0.030 m, full H=0.003 m, reference density
1060 kg/m^3, inlet/outlet gauge pressures 1.4/0 Pa. On-node no-slip walls
are fixed at y=0 and y=H before simulation; pressure planes are x=0 and x=L.
All runs start from rest. No body force or analytical interior velocity
profile is applied. The previous checks and original inputs are protected
by hashes in `logs/protected_files_before.json`.

OpenLB 1.9r0 (CITATION.cff: 1.9.0) at
`/home/exouser/software/olb-1.9r0` is used unchanged. The existing external
CPU_SIMD AVX2/OpenMP build is adapted; no GPU troubleshooting is performed.
The installed `CarreauYasudaBGKdynamics<double,D2Q9<OMEGA>>` performs the
actual flow collision. This installed collision is marked non-vectorizable
and is executed through the scalar fallback on CPU_SIMD blocks, with OpenMP.
`visco::OmegaFromCell` computes local shear from non-equilibrium stress and
the previous local OMEGA, evaluates installed
`visco::CarreauYasuda::computeViscosity`, and updates local OMEGA.
OpenLB's `dynamics::Tuple::collide` copies parameters for each cell, so its
temporary OMEGA update does not mutate shared parameters across threads.

## Conversion and boundary treatment

`nu_lat=(mu/rho_ref)*dt/dx^2`, `lambda_lat=lambda/dt`, and `g_lat=g_phys*dt`.
Although the installed fields are named MU_ZERO and MU_INF, the collision
expects lattice kinematic viscosity. Physical dynamic viscosities are divided
by reference density and converted before setting those fields. OMEGA is
`1/(0.5+3*nu_lat)`. Output dynamic viscosity is reconstructed from the actual
cell OMEGA, not from the independent reference.

The stock interpolated boundary reconstruction reads a shared OMEGA parameter,
not the cell's viscosity. Therefore `src/cy_boundary.h` adapts its straight
and outer-corner finite-difference reconstruction. It retains installed
pressure/velocity momenta, gradients, equilibrium, and regularization APIs,
but evaluates installed CY viscosity from the local numerical strain tensor
and uses that local relaxation to reconstruct the populations. This applies
to both pressure ends and both walls, including corners. The underlying
boundary collisions are also the installed CY dynamics. No physical viscosity
is clipped, replaced, or fitted.

For N=50,100,200, `dx=H/N` and initially `dt=0.001/N` s. These timesteps are
five times smaller than the Newtonian check and are selected after checking
the entire mu_inf to mu_0 range. The corresponding full-law relaxation
ranges are 0.555031–3.015723, 0.610063–5.531447, and 0.720126–10.562893.
All relaxation times exceed 0.5; the relatively large low-shear relaxation
times are retained and their accuracy must be assessed against the reference.
The conversion speed dx/dt is 3 m/s, giving an expected Mach number about
0.00228. The pressure scale is rho_ref*(dx/dt)^2=9540 Pa and
`rho_lat=1+3*p_gauge/9540`. Predicted inlet/outlet lattice densities are
1.000440251572327/1; variations are measured in the saved numerical outputs.

## Independent 1D reference

With h=H/2 and G=(p_in-p_out)/L, invert `mu(g)*g=G*r` with bracketing root
finding for each r in [0,h], taking g(0)=0. Integrate `u(r)=integral_r^h g(s) ds`
and `Umean=(1/h)*integral_0^h u(r) dr`. The implementation also uses the
equivalent Fubini integral `Umean=(1/h)*integral_0^h s*g(s) ds` and checks it
against nested quadrature. Wall WSS is G*h for the independent reference only.
`scripts/reference.py` reads no OpenLB outputs. Root and quadrature tolerances
are tightened independently, and the constant-viscosity limit is checked
against the Newtonian parabola. Results are in `results/reference_accuracy.json`.

Reference values: Umax=0.003943046262673 m/s,
Umean=0.002970295319178 m/s, wall shear rate=7.82983693175216 s^-1,
wall viscosity=0.008940160645764 Pa s, and wall WSS=0.070 Pa.
Tolerance tightening changes the reference velocity by at most 3.70e-14 m/s;
the Newtonian-limit maximum absolute error is 3.47e-18 m/s.

Convergence requires relative whole-field L2 velocity change <1e-8 over
five consecutive checks separated by exactly 0.1 physical seconds. The
documented maximum physical time is 10 s. A run reaching it is a failure
to converge; it is not reported as steady verification.

## Reproduction commands

All Python execution uses the existing `farzana` Conda environment. The compiler
is `/usr/bin/g++` 13.3.0, C++20, with `-O3 -mavx2 -mfma -fopenmp -pthread`.
The expanded compilation commands are saved in `logs/compilation.log`.
Core OpenLB translation units are compiled into this case's `build/core/` and
`build/libolbcore_cpu.a`; installed `src/` headers and the existing static
tinyxml2/zlib libraries are linked from `/home/exouser/software/olb-1.9r0`.
No build output is written into the installation or previous checks.

To build and reproduce the independent reference, all three runs, comparisons,
figures, validation, and scratch cleanup in sequence:

```bash
cd /home/exouser/project/validation/carreau_yasuda_flow_check
conda run -n farzana --no-capture-output env PYTHONDONTWRITEBYTECODE=1 python scripts/run_all.py
```

The individual commands are:

```bash
bash scripts/build.sh
conda run -n farzana --no-capture-output env PYTHONDONTWRITEBYTECODE=1 python scripts/reference.py
conda run -n farzana --no-capture-output env PYTHONDONTWRITEBYTECODE=1 python scripts/run_case.py 50 --fresh
conda run -n farzana --no-capture-output env PYTHONDONTWRITEBYTECODE=1 python scripts/postprocess.py --resolution 50
conda run -n farzana --no-capture-output env PYTHONDONTWRITEBYTECODE=1 python scripts/run_case.py 100 --fresh
conda run -n farzana --no-capture-output env PYTHONDONTWRITEBYTECODE=1 python scripts/postprocess.py --resolution 100
conda run -n farzana --no-capture-output env PYTHONDONTWRITEBYTECODE=1 python scripts/run_case.py 200 --fresh
conda run -n farzana --no-capture-output env PYTHONDONTWRITEBYTECODE=1 python scripts/postprocess.py --resolution 200
conda run -n farzana --no-capture-output env PYTHONDONTWRITEBYTECODE=1 python scripts/summarize.py
conda run -n farzana --no-capture-output env PYTHONDONTWRITEBYTECODE=1 python scripts/plot_comparison.py
conda run -n farzana --no-capture-output env PYTHONDONTWRITEBYTECODE=1 python scripts/validate_saved_results.py
conda run -n farzana --no-capture-output env PYTHONDONTWRITEBYTECODE=1 python scripts/cleanup.py
```

Execution uses `OMP_NUM_THREADS=8 OMP_PROC_BIND=close OMP_PLACES=cores
OLB_NUM_THREADS=1`; each run log records the exact executable command and
`/usr/bin/time -v` statistics. To regenerate postprocessing and figures from
existing converged raw numerical outputs without rerunning OpenLB:

```bash
conda run -n farzana --no-capture-output env PYTHONDONTWRITEBYTECODE=1 python scripts/run_all.py --postprocess-only
```

## Numerical extraction and comparisons

Every resolution saves a full physical-coordinate flow field in `raw_field.csv`,
pressure cross-section averages, numerical profiles nearest L/3, L/2, and 2L/3,
wall-gradient stencils and actual local wall viscosities, and inlet/outlet/middle
mass and volume fluxes per unit depth. Convergence histories, actual configurations,
and execution logs are retained. Pressure averages exclude the no-slip endpoint
nodes of each section, whose corners belong to the walls.

The stress-based physical shear rate is reconstructed by the same non-equilibrium
stress invariant and cell OMEGA used by the installed model, divided by dt.
The physical dynamic viscosity is `(1/omega-0.5)*rho_ref*dx^2/(3*dt)` from the
actual cell field. An independent second-order numerical velocity-gradient
invariant is also computed from the saved full 2D velocity field and included
in `developed_profiles.csv` and the shear comparison as a diagnostic.

Seven comparison tables are saved as full-precision CSV and one-sheet plain
Excel files: velocity, shear rate, dynamic viscosity, pressure, both-wall WSS,
bulk mean velocity/flow/pressure gradient, and mass fluxes. Each includes actual
sampling coordinates where applicable, independent reference values, numerical
values, and absolute/relative errors. All files are reopened before errors are
reported. There are no formulas, charts, extra sheets, colors, or styled headers.

Relative L2 errors use the entire nonzero reference profile. Pointwise velocity
differences are divided by reference Umax, shear differences by reference wall
shear rate, and viscosity differences by strictly positive reference viscosity.
Mean-velocity and pressure-gradient errors use their nonzero reference values.
Relative mass imbalance is `abs(m_in-m_out)/(0.5*(abs(m_in)+abs(m_out)))`.
Neither wall velocity nor centerline shear appears in an error denominator.

The WSS comparison uses actual numerical viscosity and a second-order numerical
wall-normal velocity derivative; G*h occurs only in the independent reference.
Matching WSS alone is insufficient because its fully developed value follows
from the imposed pressure gradient and height. Velocity, mean flow, shear,
viscosity, interior pressure gradient, and mass conservation are checked separately.

## Final output locations

- `results/N50/`, `N100/`, `N200/`: raw numerical fields, configurations,
  histories, comparison CSV/Excel tables, and per-resolution `metrics.json`.
- `results/reference_values.json`, `reference_accuracy.json`, and
  `reference_profile.csv`: independent reference and its accuracy checks.
- `results/grid_convergence_summary.csv`: combined measured errors and targets.
- `figures/flow_verification_comparison.txt`: readable reference/numerical/error,
  convergence, target, and refinement report.
- `figures/velocity_profile_comparison`, `viscosity_profile_comparison`,
  `shear_rate_profile_comparison`, and `grid_refinement_errors`, each as PNG/PDF.
- `logs/`: build/run/postprocessing logs, preservation and saved-result audits.

The plotting script reads saved comparison data only. Reference profiles use
hollow markers and numerical profiles dotted lines without markers, with y/H
on the horizontal axis. Twenty-one actual saved reference samples are shown for
readability; every computed sample is retained. No values are shifted or fitted.
PNGs are 2250x1500 pixels at 300 dpi (encoded 299.9994 dpi due to PNG's integer
pixels/metre field). PDFs use vector paths and embedded serif text. All figures
have white backgrounds, serif fonts, and no major or minor grid lines.

Known limitations are weak compressibility at finite Mach, viscosity-dependent
boundary discretization, and relatively large low-shear relaxation times on the
fine grid. Refinement changes tau as well as spacing; no convergence order is
assumed. These effects must be assessed through measured errors. No stenosis
simulation is included.

The numerical shear is the full two-dimensional strain invariant. At finite
Mach, small streamwise and normal gradients can give nonzero centerline shear,
where the fully developed incompressible reference has exactly zero. Since
a=0.64, the law is sensitive near zero shear, so the numerical viscosity peak
can fall below mu_0 even when the law is applied without clipping. The saved
stress-based and velocity-gradient shear diagnostics, local constitutive closure,
and centerline values document this distinction.

## Numerical restart protection

The first N200 attempt was interrupted before convergence and before its final
field was exported. Its history/configuration/log are retained under
`logs/N200_interrupted_run/` and excluded from the final comparisons.
The solver now saves a checksummed, atomically committed `checkpoint.bin`
after each 0.1-s monitoring interval using the installed OpenLB
`Serializable::save(buffer)` and `load(buffer)` APIs. This preserves populations,
local OMEGA, registered boundary fields, previous numerical velocities,
physical step, and convergence counters. No analytical profile is used to restart.

Runs execute two monitoring intervals per process and continue from their
committed state. On load, the restored macroscopic fields must match the saved
fields bit-for-bit. A coarse continuous-versus-restarted test is recorded in
`logs/checkpoint_restart_validation.json`: maximum-speed histories differed by
about 1.03e-12 m/s (normal floating-point variation in threaded boundary work).
The initial physical run starts from rest; chunk restarts continue its numerical
state. Checkpoints may be resumed with `run_case.py N`; `--fresh` starts that
resolution again from rest. The full `run_all.py` command reproduces fresh runs.

## Completed measured results

All three runs converged at 3.2 physical seconds with five consecutive passing
checks. The independent reference accuracy checks, saved CSV/Excel checks,
raw-field metric reconstruction, and all required finest-grid targets passed.
The saved-data audit verifies 2334 protected files remain unchanged.

Measured errors below are percentages; the WSS column is the larger wall error.

| N | Velocity L2 | Mean velocity | Shear-rate L2 | Viscosity L2 | Pressure gradient | WSS | Mass imbalance |
|---|---:|---:|---:|---:|---:|---:|---:|
| 50 | 0.05524594 | 0.08827779 | 0.28694868 | 0.51496425 | 0.00340776 | 0.37438144 | 4.84215051e-5 |
| 100 | 0.03630086 | 0.04089608 | 0.10448439 | 0.37035255 | 0.00126898 | 0.17204863 | 1.17161218e-6 |
| 200 | 0.07440331 | 0.07639487 | 0.09585489 | 0.26484650 | 0.02790239 | 0.02339829 | 1.15218669e-7 |

The N200 target decisions are PASS for velocity L2 (<1%), mean velocity (<1%),
pressure gradient (<1%), each wall WSS (<3%), and mass imbalance (<0.1%).
Maximum monitored Mach was 0.00227704, below 0.05. Shear, viscosity, WSS, and
mass imbalance improve monotonically, while velocity, mean-flow, and pressure
errors do not. Thus the required accuracy targets pass, but these three grids
do not establish an asymptotic convergence order.
The saved-data audit verified that all 2334 protected original files remain
unchanged. Figures were inspected for clipping, label overlap, units, and the
reference-marker/numerical-line assignments; PNG resolution and vector PDFs
were also checked.

The following values are percentage errors, calculated from saved outputs:

| Quantity | N50 | N100 | N200 | Finest-grid target |
| --- | ---: | ---: | ---: | ---: |
| Velocity relative L2 | 0.05524594 | 0.03630086 | 0.07440331 | <1 |
| Mean velocity / volume flow | 0.08827779 | 0.04089608 | 0.07639487 | <1 |
| Shear-rate relative L2 | 0.28694868 | 0.10448439 | 0.09585489 | Diagnostic |
| Viscosity relative L2 | 0.51496425 | 0.37035255 | 0.26484650 | Diagnostic |
| Interior pressure gradient | 0.00340776 | 0.00126898 | 0.02790239 | <1 |
| Bottom wall WSS | 0.37438143 | 0.17204863 | 0.02339829 | <3 |
| Top wall WSS | 0.37438144 | 0.17204862 | 0.02339824 | <3 |
| Inlet/outlet mass imbalance | 4.84215e-5 | 1.17161e-6 | 1.15219e-7 | <0.1 |

At N200 the numerical Umax is 0.003943455258959 m/s, Umean is
0.002968026166043 m/s, pressure-gradient magnitude is 46.65364555287 Pa/m,
and bottom/top WSS magnitudes are 0.06998362119921/0.06998362122925 Pa.
Maximum monitored Mach is 0.00227704462914, below 0.05. The final velocity
change is 5.63875407409e-10, below 1e-8. N200 required 640000 steps.

Shear-rate, viscosity, WSS, and mass-balance errors decrease on refinement.
Velocity, mean-flow, and pressure-gradient errors are nonmonotone, although
all are below their requested limits. These data establish the requested
error-target check for this channel; they do not establish an asymptotic
convergence order. Finite-Mach effects, boundary discretization, and increasing
low-shear relaxation time remain limitations. The N200 midchannel centerline
viscosity is 0.1583511795863 Pa s versus the zero-shear 1D value 0.16 Pa s;
its small nonzero 2D shear and local constitutive residual are reported in
the detailed text report. No additional simulation or stenosis case is needed
to reproduce the existing postprocessing outputs.
