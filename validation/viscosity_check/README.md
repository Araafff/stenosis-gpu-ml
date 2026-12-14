# Viscosity-law check

Liu H et al. (2021), “Comparison of Newtonian and Non-newtonian Fluid Models
in Blood Flow Simulation in Patients With Intracranial Arterial Stenosis,”
*Frontiers in Physiology* 12:718540, https://doi.org/10.3389/fphys.2021.718540.
The supplied `../fphys-12-718540.pdf`, p. 2, equations (1)–(2), was inspected.

All inputs are physical shear rates `g` in s^-1; all viscosities are dynamic
viscosities in Pa s. The exact paper parameters are:

| Model | Equation and parameters |
| --- | --- |
| Newtonian | `mu = 0.0035` Pa s |
| Casson | `mu = (sqrt(mu_c) + sqrt(tau_c/g))^2`, `mu_c = 0.0035` Pa s, `tau_c = 0.004` Pa |
| Carreau–Yasuda | `mu = mu_inf + (mu_0-mu_inf)*(1+(lambda*g)^a)^((n-1)/a)`; `mu_0 = 0.16` Pa s, `mu_inf = 0.0035` Pa s, `lambda = 8.2` s, `a = 0.64`, `n = 0.2128` |

OpenLB 1.9r0 is installed at `/home/exouser/software/olb-1.9r0`;
`CITATION.cff` declares version 1.9.0. The inspected model source is
`src/dynamics/nonNewtonianBGKdynamics.h`. Its Casson formula is
`(k0 + k1*sqrt(g))^2/g`, so `K_ZERO = sqrt(tau_c)` (Pa^0.5) and
`K_ONE = sqrt(mu_c)` ((Pa s)^0.5). The Carreau–Yasuda field mapping is
`N=n`, `MU_INF=mu_inf`, `MU_ZERO=mu_0`, `LAMBDA=lambda`, `A=a`.

These scalar functions perform algebra and do not impose a unit converter.
Passing the SI parameters and SI shear rate directly returns Pa s; no density,
kinematic-viscosity, or lattice-unit conversion is required. The surrounding
`OmegaFromCell` collision wrapper uses lattice kinematic viscosity; it is not
called in this check. Casson's internal low-shear guard is
`10*numeric_limits<double>::epsilon()` (about 2.22e-15), far below 0.05 s^-1.

The C++ driver calls `olb::visco::Casson::computeViscosity` and
`olb::visco::CarreauYasuda::computeViscosity` directly from the installed header.
Its `PaperParameters` adapter only supplies the named constants through `get<FIELD>()`;
it implements no viscosity equation. Newtonian output is the configured constant.
The OpenLB template definitions are compiled into the CPU executable; no existing
GPU library is linked. No geometry, lattice, mesh, boundaries, or time stepping
is constructed. The source excerpt, compiler include dependencies, and source
hashes provide provenance for the functions used.

## Reproduce

Run from this directory. Python always runs in Conda environment `farzana`.
Dependencies used: Python 3.12.16, NumPy 2.5.4, openpyxl 3.1.5,
Matplotlib 3.11.2, Pillow 13.0.0 (exact Python version in `logs/python_version.txt`).
The missing openpyxl dependency was installed in farzana; the installation log is
`logs/dependency_install.log`. No installation is needed to rerun here.

```bash
cd /home/exouser/project/validation/viscosity_check

# Fresh inspection and baseline hashes, before the calculation:
conda run -n farzana --no-capture-output env PYTHONDONTWRITEBYTECODE=1 python scripts/inspect_reference.py > logs/inspection.log 2>&1

# Build and execute the actual OpenLB function calls:
bash scripts/build.sh
bash scripts/run.sh

# Export original C++ values, reopen and validate both saved files, then plot:
conda run -n farzana --no-capture-output env PYTHONDONTWRITEBYTECODE=1 python scripts/export_results.py > logs/export.log 2>&1
conda run -n farzana --no-capture-output env PYTHONDONTWRITEBYTECODE=1 python scripts/validate_results.py > logs/validation.log 2>&1
conda run -n farzana --no-capture-output env PYTHONDONTWRITEBYTECODE=1 python scripts/plot_comparison.py > logs/plotting.log 2>&1
```

`build.sh` records the expanded compiler command in `logs/compilation.log`.
It uses `/usr/bin/g++` 13.3.0, C++20, `-O2`, double precision, and CPU_SISD.
`run.sh` exports only the shear-rate column and then executes exactly:

```bash
./build/viscosity_check build/shear_rates.txt > results/openlb_raw.csv
```

The driver prints 17 significant decimal digits (`max_digits10`). The CSV keeps
those original strings without rounding. Excel stores numeric cells at its
supported precision; its saved values are independently checked too. The plot
script reads `../Figure_1A_Graph_Data.xlsx` and `results/computed_viscosity.csv`;
it never calculates replacement viscosities or modifies either input.

## Files

- `src/viscosity_check.cpp`: direct OpenLB algebra driver, with exact paper constants.
- `scripts/`: inspection, input extraction, build, execution, export, validation,
  and `plot_comparison.py`; `common.py` handles name-based I/O and Unicode variants.
- `build/viscosity_check`: CPU executable; `shear_rates.txt` contains the actual
  workbook rates in row order; `viscosity_check.d` records installed includes.
- `results/openlb_raw.csv`: original C++ stdout, unchanged.
- `results/computed_viscosity.csv` and `.xlsx`: 26 rows, exact reference column
  names/order and shear-rate order. Excel has one plain numeric sheet and no formulas.
- `results/comparison_summary.csv`: MAE, RMSE, maximum absolute difference from
  the digitized reference, using the saved computed CSV.
- `results/validation_report.json`: per-model checks of both saved file formats.
- `figures/figure1a_comparison.png`: 2250 × 1500 pixels, saved at 300 dpi.
  PNG metadata encodes 299.9994 dpi because pixels/metre is an integer field.
- `figures/figure1a_comparison.pdf`: vector lines and dots, embedded DejaVu Serif
  font, no raster images. Both figures use a log shear-rate axis (0.05–500 s^-1),
  a linear viscosity axis (0–0.12 Pa s), and no major or minor grid lines.
- `logs/`: successful compilation/execution/export/validation/plot logs, retained
  initial build diagnostics, inspection/provenance hashes, PDF and visual checks.

## Validation and limitations

Both saved formats pass `rtol=1e-10`, `atol=1e-12` Pa s against independent
Python evaluations of the paper equations. Maximum absolute errors (Pa s):

| Model | Saved CSV vs. Python | Saved Excel vs. Python |
| --- | ---: | ---: |
| Newtonian | 0 | 0 |
| Casson | 1.3877787807814457e-17 | 1.3877787807814457e-17 |
| Carreau–Yasuda | 0 | 6.938893903907228e-18 |

All 26 shear rates are exactly preserved in both files, with no missing,
non-finite, or negative viscosities. Newtonian is exactly 0.0035 Pa s throughout;
both non-Newtonian outputs strictly decrease with increasing shear rate. The CSV
is byte-identical to the raw C++ output. The original Excel SHA-256 is unchanged:
`ea7a1e7d9bcf73b2d3efb784ee9c057f2936d01053b5ec3a4add830437317375`.
All 1,494 files under installed OpenLB `src/` also match their pre-run hashes.

Differences from the approximate digitized graph values (Pa s):

| Model | MAE | RMSE | Maximum absolute difference |
| --- | ---: | ---: | ---: |
| Newtonian | 1.000000e-4 | 1.000000e-4 | 1.000000e-4 |
| Casson | 2.066732e-4 | 2.331410e-4 | 3.883315e-4 |
| Carreau–Yasuda | 1.222459e-4 | 1.428727e-4 | 2.791704e-4 |

The CSV summary preserves full-precision metrics. Reference graph readings are
approximate, particularly where symbols overlap; the reference Newtonian value
is 0.0034 Pa s while the paper specifies 0.0035 Pa s. Neither dataset was altered
and no parameter fitting was performed. Lines join only the 26 saved calculation
points; dots show the 26 original readings. The figure was visually inspected
for clipping, overlapping labels, correct axes, and dot/line assignments.

This verifies the viscosity laws only; flow verification remains a separate task.
No unresolved calculation, build, or plotting issue remains.
