# CFD dataset generation (OpenLB, GPU)

This folder keeps the layout used on the simulation VMs, so the scripts' relative
paths work as written.

```
case_plan.csv            every planned case: geometry, narrowing, length, inlet speed
config/
  study_design.json      parameter grid and fixed geometry
  simulation.json        physical, numerical and acceptance settings
  conversions.json       physical <-> lattice unit conversion
  inlet_*.dat / .json    fully developed inlet profiles (Newtonian and Carreau–Yasuda)
  pilot_config.h         compile-time settings
  <batch>/               frozen preparation and submission records for each batch
scripts/
  solver/                C++ OpenLB case (GPU_CUDA): trial.cpp plus headers for the
                         stenosis geometry and wall-shear sampling, end boundaries,
                         Carreau–Yasuda dynamics, start-up ramp, field capture and audits
  build_solver.sh        compiles the solver
  common.py              shared settings and helpers
  postprocess.py         converts solver output, computes pressure drops
  wall_stress.py         wall shear stress reconstruction at the curved walls
  pair_checks.py         Newtonian/CY pair checks and E; appends accepted pairs
  run_trial.py           first case (case_001)
  <batch>/               launcher and checks used for each batch
submit_<batch>.sh        starts a batch in tmux
```

## Batches

The dataset was produced in stages. Each stage froze its own copy of the
pipeline, so the scripts here are the exact versions that ran.

| Stage | Launcher | Cases |
|---|---|---|
| trial | `submit_trial.sh` | case_001 |
| batch | `submit_batch.sh` | case_002–case_012 |
| next20, through40, through50 | `submit_next20.sh`, `submit_through40.sh`, `submit_through50.sh` | case_013–case_050 |
| final10, remaining | `submit_final10.sh`, `submit_remaining.sh` | later main-VM cases |
| case003_cy_half_dt | `submit_case003_cy_half_dt.sh` | time-step sensitivity check |

The main VM produced 44 accepted pairs. Two further VMs ran the same solver on
other cases (54 and 50 accepted pairs). All 148 pairs were merged, every E was
recomputed independently from the wall-shear profiles, and no conflicts were
found. The merged results are in [`../results/dataset.csv`](../results/dataset.csv).

## Each case

For every case the solver runs a Newtonian and a Carreau–Yasuda simulation
with the same flow rate, until steady state. A pair is accepted only if both
runs pass the convergence, flow-rate and Mach-number checks. Then the wall
shear stress is sampled on both walls and E is computed:

E = 100 × mean(| |τ_CY| − |τ_N| |) over 9H–14H ÷ mean(|τ_N|) over 4H–5H (H = 3 mm, both walls).
