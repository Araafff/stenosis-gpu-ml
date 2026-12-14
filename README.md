# When does blood need a non-Newtonian model? GPU lattice-Boltzmann CFD + machine learning for arterial stenosis

**Farzana Akter and Md. Araful Hoque**, Iowa State University
(ME 5700 Solid Modeling and GPU Computing)

Blood is shear-thinning: its viscosity rises sharply at low shear rates. Many
artery simulations still treat it as a Newtonian fluid. This project measures,
for a 2D stenosed (narrowed) artery, how much the choice of blood model changes
the downstream wall shear stress (WSS). It then trains a small neural network
that predicts the answer instantly, so a full CFD comparison is not needed.

<p align="center"><b>E = 100 × ⟨ | |τ<sub>CY</sub>| − |τ<sub>N</sub>| | ⟩<sub>9H–14H</sub> / ⟨ |τ<sub>N</sub>| ⟩<sub>4H–5H</sub></b><br>
E &gt; 10 % → a non-Newtonian simulation is needed</p>

τ<sub>CY</sub> and τ<sub>N</sub> are the wall shear stresses with the
Carreau–Yasuda and Newtonian blood models. ⟨·⟩ is an arc-length average over
both walls, downstream (9H–14H) in the numerator and upstream (4H–5H) in the
denominator. H = 3 mm is the channel height.

## Key results

| Inlet mean speed | 0.01 m/s | 0.05 m/s | 0.10 m/s | 0.20 m/s |
|---|---|---|---|---|
| Median CFD E | 98.9 % | 30.0 % | 17.6 % | 10.2 % |

- **Inlet speed sets E almost on its own.** In slow flow the shear rate is low,
  so Carreau–Yasuda blood is much more viscous than the Newtonian model assumes.
  Narrowing (20–60 %) and stenosis length (3–6 mm) change E by only 1–2
  percentage points.
- **148 Newtonian / Carreau–Yasuda simulation pairs** over 48 shapes, run with
  OpenLB's CUDA backend on NVIDIA A100 vGPUs (three cloud VMs in parallel). Median
  solver time: 34 min per pair.
- **Neural network** (3 → 8 → 1 MLP, 41 weights, PyTorch on the GPU):
  leave-one-shape-out mean absolute error **0.21 percentage points**. It returns
  E in well under a millisecond.

## Repository map

| Folder | Contents |
|---|---|
| [`cfd/`](cfd/) | GPU simulation: C++ OpenLB solver case, Python pipeline (case preparation, launch, post-processing, WSS and E), configurations |
| [`validation/`](validation/) | Checks before production: viscosity law, Newtonian and Carreau–Yasuda channel flow, stenosis pilot and grid/domain independence |
| [`ml/`](ml/) | Data preparation, MLP, GPU training with leave-one-shape-out cross-validation, prediction |
| [`app/`](app/) | Streamlit web app (prediction, held-out test, flow contours, model performance, instant calculator) |
| [`results/`](results/) | Results table of all 148 pairs, trained model, metrics, held-out predictions, solver times |
| [`tools/`](tools/) | Helpers to regenerate `results/cfd_solver_times.csv` and the optional field-data folder |
| [`setup/`](setup/) | Pinned OpenLB revision and GPU build feature, CUDA 12.8 toolchain and environment lockfile |

## Methods in brief

| | |
|---|---|
| Geometry | 2D channel, H = 3 mm, length 60 mm; symmetric cosine stenosis centred at 24 mm |
| Parameters | narrowing 20–60 %, length 3–6 mm, inlet mean speed 0.01 / 0.05 / 0.10 / 0.20 m/s |
| Blood | ρ = 1060 kg/m³; Newtonian μ = 3.5 mPa·s; Carreau–Yasuda μ₀ = 0.16 Pa·s, μ∞ = 0.0035 Pa·s, λ = 8.2 s, a = 0.64, n = 0.2128 (Liu et al., 2021) |
| Solver | OpenLB 1.9 (official revision `4b911c38`), D2Q9 BGK lattice Boltzmann, GPU_CUDA backend, double precision |
| Grid | uniform 2001 × 101 lattice (30 µm, 100 cells across the channel); Bouzidi curved-wall boundary |
| Boundaries | fully developed inlet profile for each blood model; zero gauge pressure outlet; no-slip rigid walls |
| Carreau–Yasuda | local relaxation time from the local shear rate (non-equilibrium stress) in every cell |
| Steady state | relative L2 change below 1e-8 (velocity), 1e-6 (WSS), 1e-7 (pressure drop, viscosity) |
| ML | inputs and E standardised on training rows; AdamW (lr 0.003, weight decay 0.001), 2000 full-batch epochs, MSE loss |

## Reproduce

1. **Get OpenLB and the toolchain:** see [`setup/README.md`](setup/README.md). The solver
   uses the official OpenLB source (pinned Git revision, not included here) with
   `FEATURE_GPU_CYCLIC_BRANCHING`, CUDA 12.8 and an A100-class GPU.
2. **Validation:** each folder in [`validation/`](validation/) has its own README and
   run scripts.
3. **Dataset:** the solver case is [`cfd/scripts/solver/`](cfd/scripts/solver/); the pipeline
   and batch launch scripts are in [`cfd/`](cfd/). See [`cfd/README.md`](cfd/README.md).
4. **Neural network:** see [`ml/README.md`](ml/README.md) (`bash ml/run_train.sh`).
5. **Web app:**
   ```bash
   pip install -r app/requirements.txt
   streamlit run app/app.py
   ```
   Every tab except *Flow contours* runs from the files in `results/`.

The scripts were run on Jetstream2 VMs and contain the absolute paths used
there (`/home/exouser/...`). Adjust them to your own directories.

## Data availability

The CFD flow fields and raw solver output (about 3.3 GB; 700 MB in the compact
format used by the app) are not stored in this repository. They are available
from the authors on request. To enable the *Flow contours* tab, place the
compact data in `data/cases/` (built with
[`tools/build_field_data.py`](tools/build_field_data.py)).

## Reference

Liu H. et al. (2021). Comparison of Newtonian and non-Newtonian fluid models in
blood flow simulation in patients with intracranial arterial stenosis.
*Frontiers in Physiology* 12:718540. <https://doi.org/10.3389/fphys.2021.718540>

## License

Code: [MIT](LICENSE). OpenLB is a separate project under the GNU GPL v2 or later; it is not included here.
The two OpenLB example files in `validation/gpu_compatibility_check/src/` (`case.h`, `official_poiseuille2d.cpp`)
keep their original OpenLB copyright header and GPL license.
