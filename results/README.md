# Results

| File | Contents |
|---|---|
| `dataset.csv` | One row per accepted simulation pair (148). Inputs: `S_height_reduction` (fraction), `full_stenosis_length_m`, `Umean_m_per_s`. Outputs: `E_percent`, the 10 % label, reference WSS, pressure drops and downstream mean WSS for both blood models, resolution and time step. |
| `cfd_solver_times.csv` | GPU solver wall time of each Newtonian and Carreau–Yasuda run (from `tools/export_solver_times.py`) |
| `model/mlp_weights.json` | The trained network: Linear(3, 8) → ReLU → Linear(8, 1), float32 weights exported from the PyTorch checkpoint |
| `model/scaler.json` | Input and target standardisation (training-row means and standard deviations) |
| `model/metrics.json` | Training settings and leave-one-shape-out errors, overall and per shape |
| `model/heldout_predictions.csv` | For every case: CFD E, held-out MLP prediction, speed-only baseline and their errors |
| `model/splits.json` | The 48 leave-one-shape-out folds |
| `model/RUN_ID.txt` | Training run identifier |

Held-out mean absolute error: MLP 0.21 pp, speed-only baseline 0.13 pp
(E ranges from 9.6 % to 99.2 %).
