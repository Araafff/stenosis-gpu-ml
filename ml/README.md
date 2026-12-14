# Stenosis CFD regression

The MLP predicts continuous `E_percent` from three inputs in this order:
`S_height_reduction` (fraction of channel height), `full_stenosis_length_m`
(m), and `Umean_m_per_s` (m/s). `E_percent` is the project's normalized
wall shear stress difference, expressed as a percentage. Its corresponding
CFD label is 1 for E > 10% and 0 for E ≤ 10%.

## Setup and launch

The launcher uses `ML_PYTHON` if set, otherwise the active non-base Conda
environment, otherwise the existing `farzana` interpreter. Use a separate ML
environment to keep the running CFD environment intact. For example:

```bash
conda create -n stenosis-ml python=3.12 pip
conda activate stenosis-ml
```

In that environment, use the [PyTorch install selector](https://pytorch.org/get-started/locally/)
to install a CUDA-enabled PyTorch build compatible with your NVIDIA driver.
Then install the remaining requirements and launch:

```bash
python -m pip install -r /home/exouser/project/ml/requirements.txt
bash /home/exouser/project/ml/run_train.sh
```

CUDA training uses the first visible GPU, prints its name, and fails if CUDA
is unavailable. Launch when the GPU is available for training. The script
can run from any directory and creates a new `runs/<run_id>/` each time
the dependency check succeeds.

## Data and initial settings

Each launch reads the merged `/home/exouser/project/dataset/combined/dataset.csv`
(148 accepted pairs, 48 geometries; pass `--dataset` to `prepare_data.py` to override) as it exists at
preparation time. The snapshot keeps all original columns and the accepted
rows' provisional grid/domain status. The validator recognizes the current
trial and batch accepted statuses, and stops if a row has an unrecognized
status, malformed or nonfinite required values, a duplicate case ID,
inconsistent geometry grouping, or an inconsistent threshold or label.

Each leave-one-geometry-out fold tests every row for one `geometry_id` and
trains on every other accepted row. `case_id` identifies the predictions and
recorded splits. Scikit-learn's `StandardScaler` fits the fold training inputs
and applies `z = (x - training mean) / training standard deviation` to both
sets. For constant training features, scikit-learn uses a scale of one.
The target E is standardized with the same fold's training-row mean and
standard deviation for fitting; predictions are converted back to percent
before scoring, so all reported errors are in percentage points.

The initial settings use three inputs, one hidden layer of eight ReLU neurons,
one linear output, float32, full-batch MSE and AdamW. Each fit starts from seed
42 and runs 2,000 epochs with learning rate 0.003 and weight decay 0.001.
The settings are fixed across folds. Held-out rows are used for evaluation
after training and do not determine tuning or stopping.

The baseline predicts the median training E at exactly the same inlet speed.
If the fold has no speed match, the baseline fields are blank in the CSV,
and `baseline_available` is false. The main comparison uses the intersection
of scored rows. MLP scores on all held-out cases are also reported.

## Run outputs

| File | Contents |
|---|---|
| `dataset_snapshot.csv` | Byte-for-byte copy of the validated accepted table. |
| `splits.json` | Snapshot checksum, feature schema and each fold's held-out geometry and train/test IDs. Written before normalization. |
| `heldout_predictions.csv` | One held-out prediction per accepted pair, both model estimates and absolute errors in percentage points. |
| `predicted_vs_actual.png` | 300 dpi held-out comparison with a perfect-prediction line. |
| `metrics.json` | Pooled and per-geometry MAE/RMSE in percentage points, baseline coverage, dataset counts and settings. Includes case-level predictions and threshold crossings for actual E within ±2 percentage points of 10%. Written when evaluation and final fitting finish. |
| `mlp_final.pt`, `scaler.json` | Final weights and feature units, order, means and scales. Both are fit fresh on all rows in the snapshot. |

Use `heldout_predictions.csv` for the demo comparison with CFD. Those estimates
come from models trained outside the case's geometry group. The final model
has seen every accepted row and is intended for new-input predictions. A
one-class snapshot supports the regression evaluation, with screening
performance unvalidated. The threshold summaries are descriptive.

## CPU prediction

Use the environment containing the Python dependencies and pass the completed
run directory. This example uses a 40% reduction, 0.006 m length and 0.01 m/s
inlet speed:

```bash
python /home/exouser/project/ml/predict.py \
  --run-dir '/home/exouser/project/ml/runs/<run_id>' \
  --height-reduction 0.40 --length-m 0.006 --umean-m-per-s 0.01
```

Replace `<run_id>` with the directory name printed by the launcher. The CLI
returns a JSON object with `E_percent`.
