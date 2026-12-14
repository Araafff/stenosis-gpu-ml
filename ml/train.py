"""Evaluate held-out geometries on CUDA and fit the final deployment model."""

import argparse
import csv
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
from statistics import fmean, median

import matplotlib
import numpy as np
import torch
from torch import nn

from model import HIDDEN_NEURONS, MLP
from normalization import fit_scaler, fit_target_scaling, scaler_metadata
from prepare_data import FEATURES, FEATURE_UNITS, TARGET, THRESHOLD, geometry_folds, parse_snapshot


EPOCHS = 2_000
LEARNING_RATE = 0.003
WEIGHT_DECAY = 0.001
SEED = 42
NEAR_THRESHOLD_PP = 2.0


def fit_model(inputs, targets, device) -> MLP:
    torch.manual_seed(SEED)
    model = MLP().to(device=device, dtype=torch.float32)
    features = torch.as_tensor(inputs, dtype=torch.float32, device=device)
    actual = torch.as_tensor(targets, dtype=torch.float32, device=device)
    loss_fn = nn.MSELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    model.train()
    for _ in range(EPOCHS):
        optimizer.zero_grad(set_to_none=True)
        loss = loss_fn(model(features).squeeze(-1), actual)
        loss.backward()
        optimizer.step()
    if not torch.isfinite(loss).item() or any(
        not torch.isfinite(parameter).all().item() for parameter in model.parameters()
    ):
        raise RuntimeError("Training produced a nonfinite loss or model parameter")
    return model.eval()


def fold_predictions(cases_by_id, fold, device) -> list[dict]:
    training = [cases_by_id[case_id] for case_id in fold["train_case_ids"]]
    test = [cases_by_id[case_id] for case_id in fold["test_case_ids"]]
    raw_train = np.asarray([case.inputs for case in training], dtype=np.float64)
    raw_test = np.asarray([case.inputs for case in test], dtype=np.float64)
    scaler = fit_scaler(raw_train)
    train_targets = np.asarray([case.target for case in training], dtype=np.float64)
    target_mean, target_scale = fit_target_scaling(train_targets)
    model = fit_model(scaler.transform(raw_train), (train_targets - target_mean) / target_scale, device)
    with torch.inference_mode():
        test_inputs = torch.as_tensor(scaler.transform(raw_test), dtype=torch.float32, device=device)
        standardized = model(test_inputs).squeeze(-1).double().cpu().numpy()
    predictions = (standardized * target_scale + target_mean).tolist()

    targets_by_speed = {}
    for case in training:
        targets_by_speed.setdefault(case.inputs[2], []).append(case.target)
    rows = []
    for case, prediction in zip(test, predictions, strict=True):
        if not math.isfinite(prediction):
            raise RuntimeError(f"Nonfinite held-out MLP prediction for {case.case_id}")
        speed = case.inputs[2]
        matches = targets_by_speed.get(speed)
        baseline = median(matches) if matches else None
        rows.append({
            "case_id": case.case_id,
            "geometry_id": case.geometry_id,
            "Umean_m_per_s": speed,
            "actual_E_percent": case.target,
            "mlp_E_percent": prediction,
            "baseline_E_percent": baseline,
            "mlp_absolute_error_pp": abs(prediction - case.target),
            "baseline_absolute_error_pp": abs(baseline - case.target) if baseline is not None else None,
            "baseline_available": baseline is not None,
            "verification_status": case.verification_status,
        })
    return rows


def error_metrics(errors: list[float]) -> dict:
    return {
        "scored_rows": len(errors),
        "mae_pp": fmean(errors) if errors else None,
        "rmse_pp": math.sqrt(fmean(error ** 2 for error in errors)) if errors else None,
    }


def summarize(rows: list[dict]) -> dict:
    matched = [row for row in rows if row["baseline_available"]]
    return {
        "heldout_rows": len(rows),
        "baseline_coverage": {
            "scored_rows": len(matched),
            "eligible_rows": len(rows),
            "fraction": len(matched) / len(rows),
        },
        "mlp_all_heldout_rows": error_metrics([row["mlp_absolute_error_pp"] for row in rows]),
        "same_scored_rows": {
            "mlp": error_metrics([row["mlp_absolute_error_pp"] for row in matched]),
            "velocity_only_baseline": error_metrics([row["baseline_absolute_error_pp"] for row in matched]),
        },
    }


def near_threshold(rows: list[dict]) -> dict:
    nearby = [row for row in rows if abs(row["actual_E_percent"] - THRESHOLD) <= NEAR_THRESHOLD_PP]
    nearby.sort(key=lambda row: (abs(row["actual_E_percent"] - THRESHOLD), row["case_id"]))
    return {
        "threshold_percent": THRESHOLD,
        "window_either_side_pp": NEAR_THRESHOLD_PP,
        "cases_in_window": len(nearby),
        "cases": [
            {
                **row,
                "actual_above_threshold": row["actual_E_percent"] > THRESHOLD,
                "mlp_above_threshold": row["mlp_E_percent"] > THRESHOLD,
                "baseline_above_threshold": (
                    row["baseline_E_percent"] > THRESHOLD if row["baseline_available"] else None
                ),
            }
            for row in nearby
        ],
    }


def save_plot(rows: list[dict], path: Path) -> None:
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    actual = [row["actual_E_percent"] for row in rows]
    mlp = [row["mlp_E_percent"] for row in rows]
    matched = [row for row in rows if row["baseline_available"]]
    baseline = [row["baseline_E_percent"] for row in matched]
    low, high = min(actual + mlp + baseline), max(actual + mlp + baseline)
    margin = max((high - low) * 0.05, 0.5)
    limits = (low - margin, high + margin)
    with plt.rc_context({"font.family": "serif", "axes.grid": False}):
        fig, ax = plt.subplots(figsize=(5.2, 5.0), layout="constrained", facecolor="white")
        ax.plot(limits, limits, color="0.4", linestyle="--", linewidth=1, label="Perfect prediction")
        if baseline:
            ax.scatter([row["actual_E_percent"] for row in matched], baseline, marker="s",
                       facecolors="none", edgecolors="#b45f06", label="Velocity-only baseline")
        ax.scatter(actual, mlp, color="#25639c", s=22, label="MLP")
        ax.set(xlabel="CFD E (%)", ylabel="Held-out predicted E (%)", xlim=limits, ylim=limits)
        ax.set_aspect("equal", adjustable="box")
        ax.legend(frameon=False)
        fig.savefig(path, dpi=300, facecolor="white")
        plt.close(fig)


def save_json(path: Path, payload: dict) -> None:
    with path.open("x", encoding="utf-8") as output:
        json.dump(payload, output, indent=2, allow_nan=False)
        output.write("\n")


def train(run_dir: Path) -> None:
    data = (run_dir / "dataset_snapshot.csv").read_bytes()
    splits = json.loads((run_dir / "splits.json").read_text(encoding="utf-8"))
    digest = hashlib.sha256(data).hexdigest()
    if digest != splits["snapshot_sha256"]:
        raise ValueError("Snapshot checksum does not match splits.json")
    cases = parse_snapshot(data)
    folds = splits["folds"]
    if folds != geometry_folds(cases):
        raise ValueError("Saved folds do not match the snapshot's geometry groups and rows")
    for name in ("heldout_predictions.csv", "metrics.json", "predicted_vs_actual.png", "mlp_final.pt", "scaler.json"):
        if (run_dir / name).exists():
            raise ValueError(f"{name} already exists in {run_dir}; use a fresh run folder")

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    if torch.version.cuda is None or not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is unavailable. Use a CUDA-enabled PyTorch build compatible with the NVIDIA "
            "driver and expose a GPU to this process."
        )
    torch.use_deterministic_algorithms(True)
    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(device)
    print(f"Training on CUDA GPU: {gpu_name}", flush=True)

    cases_by_id = {case.case_id: case for case in cases}
    predictions_by_id = {}
    per_geometry = {}
    for index, fold in enumerate(folds, start=1):
        group = fold["heldout_geometry_id"]
        print(f"Fold {index}/{len(folds)} holding out {group}", flush=True)
        predictions = fold_predictions(cases_by_id, fold, device)
        predictions_by_id.update({row["case_id"]: row for row in predictions})
        per_geometry[group] = summarize(predictions)
    rows = [predictions_by_id[case.case_id] for case in cases]
    class_counts = {str(label): sum(case.label == label for case in cases) for label in (0, 1)}
    single_class = 0 in class_counts.values()
    screening_note = (
        "Screening performance is unvalidated: accepted snapshot contains only one class."
        if single_class else "Regression evaluated. Threshold crossings are descriptive; screening performance has not been validated."
    )
    metrics = {
        "snapshot_sha256": digest,
        "dataset_counts": {
            "accepted_pairs": len(cases),
            "geometry_groups": len(folds),
            "label_counts": class_counts,
            "verification_status_counts": {
                status: sum(case.verification_status == status for case in cases)
                for status in sorted({case.verification_status for case in cases})
            },
        },
        "screening_performance_validated": False,
        "screening_note": screening_note,
        "settings": {
            "architecture": [len(FEATURES), HIDDEN_NEURONS, 1],
            "hidden_activation": "ReLU",
            "output_activation": "linear",
            "feature_order": FEATURES,
            "feature_units": FEATURE_UNITS,
            "target": TARGET,
            "target_unit": "%",
            "precision": "float32",
            "loss": "full-batch MSE",
            "optimizer": "AdamW",
            "epochs": EPOCHS,
            "learning_rate": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
            "seed_reset_each_fit": SEED,
            "early_stopping": False,
            "split_method": "leave-one-geometry-out",
            "baseline": "training target median at exactly the same inlet speed",
            "scaling": "training-row StandardScaler on inputs; training-row mean/std standardization of E_percent, inverted before scoring",
            "gpu_name": gpu_name,
            "cuda_build_version": torch.version.cuda,
            "package_versions": {
                package: version(package) for package in ("torch", "numpy", "scikit-learn", "matplotlib")
            },
        },
        "overall": summarize(rows),
        "per_geometry": per_geometry,
        "near_threshold": near_threshold(rows),
    }
    with (run_dir / "heldout_predictions.csv").open("x", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    save_plot(rows, run_dir / "predicted_vs_actual.png")

    print("Fitting a fresh scaler and model on all snapshot rows", flush=True)
    all_inputs = np.asarray([case.inputs for case in cases], dtype=np.float64)
    scaler = fit_scaler(all_inputs)
    all_targets = np.asarray([case.target for case in cases], dtype=np.float64)
    target_mean, target_scale = fit_target_scaling(all_targets)
    model = fit_model(scaler.transform(all_inputs), (all_targets - target_mean) / target_scale, device)
    torch.save(model.cpu().state_dict(), run_dir / "mlp_final.pt")
    save_json(run_dir / "scaler.json", {**scaler_metadata(scaler, target_mean, target_scale),
                                        "snapshot_sha256": digest})
    save_json(run_dir / "metrics.json", metrics)
    print(screening_note, flush=True)
    print(f"Outputs: {run_dir.resolve()}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    try:
        train(args.run_dir)
    except (OSError, ValueError, csv.Error, RuntimeError, KeyError) as exc:
        parser.exit(1, f"Training pipeline failed: {exc}\n")


if __name__ == "__main__":
    main()
