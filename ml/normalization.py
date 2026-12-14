"""Fit and serialize input standardization in the dataset's physical units."""

import numpy as np
from sklearn.preprocessing import StandardScaler

from prepare_data import FEATURES, FEATURE_UNITS


def fit_scaler(raw_training_inputs: np.ndarray) -> StandardScaler:
    return StandardScaler().fit(raw_training_inputs)


def fit_target_scaling(training_targets) -> tuple[float, float]:
    """Mean and population standard deviation of the training targets (percent)."""
    targets = np.asarray(training_targets, dtype=np.float64)
    scale = float(targets.std())
    return float(targets.mean()), scale if scale > 0 else 1.0


def scaler_metadata(scaler: StandardScaler, target_mean: float, target_scale: float) -> dict:
    return {
        "target_mean_percent": target_mean,
        "target_scale_percent": target_scale,
        "method": "StandardScaler",
        "feature_order": list(FEATURES),
        "feature_units": list(FEATURE_UNITS),
        "means": scaler.mean_.tolist(),
        "scales": scaler.scale_.tolist(),
        "training_rows": int(scaler.n_samples_seen_),
    }


def transform_saved(raw_inputs: np.ndarray, metadata: dict) -> np.ndarray:
    if (metadata.get("method") != "StandardScaler"
            or metadata.get("feature_order") != list(FEATURES)
            or metadata.get("feature_units") != list(FEATURE_UNITS)):
        raise ValueError("Scaler feature order, units or method do not match this pipeline")
    means = np.asarray(metadata["means"], dtype=np.float64)
    scales = np.asarray(metadata["scales"], dtype=np.float64)
    expected_shape = (len(FEATURES),)
    if means.shape != expected_shape or scales.shape != expected_shape:
        raise ValueError("Scaler must contain one mean and scale per input")
    if not np.isfinite(means).all() or not np.isfinite(scales).all() or np.any(scales <= 0):
        raise ValueError("Scaler contains nonfinite means or nonpositive/nonfinite scales")
    return (raw_inputs - means) / scales


def untransform_target(standardized, metadata: dict):
    mean = float(metadata["target_mean_percent"])
    scale = float(metadata["target_scale_percent"])
    if not np.isfinite([mean, scale]).all() or scale <= 0:
        raise ValueError("Scaler contains a nonfinite target mean or nonpositive target scale")
    return standardized * scale + mean
