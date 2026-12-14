"""The trained stenosis MLP evaluated with NumPy (no PyTorch needed).

Same network as ml/model.py: Linear(3, 8) -> ReLU -> Linear(8, 1), with the
exact float32 weights exported from the PyTorch checkpoint. Inputs are
standardised and the output un-standardised with the training scaler.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

FEATURES = ["S_height_reduction", "full_stenosis_length_m", "Umean_m_per_s"]
FEATURE_UNITS = ["fraction", "m", "m/s"]


class NumpyMLP:
    def __init__(self, model_dir: str | Path) -> None:
        model_dir = Path(model_dir)
        w = json.loads((model_dir / "mlp_weights.json").read_text(encoding="utf-8"))
        s = json.loads((model_dir / "scaler.json").read_text(encoding="utf-8"))
        if (s.get("method") != "StandardScaler" or s.get("feature_order") != FEATURES
                or s.get("feature_units") != FEATURE_UNITS):
            raise ValueError("Scaler feature order, units or method do not match this model")
        self.W1 = np.asarray(w["W1"], dtype=np.float32)
        self.b1 = np.asarray(w["b1"], dtype=np.float32)
        self.W2 = np.asarray(w["W2"], dtype=np.float32)
        self.b2 = np.asarray(w["b2"], dtype=np.float32)
        self.means = np.asarray(s["means"], dtype=np.float64)
        self.scales = np.asarray(s["scales"], dtype=np.float64)
        self.t_mean = float(s["target_mean_percent"])
        self.t_scale = float(s["target_scale_percent"])
        if self.W1.shape != (8, 3) or self.W2.shape != (1, 8):
            raise ValueError("Unexpected weight shapes")
        if np.any(self.scales <= 0) or self.t_scale <= 0:
            raise ValueError("Scaler has non-positive scales")

    def predict(self, s_frac, l_m, u) -> np.ndarray:
        """E (%) for narrowing fraction, full stenosis length (m) and inlet mean speed (m/s)."""
        raw = np.column_stack([np.atleast_1d(s_frac), np.atleast_1d(l_m), np.atleast_1d(u)]).astype(np.float64)
        x = ((raw - self.means) / self.scales).astype(np.float32)
        h = np.maximum(x @ self.W1.T + self.b1, 0.0)
        out = (h @ self.W2.T + self.b2)[:, 0].astype(np.float64)
        return out * self.t_scale + self.t_mean
