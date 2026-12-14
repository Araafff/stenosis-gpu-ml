"""Predict E (%) on CPU using a completed run's model and scaler."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from model import MLP
from normalization import transform_saved, untransform_target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--height-reduction", type=float, required=True, help="Fraction, e.g. 0.40")
    parser.add_argument("--length-m", type=float, required=True, help="Full stenosis length in metres")
    parser.add_argument("--umean-m-per-s", type=float, required=True, help="Mean inlet speed in m/s")
    args = parser.parse_args()

    try:
        raw = np.asarray([[args.height_reduction, args.length_m, args.umean_m_per_s]], dtype=np.float64)
        if not np.isfinite(raw).all():
            raise ValueError("All three inputs must be finite")
        scaler = json.loads((args.run_dir / "scaler.json").read_text(encoding="utf-8"))
        normalized = transform_saved(raw, scaler)
        features = torch.as_tensor(normalized, dtype=torch.float32, device="cpu")
        if not torch.isfinite(features).all().item():
            raise ValueError("Inputs overflowed model precision after standardization")
        model = MLP().eval()
        weights = torch.load(args.run_dir / "mlp_final.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(weights)
        with torch.inference_mode():
            prediction = float(untransform_target(model(features).item(), scaler))
        print(json.dumps({"E_percent": prediction}, allow_nan=False))
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        parser.exit(1, f"Prediction failed: {exc}\n")


if __name__ == "__main__":
    main()
