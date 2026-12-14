"""Export the GPU solver wall time of every simulation pair to results/cfd_solver_times.csv.

Reads <dataset>/cases/<case>/metrics.json (models -> newtonian / carreau_yasuda ->
metrics -> native_solver -> total_solver_wall_s).

Usage: python tools/export_solver_times.py --dataset /path/to/dataset/combined --out results/cfd_solver_times.csv
"""
import argparse
import json
from pathlib import Path

import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", type=Path, required=True)
ap.add_argument("--out", type=Path, required=True)
a = ap.parse_args()
rows = []
for case_id in pd.read_csv(a.dataset / "dataset.csv")["case_id"]:
    models = json.loads((a.dataset / "cases" / case_id / "metrics.json").read_text(encoding="utf-8"))["models"]
    n, c = (models[k]["metrics"]["native_solver"]["total_solver_wall_s"] for k in ("newtonian", "carreau_yasuda"))
    rows.append({"case_id": case_id, "newtonian_solver_wall_s": n, "carreau_yasuda_solver_wall_s": c,
                 "pair_solver_wall_s": n + c})
df = pd.DataFrame(rows)
df.to_csv(a.out, index=False)
print(f"{len(df)} pairs, median pair {df.pair_solver_wall_s.median() / 60:.1f} min, max {df.pair_solver_wall_s.max() / 3600:.2f} h")
