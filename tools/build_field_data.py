"""Build the compact CFD data folder (``data/``) used by the web app's Flow contours tab.

Reads the original project export READ-ONLY and writes into ``data/``:

* ``dataset.csv``                       copied unchanged
* ``model/``                            trained MLP weights (JSON), scaler, metrics,
                                        held-out predictions and splits from the ML run
* ``cases/<case>/<model>/field.npz``    the CFD fields the app plots, on the full
                                        2001 x 101 lattice, as float32 (+ material map)
* ``cases/<case>/<model>/wall_wss.csv.gz``  the wall-shear file, every column, gzip
* ``cases/<case>/*.json`` and each model's config/metrics/convergence/solver-status
                                        records, copied unchanged
* ``MANIFEST.json``                     SHA-256 of every source and output file and
                                        the conversion error of every field

Every converted field is checked against the original CSV: the fluid mask must
match exactly and the float32 values must agree to float32 rounding.

Usage (from the repository root):
    python tools/build_field_data.py \
        --dataset /home/exouser/project/dataset/combined \
        --run /home/exouser/project/ml/runs/20261207T005639Z-wssu00dg \
        --out data
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

DX = 3e-5                                   # lattice spacing (m)
FLUID_MATERIALS = (1, 3, 4)                 # bulk fluid, inlet, outlet
FIELD_COLUMNS = {                           # npz name -> source column
    "ux": "ux_m_per_s",
    "uy": "uy_m_per_s",
    "p": "gauge_pressure_Pa",
    "shear": "shear_rate_poststream_per_s",
    "visc": "viscosity_after_boundary_Pa_s",
}
MODELS = ("newtonian", "carreau_yasuda")
MODEL_EXTRAS = ("config.json", "metrics.json", "convergence.csv", "native_solver_status.json")
RUN_FILES = ("scaler.json", "metrics.json", "heldout_predictions.csv", "splits.json")
F32_REL_TOL = 2.0 ** -23                     # float32 rounding (half an ulp is 2^-24)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def convert_field(src: Path, dst: Path) -> dict:
    df = pd.read_csv(src, usecols=["x_m", "y_m", "material", *FIELD_COLUMNS.values()])
    ix = np.rint(df["x_m"].to_numpy() / DX).astype(np.int64)
    iy = np.rint(df["y_m"].to_numpy() / DX).astype(np.int64)
    nx, ny = int(ix.max()) + 1, int(iy.max()) + 1
    if len(df) != nx * ny or np.unique(iy * nx + ix).size != len(df):
        raise ValueError(f"{src}: lattice is not a complete {nx} x {ny} grid")
    if not np.allclose(ix * DX, df["x_m"], rtol=0, atol=1e-12) or not np.allclose(iy * DX, df["y_m"], rtol=0, atol=1e-12):
        raise ValueError(f"{src}: node coordinates are not on the {DX} m lattice")

    material = np.full((ny, nx), -1, dtype=np.int8)
    material[iy, ix] = df["material"].to_numpy().astype(np.int8)
    fluid = np.isin(material, FLUID_MATERIALS)

    arrays, errors = {}, {}
    for name, col in FIELD_COLUMNS.items():
        full = np.full((ny, nx), np.nan, dtype=np.float64)
        full[iy, ix] = df[col].to_numpy()
        stored = np.where(fluid, full, np.nan).astype(np.float32)
        if not np.isfinite(stored[fluid]).all():
            raise ValueError(f"{src}: non-finite {col} in the fluid")
        ref = full[fluid]
        diff = np.abs(stored[fluid].astype(np.float64) - ref)
        rel = float(np.max(diff / np.maximum(np.abs(ref), np.finfo(np.float32).tiny)))
        if rel > F32_REL_TOL:
            raise ValueError(f"{src}: {col} float32 relative error {rel:.3e} exceeds {F32_REL_TOL:.3e}")
        arrays[name] = stored
        errors[name] = {"max_abs": float(diff.max()), "max_rel": rel}

    dst.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dst, material=material, dx_m=np.float64(DX), **arrays)

    # Read the file back and confirm it is exactly what was verified.
    with np.load(dst) as back:
        if not np.array_equal(back["material"], material):
            raise ValueError(f"{dst}: material map changed on write")
        for name, arr in arrays.items():
            if not np.array_equal(back[name], arr, equal_nan=True):
                raise ValueError(f"{dst}: {name} changed on write")
    return {"grid": [ny, nx], "fluid_nodes": int(fluid.sum()), "float32_error": errors}


def convert_wss(src: Path, dst: Path) -> dict:
    raw = src.read_bytes()
    dst.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(dst, "wb", compresslevel=9) as fh:
        fh.write(raw)
    if gzip.decompress(dst.read_bytes()) != raw:
        raise ValueError(f"{dst}: gzip round trip differs from {src}")
    return {"lossless": True}


def process_case(args: tuple[str, str, str]) -> dict:
    case_id, src_root, out_root = args
    src_case, out_case = Path(src_root) / "cases" / case_id, Path(out_root) / "cases" / case_id
    record: dict = {"case_id": case_id, "files": {}, "fields": {}}
    out_case.mkdir(parents=True, exist_ok=True)
    for path in sorted(src_case.glob("*.json")):          # metrics, config, provenance records
        shutil.copy2(path, out_case / path.name)
    for model in MODELS:
        (out_case / model).mkdir(parents=True, exist_ok=True)
        for name in MODEL_EXTRAS:                          # small per-run records, copied unchanged
            if (src_case / model / name).exists():
                shutil.copy2(src_case / model / name, out_case / model / name)
        record["fields"][model] = convert_field(src_case / model / "final_field.csv.gz",
                                                out_case / model / "field.npz")
        record["fields"][model]["wall_wss"] = convert_wss(src_case / model / "wall_wss.csv",
                                                          out_case / model / "wall_wss.csv.gz")
    for path in sorted(p for p in out_case.rglob("*") if p.is_file()):
        rel = path.relative_to(out_root).as_posix()
        record["files"][rel] = sha256(path)
    record["sources"] = {
        (src_case / m / f).relative_to(src_root).as_posix(): sha256(src_case / m / f)
        for m in MODELS for f in ("final_field.csv.gz", "wall_wss.csv")
    }
    return record


def export_mlp(run: Path, out: Path) -> dict:
    """Write the trained PyTorch weights as plain JSON (exact float32 values)."""
    import torch

    state = torch.load(run / "mlp_final.pt", map_location="cpu", weights_only=True)
    expected = {"0.weight": (8, 3), "0.bias": (8,), "2.weight": (1, 8), "2.bias": (1,)}
    if {k: tuple(v.shape) for k, v in state.items()} != expected:
        raise ValueError(f"Unexpected MLP layout: { {k: tuple(v.shape) for k, v in state.items()} }")
    weights = {
        "architecture": "Linear(3, 8) -> ReLU -> Linear(8, 1)",
        "dtype": "float32",
        "source": "mlp_final.pt (PyTorch state_dict)",
        "W1": state["0.weight"].tolist(), "b1": state["0.bias"].tolist(),
        "W2": state["2.weight"].tolist(), "b2": state["2.bias"].tolist(),
    }
    (out / "mlp_weights.json").write_text(json.dumps(weights, indent=1), encoding="utf-8")

    # Confirm the JSON weights reproduce the PyTorch model on every dataset row.
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "app"))
    from mlp_numpy import NumpyMLP
    sys.path.insert(0, str(run.parent.parent))
    from model import MLP

    scaler = json.loads((run / "scaler.json").read_text(encoding="utf-8"))
    data = pd.read_csv(run / "dataset_snapshot.csv")
    raw = data[scaler["feature_order"]].to_numpy(np.float64)
    torch_model = MLP().eval()
    torch_model.load_state_dict(state)
    with torch.inference_mode():
        x = torch.as_tensor((raw - np.array(scaler["means"])) / np.array(scaler["scales"]), dtype=torch.float32)
        ref = torch_model(x).squeeze(-1).double().numpy() * scaler["target_scale_percent"] + scaler["target_mean_percent"]
    got = NumpyMLP(out).predict(raw[:, 0], raw[:, 1], raw[:, 2])
    err = float(np.max(np.abs(got - ref)))
    if err > 1e-4:
        raise ValueError(f"NumPy MLP differs from PyTorch by {err:.2e} pp")
    return {"rows_checked": int(len(raw)), "max_abs_difference_pp": err}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    out = a.out.resolve()
    if out.exists() and any(out.iterdir()):
        sys.exit(f"{out} is not empty; remove it or choose another --out")
    (out / "model").mkdir(parents=True, exist_ok=True)

    manifest: dict = {
        "description": "Compact copy of the stenosis CFD/ML data used by the web app. "
                       "Fields are float32 on the full lattice; all other files are copied or gzip-compressed losslessly.",
        "source_dataset": str(a.dataset),
        "source_run": str(a.run),
        "field_columns": FIELD_COLUMNS,
        "fluid_materials": FLUID_MATERIALS,
        "lattice_spacing_m": DX,
        "top_level": {},
    }

    shutil.copy2(a.dataset / "dataset.csv", out / "dataset.csv")
    for name in RUN_FILES:
        shutil.copy2(a.run / name, out / "model" / name)
    (out / "model" / "RUN_ID.txt").write_text(a.run.name + "\n", encoding="utf-8")
    manifest["mlp_export_check"] = export_mlp(a.run, out / "model")

    cases = pd.read_csv(a.dataset / "dataset.csv")["case_id"].tolist()
    jobs = [(c, str(a.dataset), str(out)) for c in cases]
    records = []
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for i, rec in enumerate(pool.map(process_case, jobs), 1):
            records.append(rec)
            if i % 10 == 0 or i == len(jobs):
                print(f"{i}/{len(jobs)} cases converted", flush=True)
    manifest["cases"] = {r["case_id"]: r for r in records}

    worst = {k: max(r["fields"][m]["float32_error"][k]["max_rel"] for r in records for m in MODELS)
             for k in FIELD_COLUMNS}
    manifest["worst_float32_relative_error"] = worst
    for path in [out / "dataset.csv", *sorted((out / "model").iterdir())]:
        manifest["top_level"][path.relative_to(out).as_posix()] = sha256(path)
    manifest["top_level_sources"] = {
        "dataset.csv": sha256(a.dataset / "dataset.csv"),
        **{f"model/{n}": sha256(a.run / n) for n in RUN_FILES},
        "mlp_final.pt": sha256(a.run / "mlp_final.pt"),
    }
    (out / "MANIFEST.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    total = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    print(f"done: {len(records)} cases, {total / 1e6:.0f} MB, worst float32 relative error {worst}")


if __name__ == "__main__":
    main()
