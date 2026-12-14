"""Read saved physical 2D fields; never construct fields from profiles."""
from dataclasses import dataclass
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd

OUTPUT = Path(__file__).resolve().parents[1]
VALIDATION = OUTPUT.parent
CASES = {
    "Newtonian": VALIDATION / "newtonian_flow_check/results/N200",
    "Carreau–Yasuda": VALIDATION / "carreau_yasuda_flow_check/results/N200",
}
REQUIRED = ("x_m", "y_m", "ux_m_per_s", "uy_m_per_s")


@dataclass
class Field:
    x_mm: np.ndarray
    y_mm: np.ndarray
    speed: np.ndarray
    viscosity: np.ndarray | None
    time_s: float
    source: Path


def read_metadata(directory):
    config = json.loads((directory / "run_configuration.json").read_text())
    status = json.loads((directory / "run_status.json").read_text())
    if config["N"] != 200 or not status["converged"]:
        raise ValueError(f"Expected a completed, converged N200 case: {directory}")
    if not np.isclose(status["physical_time_s"], status["steps"] * config["dt_s"]):
        raise ValueError(f"Physical time disagrees with step * dt: {directory}")
    return config, status


def frame_from_table(table, source, config, time_s, require_viscosity=False):
    missing = set(REQUIRED) - set(table.columns)
    if missing:
        raise ValueError(f"{source}: missing physical field columns {sorted(missing)}")
    if not np.isfinite(time_s) or time_s < 0:
        raise ValueError(f"{source}: invalid physical time")
    cols = list(REQUIRED)
    has_mu = "dynamic_viscosity_Pa_s" in table
    if require_viscosity and not has_mu:
        raise ValueError(f"{source}: dynamic_viscosity_Pa_s is required")
    if has_mu:
        cols.append("dynamic_viscosity_Pa_s")
    if not np.isfinite(table[cols].to_numpy(dtype=float)).all():
        raise ValueError(f"{source}: nonfinite physical field values")
    if table.duplicated(["x_m", "y_m"]).any():
        raise ValueError(f"{source}: duplicate spatial coordinates")
    xs, ys = np.sort(table.x_m.unique()), np.sort(table.y_m.unique())
    if len(xs) != config["nx"] or len(ys) != config["ny"] or len(table) != len(xs)*len(ys):
        raise ValueError(f"{source}: expected the complete {config['nx']} x {config['ny']} 2D grid")
    np.testing.assert_allclose(
        [xs[0], xs[-1], ys[0], ys[-1]],
        [config["inlet_x_m"], config["outlet_x_m"], config["bottom_wall_y_m"], config["top_wall_y_m"]],
        rtol=0, atol=1e-14,
    )
    np.testing.assert_allclose(np.diff(xs), config["dx_m"], rtol=1e-12, atol=1e-17)
    np.testing.assert_allclose(np.diff(ys), config["dx_m"], rtol=1e-12, atol=1e-17)
    ordered = table.sort_values(["y_m", "x_m"])
    shape = (len(ys), len(xs))
    ux, uy = [ordered[c].to_numpy().reshape(shape) for c in REQUIRED[2:]]
    mu = ordered.dynamic_viscosity_Pa_s.to_numpy().reshape(shape) if has_mu else None
    if mu is not None and (mu <= 0).any():
        raise ValueError(f"{source}: nonpositive dynamic viscosity")
    return Field(xs*1000, ys*1000, np.hypot(ux, uy), mu, float(time_s), source)


def read_final(name):
    directory = CASES[name]
    config, status = read_metadata(directory)
    path = directory / "raw_field.csv"
    converters = {c: float for c in (*REQUIRED, "dynamic_viscosity_Pa_s")}
    return frame_from_table(pd.read_csv(path, converters=converters), path, config, status["physical_time_s"],
                            require_viscosity=name == "Carreau–Yasuda")


def inspect_saved_times():
    """Only explicit physical-time, full-grid CSVs qualify as transient frames.

    A future export may use a time_s column in one or several field CSVs.
    Geometry VTK indices, convergence-history scalars, profiles and the single
    overwritten binary checkpoint never qualify as physical velocity frames.
    """
    directory = CASES["Carreau–Yasuda"]
    config, status = read_metadata(directory)
    by_time = {}
    for path in sorted(directory.rglob("*.csv")):
        columns = pd.read_csv(path, nrows=0).columns
        if not set(REQUIRED).issubset(columns) or "time_s" not in columns:
            continue
        table = pd.read_csv(path)
        if table.time_s.isna().any():
            raise ValueError(f"{path}: missing physical snapshot time")
        for value, group in table.groupby("time_s", sort=True):
            value = float(value)
            if value in by_time:
                raise ValueError(f"Duplicate full-field snapshot at {value:g} s")
            if value > status["physical_time_s"] + 1e-12:
                raise ValueError(f"{path}: snapshot is later than the saved completed run")
            # Validate every candidate before accepting it as a real frame.
            frame_from_table(group, path, config, value)
            by_time[value] = (path, value)
    vtk_fields = set()
    for path in sorted(directory.rglob("*.vti")):
        tree = ET.parse(path)
        vtk_fields.update(e.attrib.get("Name", "") for e in tree.iter("DataArray"))
    return by_time, vtk_fields


def transient_frames():
    snapshots, vtk_fields = inspect_saved_times()
    if not snapshots:
        return [], vtk_fields
    config, status = read_metadata(CASES["Carreau–Yasuda"])
    frames = []
    for value, (path, _) in sorted(snapshots.items()):
        table = pd.read_csv(path)
        frames.append(frame_from_table(table.loc[table.time_s == value], path, config, value))
    if frames[-1].time_s < status["physical_time_s"] - 1e-12:
        frames.append(read_final("Carreau–Yasuda"))
    elif np.isclose(frames[-1].time_s, status["physical_time_s"], rtol=0, atol=1e-12):
        np.testing.assert_allclose(frames[-1].speed, read_final("Carreau–Yasuda").speed,
                                   rtol=1e-12, atol=1e-15)
    if len(frames) < 2 or not any(f.time_s < status["physical_time_s"]-1e-12 for f in frames):
        return [], vtk_fields
    return frames, vtk_fields
