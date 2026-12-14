"""Validate the accepted table and freeze one snapshot and its LOGO splits."""

import argparse
import csv
from dataclasses import dataclass
import hashlib
import io
import json
import math
from pathlib import Path


FEATURES = ("S_height_reduction", "full_stenosis_length_m", "Umean_m_per_s")
FEATURE_UNITS = ("fraction", "m", "m/s")
TARGET = "E_percent"
LABEL = "label_non_newtonian_effect_above_10pct"
THRESHOLD = 10.0
ACCEPTED_STATUSES = {
    "PROVISIONAL_TRIAL_GRID_DOMAIN_INDEPENDENCE_PENDING",
    "PROVISIONAL_BATCH_GRID_DOMAIN_INDEPENDENCE_PENDING",
}
DEFAULT_DATASET = Path(__file__).resolve().parent.parent / "dataset" / "combined" / "dataset.csv"


@dataclass(frozen=True)
class Case:
    case_id: str
    geometry_id: str
    inputs: tuple[float, float, float]
    target: float
    label: int
    verification_status: str


def parse_snapshot(data: bytes) -> list[Case]:
    csv_text = data.decode("utf-8-sig")
    reader = csv.DictReader(io.StringIO(csv_text, newline=""), strict=True)
    headers = reader.fieldnames or []
    required = {"case_id", "geometry_id", *FEATURES, TARGET, LABEL,
                "threshold_percent", "verification_status"}
    if missing := required.difference(headers):
        raise ValueError(f"Missing CSV columns: {', '.join(sorted(missing))}")
    if len(set(headers)) != len(headers):
        raise ValueError("Duplicate CSV column names")

    cases = []
    case_ids = set()
    shapes_by_group = {}
    groups_by_shape = {}
    for row in reader:
        if None in row or None in row.values():
            raise ValueError(f"CSV row ending at line {reader.line_num} has the wrong field count")
        case_id = row["case_id"].strip()
        group = row["geometry_id"].strip()
        if not case_id or not group:
            raise ValueError(f"Missing case_id or geometry_id at line {reader.line_num}")
        if case_id in case_ids:
            raise ValueError(f"Duplicate case_id: {case_id}")
        case_ids.add(case_id)

        status = row["verification_status"]
        if status not in ACCEPTED_STATUSES:
            raise ValueError(f"{case_id}: unexpected verification_status {status!r} in accepted table")
        numeric = {}
        for name in (*FEATURES, TARGET, LABEL, "threshold_percent"):
            try:
                value = float(row[name])
            except ValueError as exc:
                raise ValueError(f"{case_id}: missing or invalid {name}: {row[name]!r}") from exc
            if not math.isfinite(value):
                raise ValueError(f"{case_id}: nonfinite {name}: {row[name]!r}")
            numeric[name] = value
        inputs = tuple(numeric[name] for name in FEATURES)
        shape = inputs[:2]
        if shapes_by_group.setdefault(group, shape) != shape:
            raise ValueError(f"{case_id}: geometry_id {group} represents multiple shapes")
        if groups_by_shape.setdefault(shape, group) != group:
            raise ValueError(f"{case_id}: shape {shape} is split across geometry IDs")

        target = numeric[TARGET]
        label = int(target > THRESHOLD)
        if numeric["threshold_percent"] != THRESHOLD or numeric[LABEL] != label:
            raise ValueError(f"{case_id}: threshold or stored label disagrees with E > {THRESHOLD:g}%")
        cases.append(Case(case_id, group, inputs, target, label, status))

    if len(shapes_by_group) < 2:
        raise ValueError("Leave-one-geometry-out evaluation requires at least two geometries")
    return cases


def geometry_folds(cases: list[Case]) -> list[dict]:
    return [
        {
            "heldout_geometry_id": group,
            "train_case_ids": [case.case_id for case in cases if case.geometry_id != group],
            "test_case_ids": [case.case_id for case in cases if case.geometry_id == group],
        }
        for group in sorted({case.geometry_id for case in cases})
    ]


def prepare(dataset: Path, run_dir: Path) -> None:
    data = dataset.read_bytes()
    cases = parse_snapshot(data)
    folds = geometry_folds(cases)
    manifest = {
        "source_csv": str(dataset.resolve()),
        "snapshot_sha256": hashlib.sha256(data).hexdigest(),
        "feature_order": FEATURES,
        "feature_units": FEATURE_UNITS,
        "target": TARGET,
        "target_unit": "%",
        "accepted_pairs": len(cases),
        "geometry_groups": len(folds),
        "split_method": "leave-one-geometry-out",
        "folds": folds,
    }
    snapshot = run_dir / "dataset_snapshot.csv"
    splits = run_dir / "splits.json"
    if snapshot.exists() or splits.exists():
        raise ValueError(f"Snapshot or splits already exist in {run_dir}")
    with snapshot.open("xb") as output:
        output.write(data)
    with splits.open("x", encoding="utf-8") as output:
        json.dump(manifest, output, indent=2, allow_nan=False)
        output.write("\n")
    print(f"Snapshot saved: {len(cases)} accepted pairs across {len(folds)} geometries", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--run-dir", type=Path, required=True, help="Existing empty run directory")
    args = parser.parse_args()
    try:
        prepare(args.dataset, args.run_dir)
    except (ValueError, OSError, csv.Error) as exc:
        parser.exit(1, f"Data preparation failed: {exc}\n")


if __name__ == "__main__":
    main()
