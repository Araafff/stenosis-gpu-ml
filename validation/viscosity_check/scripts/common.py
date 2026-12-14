"""Workbook/CSV I/O only; no viscosity calculations live here."""
from pathlib import Path
import csv
import hashlib
import math
import unicodedata

from openpyxl import load_workbook

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT.parent / "Figure_1A_Graph_Data.xlsx"
OPENLB = Path("/home/exouser/software/olb-1.9r0")
MODEL_NAMES = ("Newtonian", "Casson", "Carreau–Yasuda")
EXPECTED = (
    "Newtonian viscosity (Pa s)",
    "Casson viscosity (Pa s)",
    "Carreau–Yasuda viscosity (Pa s)",
    "Shear rate (s^-1)",
)


def normalized(name):
    # NFKC handles superscripts; omitting punctuation handles hyphen variants.
    return "".join(c for c in unicodedata.normalize("NFKC", str(name)).casefold()
                   if c.isalnum())


def indices(headers):
    keys = [normalized(x) for x in headers]
    expected = [normalized(x) for x in EXPECTED]
    if len(keys) != 4 or set(keys) != set(expected):
        raise ValueError(f"Unexpected column names: {headers!r}")
    return {label: keys.index(normalized(label)) for label in EXPECTED}


def read_excel(path):
    wb = load_workbook(path, read_only=True, data_only=True)
    try:
        if len(wb.worksheets) != 1:
            raise ValueError(f"Expected one worksheet in {path}")
        content = list(wb.active.iter_rows(values_only=True))
        headers = list(content[0])
        indices(headers)
        rows = [[float(v) for v in row] for row in content[1:]]
        if any(len(row) != 4 or not all(math.isfinite(v) for v in row)
               for row in rows):
            raise ValueError(f"Invalid numeric data in {path}")
        return headers, rows
    finally:
        wb.close()


def read_csv(path):
    with Path(path).open(newline="", encoding="utf-8") as f:
        records = list(csv.reader(f))
    headers = records[0]
    indices(headers)
    return headers, [[float(v) for v in row] for row in records[1:]]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_manifest():
    return {str(p.relative_to(OPENLB)): sha256(p)
            for p in sorted((OPENLB / "src").rglob("*")) if p.is_file()}
