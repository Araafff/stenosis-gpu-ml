"""Round-trip numeric CSV I/O and plain single-sheet Excel tables."""
import csv
import hashlib
import numpy as np
import pandas as pd
from openpyxl import Workbook, load_workbook

TEXT_COLUMNS = {"station", "wall", "section", "quantity", "unit", "backend"}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path):
    with path.open(newline="") as stream:
        headers = next(csv.reader(stream))
    # Python float conversion preserves every saved round-trip decimal value.
    def number(value):
        if value in ("True", "False"):
            return 1.0 if value == "True" else 0.0
        return float(value)
    return pd.read_csv(path, converters={h: number for h in headers if h not in TEXT_COLUMNS},
                       keep_default_na=False)


def write_table(frame, stem):
    frame.to_csv(stem.with_suffix(".csv"), index=False, float_format="%.17g")
    wb = Workbook()
    ws = wb.active
    ws.title = "Comparison"
    ws.append(list(frame.columns))
    for row in frame.itertuples(index=False, name=None):
        ws.append(list(row))
    wb.save(stem.with_suffix(".xlsx"))
    wb.close()


def reopen_table(stem):
    frame = read_csv(stem.with_suffix(".csv"))
    wb = load_workbook(stem.with_suffix(".xlsx"), data_only=False)
    assert len(wb.worksheets) == 1
    ws = wb.active
    contents = list(ws.values)
    assert list(contents[0]) == list(frame.columns) and len(contents)-1 == len(frame)
    assert not ws._charts and not ws.tables
    assert all(not cell.has_style and cell.data_type != "f" for row in ws for cell in row)
    excel = pd.DataFrame(contents[1:], columns=contents[0])
    for name in frame:
        if name in TEXT_COLUMNS:
            assert frame[name].tolist() == excel[name].tolist()
        else:
            assert np.isfinite(frame[name]).all()
            np.testing.assert_allclose(frame[name], excel[name].astype(float), rtol=5e-15, atol=1e-17)
    wb.close()
    return frame
