"""Step 5: reopen saved data and independently evaluate the paper equations."""
import csv
import json
import numpy as np
from openpyxl import load_workbook
from common import (ROOT, REFERENCE, EXPECTED, MODEL_NAMES, indices, read_excel,
                    read_csv, sha256, source_manifest)

RTOL, ATOL = 1e-10, 1e-12
inspection = json.loads((ROOT / "logs/inspection.json").read_text())
assert sha256(REFERENCE) == inspection["reference_sha256"]
assert sha256(ROOT.parent / "fphys-12-718540.pdf") == inspection["paper_sha256"]
before = json.loads((ROOT / "logs/openlb_source_before.json").read_text())
assert source_manifest() == before, "Installed OpenLB source changed"
headers, reference_rows = read_excel(REFERENCE)
ix = indices(headers)
reference = np.asarray(reference_rows, dtype=float)
g = reference[:, ix[EXPECTED[3]]]
assert len(g) == 26 and g.min() == 0.05 and g.max() == 500

# Independent Python equations with the paper constants, no OpenLB calls.
paper = {
    EXPECTED[0]: np.full_like(g, 0.0035),
    EXPECTED[1]: (np.sqrt(0.0035) + np.sqrt(0.004 / g)) ** 2,
    EXPECTED[2]: 0.0035 + (0.16 - 0.0035) *
                 (1.0 + (8.2 * g) ** 0.64) ** ((0.2128 - 1.0) / 0.64),
}
raw_headers, raw_rows = read_csv(ROOT / "results/openlb_raw.csv")
raw_ix = indices(raw_headers)
raw_ordered = np.asarray([[row[raw_ix[label]] for label in EXPECTED]
                          for row in raw_rows])
crosschecks, saved = [], {}
for filename, reader in (("computed_viscosity.csv", read_csv),
                         ("computed_viscosity.xlsx", read_excel)):
    current_headers, rows = reader(ROOT / "results" / filename)
    assert current_headers == headers, f"Headers/order differ in {filename}"
    values = np.asarray(rows, dtype=float)
    assert values.shape == reference.shape == (26, 4)
    assert np.array_equal(values[:, ix[EXPECTED[3]]], g), "Shear rates/order differ"
    assert np.all(np.isfinite(values)), "Missing/non-finite values"
    for label, name in zip(EXPECTED[:3], MODEL_NAMES):
        actual = values[:, ix[label]]
        expected = paper[label]
        assert np.all(actual >= 0), f"Negative {name} viscosity"
        if label == EXPECTED[0]:
            assert np.all(actual == 0.0035), "Newtonian is not constant at 0.0035"
        else:
            assert np.all(np.diff(actual[np.argsort(g)]) < 0), f"{name} not decreasing"
        np.testing.assert_allclose(actual, expected, rtol=RTOL, atol=ATOL)
        error = np.abs(actual - expected)
        crosschecks.append({"file": filename, "model": name,
                            "maximum_absolute_error_Pa_s": float(error.max()),
                            "maximum_relative_error": float((error / expected).max()),
                            "passed": True})
    current_ordered = values[:, [ix[label] for label in EXPECTED]]
    if filename.endswith(".csv"):
        assert np.array_equal(current_ordered, raw_ordered), "CSV lost C++ precision"
    else:
        np.testing.assert_allclose(current_ordered, raw_ordered, rtol=1e-15, atol=1e-17)
    saved[filename] = values

# Inspect the saved Excel container, including cell types and default formatting.
wb = load_workbook(ROOT / "results/computed_viscosity.xlsx", data_only=False)
assert len(wb.worksheets) == 1
ws = wb.active
assert ws.max_row == 27 and ws.max_column == 4
assert not ws._charts and not ws._images and not ws.tables
assert not ws.merged_cells.ranges and not len(ws.conditional_formatting)
for row in ws.iter_rows():
    for cell in row:
        assert not cell.has_style, "Excel has non-default formatting"
        if cell.row > 1:
            assert cell.data_type == "n" and isinstance(cell.value, (int, float))
wb.close()

summary = []
for label, name in zip(EXPECTED[:3], MODEL_NAMES):
    difference = saved["computed_viscosity.csv"][:, ix[label]] - reference[:, ix[label]]
    summary.append({"model": name,
                    "MAE (Pa s)": float(np.mean(np.abs(difference))),
                    "RMSE (Pa s)": float(np.sqrt(np.mean(difference ** 2))),
                    "maximum absolute difference (Pa s)": float(np.max(np.abs(difference)))})
with (ROOT / "results/comparison_summary.csv").open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=list(summary[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(summary)
report = {
    "status": "PASS", "row_count": 26,
    "reference_headers_and_row_order_preserved": True,
    "all_shear_rates_exactly_preserved": True,
    "finite_nonnegative_viscosities": True,
    "newtonian_constant_Pa_s": 0.0035,
    "both_nonnewtonian_models_strictly_decrease_with_shear_rate": True,
    "plain_single_sheet_numeric_excel": True,
    "reference_sha256_unchanged": True,
    "paper_sha256_unchanged": True,
    "openlb_source_files_unchanged": len(before),
    "csv_preserves_original_cpp_precision": True,
    "rtol": RTOL, "atol_Pa_s": ATOL,
    "independent_equation_crosschecks": crosschecks,
    "digitized_reference_comparison_primary_file": "computed_viscosity.csv",
    "digitized_reference_comparisons": summary,
    "limitations": "Digitized graph values are approximate, including overlapping symbols. "
                   "Reference Newtonian=0.0034 Pa s; exact paper constant=0.0035 Pa s. "
                   "Neither reference data nor parameters were fitted or altered. "
                   "This validates viscosity laws only; flow verification is separate.",
}
(ROOT / "results/validation_report.json").write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(report, indent=2))
