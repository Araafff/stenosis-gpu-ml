"""Step 1: inspect input and record immutable-input provenance."""
import json
import sys
import importlib.metadata
from common import ROOT, REFERENCE, OPENLB, EXPECTED, indices, read_excel, sha256, source_manifest

headers, rows = read_excel(REFERENCE)
ix = indices(headers)
rates = [row[ix[EXPECTED[3]]] for row in rows]
assert len(rows) == 26
assert min(rates) == 0.05 and max(rates) == 500
assert len(set(rates)) == 26
assert all(0.05 <= g <= 500 for g in rates)
source = OPENLB / "src/dynamics/nonNewtonianBGKdynamics.h"
text = source.read_text()
assert "struct CarreauYasuda" in text and "struct Casson" in text
assert "version: '1.9.0'" in (OPENLB / "CITATION.cff").read_text()
report = {
    "reference_path": str(REFERENCE),
    "reference_sha256": sha256(REFERENCE),
    "reference_headers": headers,
    "row_count": len(rows),
    "shear_rates_s_inverse_in_reference_order": rates,
    "paper_path": str(ROOT.parent / "fphys-12-718540.pdf"),
    "paper_sha256": sha256(ROOT.parent / "fphys-12-718540.pdf"),
    "openlb_version": "1.9r0 (CITATION.cff: 1.9.0)",
    "openlb_source_root": str(OPENLB),
    "model_header": str(source),
    "model_header_sha256": sha256(source),
    "python": sys.executable,
    "dependencies": {p: importlib.metadata.version(p)
                     for p in ("openpyxl", "numpy", "matplotlib", "pillow")},
}
(ROOT / "logs/inspection.json").write_text(json.dumps(report, indent=2) + "\n")
(ROOT / "logs/openlb_source_before.json").write_text(
    json.dumps(source_manifest(), indent=2) + "\n")
excerpt = "\n".join(f"{n}: {line}" for n, line in enumerate(text.splitlines(), 1)
                    if 170 <= n <= 230)
(ROOT / "logs/openlb_model_source_excerpt.txt").write_text(excerpt + "\n")
print(json.dumps(report, indent=2))
