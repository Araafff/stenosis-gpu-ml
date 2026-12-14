"""Read column by name and export only shear rates, preserving row order."""
import json
from common import ROOT, REFERENCE, EXPECTED, indices, read_excel, sha256

inspection = json.loads((ROOT / "logs/inspection.json").read_text())
assert sha256(REFERENCE) == inspection["reference_sha256"]
headers, rows = read_excel(REFERENCE)
ix = indices(headers)
rates = [r[ix[EXPECTED[3]]] for r in rows]
assert rates == inspection["shear_rates_s_inverse_in_reference_order"]
assert len(rates) == 26
path = ROOT / "build/shear_rates.txt"
path.write_text("".join(format(g, ".17g") + "\n" for g in rates))
(ROOT / "build/reference_headers.json").write_text(json.dumps(headers, ensure_ascii=False) + "\n")
print(f"Exported {len(rates)} exact reference shear rates to {path}; no viscosities exported.")
