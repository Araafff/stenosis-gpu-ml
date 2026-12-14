"""Step 4: package original C++ numerical output; never evaluate viscosity."""
import csv
from openpyxl import Workbook
from common import ROOT, REFERENCE, EXPECTED, indices, normalized, read_excel, sha256

headers, reference_rows = read_excel(REFERENCE)
ref_ix = indices(headers)
raw_path = ROOT / "results/openlb_raw.csv"
with raw_path.open(newline="", encoding="utf-8") as stream:
    records = list(csv.reader(stream))
raw_headers, raw_rows = records[0], records[1:]
raw_ix = indices(raw_headers)
assert len(raw_rows) == len(reference_rows) == 26
assert [float(r[raw_ix[EXPECTED[3]]]) for r in raw_rows] == [
    r[ref_ix[EXPECTED[3]]] for r in reference_rows]
# Keep the C++ decimal strings intact in the CSV; restore exact reference headers/order.
order = [[normalized(h) for h in raw_headers].index(normalized(h)) for h in headers]
output_rows = [[row[i] for i in order] for row in raw_rows]
csv_path = ROOT / "results/computed_viscosity.csv"
with csv_path.open("w", newline="", encoding="utf-8") as stream:
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(headers)
    writer.writerows(output_rows)
wb = Workbook()
ws = wb.active
ws.title = "Computed viscosity"
ws.append(headers)
for row in output_rows:
    ws.append([float(v) for v in row])
xlsx_path = ROOT / "results/computed_viscosity.xlsx"
wb.save(xlsx_path)
wb.close()
print(f"Saved {len(output_rows)} C++ rows with exact reference headers/order.")
for path in (raw_path, csv_path, xlsx_path):
    print(sha256(path), path)
