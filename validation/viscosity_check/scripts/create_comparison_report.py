"""Compare saved data by shear rate; independently check the README equations.

Run from any directory:
  conda run -n farzana --no-capture-output env PYTHONDONTWRITEBYTECODE=1 \
    python /home/exouser/project/validation/viscosity_check/scripts/create_comparison_report.py

Only figures/viscosity_comparison.txt is written. No OpenLB executable or
plotting script is run, and no computed data are regenerated or replaced.
"""
import math
import re
from collections import defaultdict
from pathlib import Path

from common import (ROOT, REFERENCE, EXPECTED, MODEL_NAMES, indices,
                    read_csv, read_excel, sha256)

COMPUTED = ROOT / "results/computed_viscosity.csv"
README = ROOT / "README.md"
OUTPUT = ROOT / "figures/viscosity_comparison.txt"
RTOL, ATOL = 1e-10, 1e-12


def table(headers, rows):
    widths = [max(len(header), *(len(row[i]) for row in rows))
              for i, header in enumerate(headers)]
    return "\n".join([
        " | ".join(h.ljust(w) for h, w in zip(headers, widths)),
        "-+-".join("-" * w for w in widths),
        *(" | ".join(value.rjust(w) for value, w in zip(row, widths))
          for row in rows),
    ])


def group_by_rate(headers, rows):
    """Keep every row, including duplicates, until matching is validated."""
    ix = indices(headers)
    grouped = defaultdict(list)
    for sheet_row, row in enumerate(rows, 2):
        if len(row) != 4 or not all(math.isfinite(v) for v in row):
            raise ValueError(f"Missing/non-finite numeric values at row {sheet_row}")
        g = row[ix[EXPECTED[3]]]
        if g <= 0:
            raise ValueError(f"Non-positive shear rate {g!r} at row {sheet_row}")
        grouped[g].append((sheet_row, {label: row[ix[label]] for label in EXPECTED[:3]}))
    return grouped


def rate_text(g):
    return str(g)  # Shortest round-trip representation; no rounding before matching.


def read_parameters():
    """Read numeric constants from the existing README parameter-table rows."""
    text = README.read_text(encoding="utf-8")
    number = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
    values = {}
    for model, names in (
        ("Newtonian", ("mu",)),
        ("Casson", ("mu_c", "tau_c")),
        ("Carreau–Yasuda", ("mu_0", "mu_inf", "lambda", "a", "n")),
    ):
        rows = [line for line in text.splitlines()
                if line.startswith(f"| {model} |") and all(
                    re.search(r"\b" + re.escape(name) + r"\s*=\s*(" + number + r")", line)
                    for name in names)]
        if len(rows) != 1:
            raise ValueError(f"Cannot uniquely identify README parameter row for {model}")
        for name in names:
            matches = re.findall(r"\b" + re.escape(name) + r"\s*=\s*(" + number + r")", rows[0])
            if len(matches) != 1:
                raise ValueError(f"Cannot uniquely identify README parameter {name}")
            values[name] = float(matches[0])
    return values


def paper_equations(g, p):
    """Independent Python evaluation only for checking the saved CSV values."""
    return (
        p["mu"],
        (math.sqrt(p["mu_c"]) + math.sqrt(p["tau_c"] / g)) ** 2,
        p["mu_inf"] + (p["mu_0"] - p["mu_inf"]) *
        (1.0 + (p["lambda"] * g) ** p["a"]) ** ((p["n"] - 1.0) / p["a"]),
    )


def create_report():
    protected = [REFERENCE, README]
    protected.extend(p for p in (ROOT / "results").iterdir() if p.is_file())
    protected.extend(p for p in (ROOT / "figures").iterdir()
                     if p.is_file() and p.suffix.lower() in (".png", ".pdf"))
    before = {p: sha256(p) for p in protected}
    ref_headers, ref_rows = read_excel(REFERENCE)
    comp_headers, comp_rows = read_csv(COMPUTED)
    reference = group_by_rate(ref_headers, ref_rows)
    present = group_by_rate(comp_headers, comp_rows)
    issues = []
    for name, groups in (("Reference", reference), ("Present study", present)):
        for g, records in sorted(groups.items()):
            if len(records) != 1:
                issues.append(f"{name} duplicate shear rate {rate_text(g)} s^-1: "
                              f"{len(records)} rows, file rows {[r[0] for r in records]}")
    missing = sorted(set(reference) - set(present))
    extra = sorted(set(present) - set(reference))
    issues.extend(f"Missing present-study match for reference shear rate {rate_text(g)} s^-1"
                  for g in missing)
    issues.extend(f"Present-study shear rate absent from reference: {rate_text(g)} s^-1"
                  for g in extra)
    lines = [
        "VISCOSITY COMPARISON REPORT",
        "===========================",
        f"Reference: {REFERENCE}",
        f"Present study (saved OpenLB output): {COMPUTED}",
        f"Equation and parameter source: {README}",
        "Units: physical shear rate in s^-1; dynamic viscosity in Pa s.",
        "",
        "SHEAR-RATE MATCHING",
        "------------------",
        "Rows are joined by exact numeric shear rate, never by row position.",
        "No rounding, tolerance-based matching, interpolation, or row discarding is used.",
        f"Reference rows: {len(ref_rows)}; present-study rows: {len(comp_rows)}.",
        f"Missing present-study shear rates: {len(missing)}.",
        f"Duplicate reference shear rates: {sum(len(v) > 1 for v in reference.values())}.",
        f"Duplicate present-study shear rates: {sum(len(v) > 1 for v in present.values())}.",
        f"Extra present-study shear rates: {len(extra)}.",
    ]
    if issues:
        lines.extend(["Matching status: FAIL", *issues, "",
                      "Equation check: NOT RUN; resolve the matching issues first."])
        text = "\n".join(lines) + "\n"
        OUTPUT.write_text(text, encoding="utf-8")
        if before != {p: sha256(p) for p in protected}:
            raise RuntimeError("A protected data, README, or figure file changed")
        if OUTPUT.read_text(encoding="utf-8") != text:
            raise RuntimeError("Report read-back failed")
        print(f"FAIL: matching diagnostics saved to {OUTPUT}")
        return 1

    rates = sorted(reference)
    lines.extend([
        f"Matching status: PASS; all {len(ref_rows)} reference shear rates have exactly one match.",
        "",
        "COMPARISON WITH DIGITIZED GRAPH READINGS",
        "======================================",
        "Reference values were digitized from Figure 1A and are approximate.",
        "These percentages measure differences from graph readings, including",
        "digitization uncertainty; they are not solely implementation errors.",
        "",
        "Absolute difference = abs(present - reference).",
        "Absolute relative difference (%) = 100 * abs(present - reference) / abs(reference).",
        "Percentages are N/A for zero reference values and are excluded from relative means/maxima.",
        "All calculations use full stored precision; only displayed values are rounded.",
    ])
    for name, label in zip(MODEL_NAMES, EXPECTED[:3]):
        rows, differences, percentages = [], [], []
        for g in rates:
            ref, comp = reference[g][0][1][label], present[g][0][1][label]
            difference = abs(comp - ref)
            percent = 100.0 * difference / abs(ref) if ref != 0 else None
            differences.append(difference)
            if percent is not None:
                percentages.append((g, percent))
            rows.append([rate_text(g), f"{ref:.8f}", f"{comp:.8f}",
                         f"{difference:.8f}", "N/A" if percent is None else f"{percent:.4f}"])
        lines.extend(["", name.upper(), "-" * len(name), table([
            "Shear rate (s^-1)", "Liu et al., digitized (Pa s)", "Present study (Pa s)",
            "Absolute difference (Pa s)", "Absolute relative difference (%)"], rows), "",
            f"Number of matched points: {len(rows)}",
            f"Mean absolute difference (Pa s): {math.fsum(differences) / len(rows):.8f}",
        ])
        if percentages:
            mean = math.fsum(p for _, p in percentages) / len(percentages)
            maximum = max(p for _, p in percentages)
            at_maximum = [g for g, p in percentages if p == maximum]
            maximum_rates = ", ".join(rate_text(g) for g in at_maximum)
            lines.extend([
                f"Mean absolute relative difference (%): {mean:.4f}",
                f"Maximum absolute relative difference (%): {maximum:.4f}",
                f"Shear rate(s) at maximum (s^-1): {maximum_rates}",
            ])
            if len(at_maximum) > 1:
                lines.append(f"The maximum is tied at {len(at_maximum)} shear rates; all are listed.")
        else:
            lines.extend(["Mean absolute relative difference (%): N/A",
                          "Maximum absolute relative difference (%): N/A",
                          "Shear rate(s) at maximum (s^-1): N/A"])

    parameters = read_parameters()
    expected_by_rate = {g: paper_equations(g, parameters) for g in rates}
    lines.extend([
        "", "INDEPENDENT CHECK AGAINST THE EXACT PAPER EQUATIONS",
        "==================================================",
        "This is separate from the comparison with approximate digitized graph readings.",
        "Saved present-study values are checked against independent Python equation evaluations.",
        "The OpenLB executable is not rerun, and saved values are not replaced.",
        "Parameters read from the existing README:",
        "  Newtonian: mu = " + str(parameters["mu"]) + " Pa s.",
        "  Casson: mu = (sqrt(mu_c) + sqrt(tau_c/g))^2; mu_c = " +
        str(parameters["mu_c"]) + " Pa s; tau_c = " + str(parameters["tau_c"]) + " Pa.",
        "  Carreau–Yasuda: mu = mu_inf + (mu_0-mu_inf)*(1+(lambda*g)^a)^((n-1)/a).",
        "  mu_0 = {mu_0} Pa s; mu_inf = {mu_inf} Pa s; lambda = {lambda} s; a = {a}; n = {n}.".format(**parameters),
        "Tolerance: rtol = 1e-10; atol = 1e-12 Pa s.",
        "Pointwise pass criterion: abs(saved - equation) <= atol + rtol * abs(equation).",
        "Relative difference uses abs(equation) as its denominator, not digitized values.",
        "Scientific notation below retains floating-point residuals hidden by fixed decimals.",
        "",
    ])
    equation_rows, all_passed = [], True
    for model_index, (name, label) in enumerate(zip(MODEL_NAMES, EXPECTED[:3])):
        absolute_errors, relative_errors, passed = [], [], True
        for g in rates:
            exact = expected_by_rate[g][model_index]
            actual = present[g][0][1][label]
            error = abs(actual - exact)
            absolute_errors.append(error)
            relative_errors.append(error / abs(exact))
            passed = passed and math.isfinite(exact) and error <= ATOL + RTOL * abs(exact)
        all_passed = all_passed and passed
        equation_rows.append([name, str(len(rates)), f"{max(absolute_errors):.8e}",
                              f"{max(relative_errors):.8e}",
                              f"{100.0 * max(relative_errors):.4e}",
                              "PASS" if passed else "FAIL"])
    lines.extend([table([
        "Model", "Points", "Max absolute difference (Pa s)",
        "Max relative difference (fraction)", "Max relative difference (%)", "Status"
    ], equation_rows), "", f"Overall equation check: {'PASS' if all_passed else 'FAIL'}.",
        "", "Existing data files and PNG/PDF figures were preserved unchanged.",
        "Reproduce:",
        "  conda run -n farzana --no-capture-output env PYTHONDONTWRITEBYTECODE=1 python " + str(Path(__file__).resolve()),
    ])
    if before != {p: sha256(p) for p in protected}:
        raise RuntimeError("A protected data, README, or figure file changed")
    text = "\n".join(lines) + "\n"
    OUTPUT.write_text(text, encoding="utf-8")
    if OUTPUT.read_text(encoding="utf-8") != text:
        raise RuntimeError("Report read-back failed")
    print(f"Equation check: {'PASS' if all_passed else 'FAIL'} ({len(rates)} points per model).")
    print(f"Saved and reopened: {OUTPUT}")
    print("Data files and existing figures are unchanged.")
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(create_report())
