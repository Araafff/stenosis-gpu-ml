"""Step 6: plot reference Excel and SAVED OpenLB data, without recomputation."""
import json
import os
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[1]
os.environ["MPLCONFIGDIR"] = str(TASK_ROOT / "build/matplotlib")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, NullFormatter
import numpy as np
from PIL import Image

from common import ROOT, REFERENCE, EXPECTED, MODEL_NAMES, indices, read_excel, read_csv, sha256


def main():
    csv_path = ROOT / "results/computed_viscosity.csv"
    inputs = [REFERENCE, csv_path, ROOT / "results/computed_viscosity.xlsx",
              ROOT / "results/openlb_raw.csv"]
    hashes_before = {str(p): sha256(p) for p in inputs}
    ref_headers, ref_rows = read_excel(REFERENCE)
    comp_headers, comp_rows = read_csv(csv_path)
    assert comp_headers == ref_headers
    ref_ix, comp_ix = indices(ref_headers), indices(comp_headers)
    reference, computed = np.asarray(ref_rows), np.asarray(comp_rows)
    ref_g = reference[:, ref_ix[EXPECTED[3]]]
    comp_g = computed[:, comp_ix[EXPECTED[3]]]
    assert len(ref_g) == len(comp_g) == 26
    assert np.array_equal(ref_g, comp_g)
    ref_mask = (ref_g >= 0.05) & (ref_g <= 500.)
    comp_mask = (comp_g >= 0.05) & (comp_g <= 500.)
    # Sort only drawing order for lines. The saved files are never rewritten.
    comp_order = np.flatnonzero(comp_mask)[np.argsort(comp_g[comp_mask])]
    styles = [
        (MODEL_NAMES[0], "#0072B2", "o"),
        (MODEL_NAMES[1], "#D55E00", "s"),
        (MODEL_NAMES[2], "#009E73", "^"),
    ]
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["DejaVu Serif"],
        "font.size": 11, "axes.labelsize": 12,
        "figure.facecolor": "white", "axes.facecolor": "white",
        "axes.grid": False, "axes.linewidth": 0.8,
        "xtick.direction": "out", "ytick.direction": "out",
        "xtick.labelsize": 10, "ytick.labelsize": 10,
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "mathtext.fontset": "dejavuserif",
    })
    fig, ax = plt.subplots(figsize=(7.5, 5.0))
    fig.subplots_adjust(left=0.135, right=0.97, bottom=0.15, top=0.97)
    study_handles, audit_models = [], []
    for label, (name, color, marker) in zip(EXPECTED[:3], styles):
        line, = ax.plot(comp_g[comp_order], computed[comp_order, comp_ix[label]],
                        color=color, linestyle=":", linewidth=1.8,
                        marker=None, zorder=2, label=f"{name} — Present study")
        markers, = ax.plot(ref_g[ref_mask], reference[ref_mask, ref_ix[label]],
                           color=color, linestyle="None", marker=marker,
                           markersize=6, markerfacecolor="white",
                           markeredgecolor=color, markeredgewidth=1.2,
                           zorder=3, clip_on=False, rasterized=False,
                           label=f"{name} — Liu et al. (2021)")
        assert line.get_linestyle() == ":"
        assert line.get_marker() in (None, "None", "", " ")
        assert markers.get_linestyle() == "None"
        assert markers.get_marker() == marker
        assert markers.get_markerfacecolor() == "white"
        assert markers.get_markeredgecolor() == line.get_color() == color
        assert markers.get_markersize() == 6 and markers.get_markeredgewidth() == 1.2
        assert markers.get_zorder() > line.get_zorder()
        assert len(markers.get_xdata()) == 26
        assert np.array_equal(line.get_ydata(), computed[comp_order, comp_ix[label]])
        assert np.array_equal(markers.get_ydata(), reference[ref_mask, ref_ix[label]])
        study_handles.extend([markers, line])
        audit_models.append({"model": name, "color": color,
                             "computed_line_points": len(comp_order),
                             "computed_linestyle": line.get_linestyle(),
                             "reference_markers": int(ref_mask.sum()),
                             "reference_marker_shape": marker,
                             "reference_marker_facecolor": markers.get_markerfacecolor(),
                             "reference_marker_size": markers.get_markersize(),
                             "reference_marker_edgewidth": markers.get_markeredgewidth(),
                             "reference_markers_above_computed_curves": True,
                             "line_has_markers": False,
                             "reference_has_connecting_lines": False})
    legend = ax.legend(handles=study_handles, loc="upper right",
                       frameon=False, fontsize=9.5, handlelength=2.2,
                       handletextpad=0.65, borderaxespad=0.7, labelspacing=0.45)
    assert len(legend.get_texts()) == 6
    assert [text.get_text() for text in legend.get_texts()] == [
        f"{name} — {study}" for name in MODEL_NAMES
        for study in ("Liu et al. (2021)", "Present study")]
    ax.set_xscale("log")
    ax.set_xlim(0.05, 500.)
    ax.set_ylim(0., 0.12)
    ax.set_xlabel(r"Shear rate (s$^{-1}$)", labelpad=9)
    ax.set_ylabel("Dynamic viscosity (Pa s)", labelpad=10)
    ax.set_xticks([0.05, 0.1, 1., 10., 100., 500.],
                  ["0.05", "0.1", "1", "10", "100", "500"])
    ax.xaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10)))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_yticks(np.arange(0, 0.121, 0.02))
    ax.grid(False, which="both", axis="both")
    ax.tick_params(which="major", length=4, width=0.8)
    ax.tick_params(which="minor", length=2.2, width=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    # Check that labels and legend stay entirely on the canvas.
    for item in (ax.xaxis.label, ax.yaxis.label, legend,
                 *ax.get_xticklabels(), *ax.get_yticklabels()):
        bbox = item.get_window_extent(renderer)
        assert bbox.x0 >= 0 and bbox.y0 >= 0
        assert bbox.x1 <= fig.bbox.x1 and bbox.y1 <= fig.bbox.y1
    assert ax.get_xscale() == "log" and ax.get_yscale() == "linear"
    assert not any(gl.get_visible() for gl in ax.get_xgridlines() + ax.get_ygridlines())
    png_path = ROOT / "figures/figure1a_comparison.png"
    pdf_path = ROOT / "figures/figure1a_comparison.pdf"
    fig.savefig(png_path, dpi=300, facecolor="white")
    fig.savefig(pdf_path, facecolor="white", metadata={
        "Title": "Viscosity-law comparison with Liu et al. (2021)",
        "Subject": "Liu et al. (2021) reference markers and saved present-study dotted lines",
    })
    with Image.open(png_path) as im:
        dpi = im.info.get("dpi")
        dimensions = im.size
        assert dimensions == (2250, 1500)
        assert dpi is not None and all(abs(d - 300) < 0.01 for d in dpi)
    assert hashes_before == {str(p): sha256(p) for p in inputs}
    audit = {"status": "PASS", "reference_data_source": str(REFERENCE),
             "computed_data_source": str(csv_path),
             "no_viscosity_regeneration": True, "input_hashes_unchanged": hashes_before,
             "x_scale": "log", "x_limits_s_inverse": [0.05, 500.],
             "y_scale": "linear", "y_limits_Pa_s": [0., 0.12],
             "grid_visible_major_or_minor": False,
             "font": "DejaVu Serif", "models": audit_models,
             "legend_entries": [text.get_text() for text in legend.get_texts()],
             "labels_and_legend_within_canvas": True,
             "png_pixels": dimensions, "png_requested_dpi": 300,
             "png_recorded_dpi": dpi,
             "png_dpi_note": "PNG stores integer pixels/metre; 300 dpi is encoded as 299.9994.",
             "pdf_uses_vector_lines_and_points": True}
    (ROOT / "logs/plot_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps(audit, indent=2))
    print(f"Saved {png_path}\nSaved {pdf_path}")
    plt.close(fig)


if __name__ == "__main__":
    main()
