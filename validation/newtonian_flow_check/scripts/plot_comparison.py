"""Plot saved comparison tables and grid errors only; no reference regeneration."""
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ["MPLCONFIGDIR"] = str(ROOT / "build/matplotlib")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter
import numpy as np
import pandas as pd
from PIL import Image


def main():
    source_paths = [ROOT / "results/N200/velocity_comparison.csv",
                    ROOT / "results/N200/pressure_comparison.csv",
                    ROOT / "results/grid_convergence_summary.csv"]
    digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    before = {str(p): digest(p) for p in source_paths}
    velocity, pressure, grid = [pd.read_csv(p, float_precision="round_trip") for p in source_paths]
    plt.rcParams.update({"font.family": "serif", "font.serif": ["DejaVu Serif"],
        "font.size": 11, "axes.labelsize": 12, "xtick.labelsize": 10,
        "ytick.labelsize": 10, "figure.facecolor": "white", "axes.facecolor": "white",
        "axes.grid": False, "axes.linewidth": .8, "pdf.fonttype": 42,
        "ps.fonttype": 42, "mathtext.fontset": "dejavuserif",
        "xtick.direction": "out", "ytick.direction": "out"})
    audit = {"input_files_sha256": before, "figures": {}}

    def new_figure():
        fig, ax = plt.subplots(figsize=(7.5, 5.0))
        fig.subplots_adjust(left=.15, right=.97, bottom=.16, top=.96)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(False, which="both", axis="both")
        return fig, ax

    def save(fig, ax, name, assignment):
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        # Matplotlib creates tick artists beyond the displayed limits; those
        # are not rendered and must not be mistaken for clipped visible labels.
        xlabels = [tick.label1 for tick in ax.xaxis.get_major_ticks()
                   if ax.get_xlim()[0] <= tick.get_loc() <= ax.get_xlim()[1]]
        ylabels = [tick.label1 for tick in ax.yaxis.get_major_ticks()
                   if ax.get_ylim()[0] <= tick.get_loc() <= ax.get_ylim()[1]]
        for artist in (ax.xaxis.label, ax.yaxis.label, ax.get_legend(),
                       *xlabels, *ylabels):
            if artist is None or not artist.get_visible():
                continue
            box = artist.get_window_extent(renderer)
            assert box.x0 >= 0 and box.y0 >= 0 and box.x1 <= fig.bbox.x1 and box.y1 <= fig.bbox.y1, f"Clipped label in {name}: {artist}"
        assert not any(line.get_visible() for line in ax.get_xgridlines()+ax.get_ygridlines())
        png, pdf = [ROOT / f"figures/{name}.{suffix}" for suffix in ("png", "pdf")]
        fig.savefig(png, dpi=300, facecolor="white")
        fig.savefig(pdf, facecolor="white", metadata={"Title": name.replace("_", " ")})
        with Image.open(png) as image:
            assert image.size == (2250, 1500)
            assert all(abs(d-300) < .01 for d in image.info["dpi"])
            assignment.update(png_pixels=image.size, requested_dpi=300,
                              encoded_dpi=image.info["dpi"])
        audit["figures"][name] = assignment
        print(f"Saved {png}\nSaved {pdf}")
        plt.close(fig)

    for frame, x_key, exact_key, computed_key, name, xlabel, ylabel in (
        (velocity, "y_over_H", "analytical_velocity_m_per_s", "OpenLB_velocity_m_per_s",
         "velocity_profile_comparison", "Normalized channel position, y/H", "Velocity, u (m/s)"),
        (pressure, "x_m", "analytical_gauge_pressure_Pa", "OpenLB_gauge_pressure_Pa",
         "pressure_profile_comparison", "Streamwise position, x (m)", "Gauge pressure, p (Pa)"),
    ):
        fig, ax = new_figure()
        x, exact, numerical = [frame[k].to_numpy() for k in (x_key, exact_key, computed_key)]
        line, = ax.plot(x, numerical, linestyle=":", marker=None, linewidth=1.8,
                        color="#0072B2", zorder=2, label="Present study — OpenLB")
        # Show 21 actual saved reference samples to keep overlapping curves readable.
        # Every computed sample is retained in the dotted line.
        samples = np.unique(np.linspace(0, len(frame)-1, 21, dtype=int))
        markers, = ax.plot(x[samples], exact[samples], linestyle="None", marker="o",
                           markersize=5.5, markerfacecolor="white", markeredgewidth=1.2,
                           markeredgecolor="#D55E00", color="#D55E00", zorder=3,
                           clip_on=False, label="Analytical solution")
        assert line.get_linestyle() == ":" and line.get_marker() in (None, "None", "")
        assert markers.get_linestyle() == "None" and markers.get_markerfacecolor() == "white"
        assert markers.get_zorder() > line.get_zorder()
        np.testing.assert_array_equal(line.get_ydata(), numerical)
        np.testing.assert_array_equal(markers.get_ydata(), exact[samples])
        ax.set_xlabel(xlabel, labelpad=9)
        ax.set_ylabel(ylabel, labelpad=10)
        ax.set_xlim(x.min(), x.max())
        ax.set_ylim(0, max(exact.max(), numerical.max())*1.10)
        if x_key == "y_over_H":
            ax.set_xticks(np.linspace(0, 1, 6))
        ax.legend(handles=[markers, line], frameon=False, loc="upper right",
                  fontsize=10, handlelength=2.5)
        save(fig, ax, name, {"analytical": "hollow markers only, above numerical line",
                           "present_study": "dotted line only, no markers",
                           "numerical_samples": len(x), "reference_marker_samples": len(samples),
                           "reference_marker_indices": samples.tolist(),
                           "x_scale": "linear", "y_scale": "linear"})

    fig, ax = new_figure()
    errors = [
        ("Velocity L2", grid.relative_L2_velocity_error, "#0072B2", "o"),
        ("Interior pressure gradient", grid.relative_interior_pressure_gradient_error, "#D55E00", "s"),
        ("WSS (maximum of both walls)", np.maximum(grid.relative_bottom_WSS_error,
                                                grid.relative_top_WSS_error), "#009E73", "^"),
        ("Mass imbalance", grid.relative_mass_imbalance, "#CC79A7", "D"),
    ]
    for label, error, color, marker in errors:
        assert np.all(np.asarray(error) > 0), "Log plot requires positive measured errors"
        ax.plot(grid.N, 100*np.asarray(error), color=color, linestyle="-", marker=marker,
                markersize=5, markerfacecolor="white", linewidth=1.3, label=label)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks([50, 100, 200])
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.set_xlim(45, 225)
    ax.set_xlabel("Lattice intervals across channel height, N", labelpad=9)
    ax.set_ylabel("Relative error (%)", labelpad=10)
    ax.legend(frameon=False, fontsize=9.5, loc="upper right", bbox_to_anchor=(.98, .82))
    save(fig, ax, "grid_refinement_errors", {"series": [item[0] for item in errors],
                                          "resolutions": grid.N.tolist(),
                                          "error_values_unmodified": True,
                                          "no_assumed_convergence_order": True})
    assert before == {str(p): digest(p) for p in source_paths}
    audit["input_files_unchanged"] = True
    (ROOT / "logs/plot_audit.json").write_text(json.dumps(audit, indent=2)+"\n")


if __name__ == "__main__":
    main()
