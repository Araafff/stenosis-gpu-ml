"""Plot only saved comparison data; never regenerate numerical/reference values."""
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
from PIL import Image
from io_utils import read_csv, sha256


def main():
    paths = [ROOT / f"results/N200/{name}_comparison.csv" for name in ("velocity", "viscosity", "shear_rate")]
    paths.append(ROOT / "results/grid_convergence_summary.csv")
    hashes = {str(path): sha256(path) for path in paths}
    velocity, viscosity, shear, grid = [read_csv(path) for path in paths]
    plt.rcParams.update({"font.family": "serif", "font.serif": ["DejaVu Serif"],
        "font.size": 11, "axes.labelsize": 12, "xtick.labelsize": 10,
        "ytick.labelsize": 10, "figure.facecolor": "white", "axes.facecolor": "white",
        "axes.grid": False, "axes.linewidth": .8, "pdf.fonttype": 42,
        "ps.fonttype": 42, "mathtext.fontset": "dejavuserif",
        "xtick.direction": "out", "ytick.direction": "out"})
    audit = {"input_hashes": hashes, "figures": {}}

    def prepare():
        fig, ax = plt.subplots(figsize=(7.5, 5))
        fig.subplots_adjust(left=.15, right=.97, bottom=.16, top=.96)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(False, which="both", axis="both")
        return fig, ax

    def save(fig, ax, name, assignment):
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        xlabels = [t.label1 for t in ax.xaxis.get_major_ticks() if ax.get_xlim()[0] <= t.get_loc() <= ax.get_xlim()[1]]
        ylabels = [t.label1 for t in ax.yaxis.get_major_ticks() if ax.get_ylim()[0] <= t.get_loc() <= ax.get_ylim()[1]]
        for artist in (ax.xaxis.label, ax.yaxis.label, ax.get_legend(), *xlabels, *ylabels):
            if artist is None or not artist.get_visible():
                continue
            box = artist.get_window_extent(renderer)
            assert box.x0 >= 0 and box.y0 >= 0 and box.x1 <= fig.bbox.x1 and box.y1 <= fig.bbox.y1, f"Clipped label in {name}: {artist}"
        assert not any(line.get_visible() for line in ax.get_xgridlines()+ax.get_ygridlines())
        png, pdf = [ROOT / f"figures/{name}.{suffix}" for suffix in ("png", "pdf")]
        fig.savefig(png, dpi=300, facecolor="white")
        fig.savefig(pdf, facecolor="white")
        with Image.open(png) as im:
            assert im.size == (2250, 1500)
            assert all(abs(d-300)<.01 for d in im.info["dpi"])
            assignment.update(png_pixels=im.size, requested_dpi=300, encoded_dpi=im.info["dpi"])
        audit["figures"][name] = assignment
        plt.close(fig)
        print(f"Saved {png}\nSaved {pdf}")

    for frame, exact_key, numerical_key, name, ylabel in (
        (velocity, "reference_velocity_m_per_s", "OpenLB_velocity_m_per_s", "velocity_profile_comparison", "Velocity, u (m/s)"),
        (viscosity, "reference_dynamic_viscosity_Pa_s", "OpenLB_dynamic_viscosity_Pa_s", "viscosity_profile_comparison", "Dynamic viscosity (Pa s)"),
        (shear, "reference_shear_rate_per_s", "OpenLB_shear_rate_per_s", "shear_rate_profile_comparison", r"Shear rate (s$^{-1}$)"),
    ):
        fig, ax = prepare()
        x, exact, numerical = [frame[column].to_numpy() for column in ("y_over_H", exact_key, numerical_key)]
        line, = ax.plot(x, numerical, color="#0072B2", linestyle=":", marker=None,
                        linewidth=1.8, zorder=2, label="Present study — OpenLB")
        samples = np.unique(np.linspace(0, len(x)-1, 21, dtype=int))
        markers, = ax.plot(x[samples], exact[samples], color="#D55E00", linestyle="None",
                           marker="o", markersize=5.5, markerfacecolor="white", markeredgewidth=1.2,
                           zorder=3, clip_on=False, label="Independent 1D reference")
        assert line.get_marker() in (None, "None", "") and line.get_linestyle() == ":"
        assert markers.get_linestyle() == "None" and markers.get_markerfacecolor() == "white"
        assert markers.get_zorder() > line.get_zorder()
        np.testing.assert_array_equal(line.get_ydata(), numerical)
        np.testing.assert_array_equal(markers.get_ydata(), exact[samples])
        ax.set_xlim(0, 1)
        ax.set_ylim(0, max(exact.max(), numerical.max())*1.12)
        ax.set_xticks(np.linspace(0, 1, 6))
        ax.set_xlabel("Normalized channel position, y/H", labelpad=9)
        ax.set_ylabel(ylabel, labelpad=10)
        location = {"velocity_profile_comparison":"lower center",
                    "viscosity_profile_comparison":"upper right",
                    "shear_rate_profile_comparison":"upper center"}[name]
        ax.legend(handles=[markers, line], frameon=False, fontsize=9.5, loc=location, handlelength=2.5)
        save(fig, ax, name, {"reference": "hollow markers only", "OpenLB": "dotted line only",
                           "numerical_samples": len(x), "reference_marker_samples": len(samples),
                           "reference_sample_indices": samples.tolist(), "reference_above_line": True})

    fig, ax = prepare()
    fig.subplots_adjust(top=.79)
    series = [
        ("Velocity L2", grid.velocity_relative_L2_error, "#0072B2", "o"),
        ("Mean velocity", grid.mean_velocity_relative_error, "#56B4E9", "s"),
        ("Shear-rate L2", grid.shear_rate_relative_L2_error, "#E69F00", "^"),
        ("Viscosity L2", grid.viscosity_relative_L2_error, "#CC79A7", "D"),
        ("Interior pressure gradient", grid.pressure_gradient_relative_error, "#D55E00", "v"),
        ("WSS (maximum of walls)", np.maximum(grid.bottom_WSS_relative_error, grid.top_WSS_relative_error), "#009E73", "P"),
        ("Mass imbalance", grid.mass_imbalance, "#666666", "X"),
    ]
    for label, error, color, marker in series:
        assert np.all(np.asarray(error) > 0)
        ax.plot(grid.N, 100*np.asarray(error), color=color, marker=marker, markerfacecolor="white",
                markersize=4.5, linewidth=1.2, label=label)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks([50, 100, 200])
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.set_xlim(45, 225)
    ax.set_xlabel("Lattice intervals across channel height, N", labelpad=9)
    ax.set_ylabel("Relative error (%)", labelpad=10)
    ax.legend(frameon=False, ncol=2, fontsize=8.5, loc="lower left", bbox_to_anchor=(0, 1.02),
              handlelength=2, columnspacing=1.8, borderaxespad=0)
    save(fig, ax, "grid_refinement_errors", {"series": [s[0] for s in series],
                                          "resolutions": grid.N.tolist(), "no_order_assumed": True})
    assert hashes == {str(path): sha256(path) for path in paths}
    audit["saved_data_unchanged"] = True
    (ROOT / "logs/plot_audit.json").write_text(json.dumps(audit, indent=2)+"\n")


if __name__ == "__main__":
    main()
