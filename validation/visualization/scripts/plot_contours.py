"""Unsmoothed N200 field maps with physical, panel-specific colour scales."""
import argparse
import hashlib
import sys

from field_io import OUTPUT, read_final


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-inputs-only", action="store_true")
    args = parser.parse_args()
    newtonian, cy = read_final("Newtonian"), read_final("Carreau–Yasuda")
    before = {f.source: hashlib.sha256(f.source.read_bytes()).hexdigest() for f in (newtonian, cy)}
    for name, field in (("Newtonian", newtonian), ("Carreau–Yasuda", cy)):
        print(f"{name}: saved N200 {field.speed.shape[1]} x {field.speed.shape[0]}, "
              f"t={field.time_s:g} s; velocity scale [0, {field.speed.max():.10g}] m/s")
    print(f"Saved viscosity log scale: [{cy.viscosity.min():.10g}, {cy.viscosity.max():.10g}] Pa·s")
    if args.check_inputs_only:
        print("Static input compatibility: PASS. No figures generated.")
        return

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize, LogNorm
    from matplotlib.ticker import NullLocator
    from matplotlib.transforms import Bbox
    from PIL import Image
    import numpy as np
    from parula import parula_colormap

    plt.rcParams.update({"font.family": "serif", "font.serif": ["DejaVu Serif"],
                         "font.size": 10.5, "axes.titlesize": 11, "axes.linewidth": .7,
                         "axes.grid": False, "figure.facecolor": "white",
                         "axes.facecolor": "white", "savefig.facecolor": "white",
                         "axes.unicode_minus": True})
    destination = OUTPUT / "figures"
    destination.mkdir(parents=True, exist_ok=True)
    panels = [
        ("newtonian_velocity_magnitude", newtonian, newtonian.speed,
         Normalize(0, float(newtonian.speed.max()), clip=False),
         "Newtonian — Velocity magnitude", r"Speed (m s$^{-1}$)"),
        ("carreau_yasuda_velocity_magnitude", cy, cy.speed,
         Normalize(0, float(cy.speed.max()), clip=False),
         "Carreau–Yasuda — Velocity magnitude", r"Speed (m s$^{-1}$)"),
        ("carreau_yasuda_dynamic_viscosity", cy, cy.viscosity,
         LogNorm(float(cy.viscosity.min()), float(cy.viscosity.max()), clip=False),
         "Carreau–Yasuda — Dynamic viscosity", "Dynamic viscosity (Pa·s)"),
    ]
    axes_to_audit = []
    cmap = parula_colormap()

    def draw(fig, panel, bottom_inch, letter=""):
        _, field, values, norm, title, label = panel
        width, height = fig.get_size_inches()
        left, channel_width = .65, 9.5
        channel_height = channel_width * (field.y_mm[-1]-field.y_mm[0]) / (field.x_mm[-1]-field.x_mm[0])
        ax = fig.add_axes([left/width, bottom_inch/height, channel_width/width, channel_height/height])
        # Every saved node is used. Nearest shading performs no smoothing,
        # interpolation, cropping, averaging, or replacement by mu(g).
        mesh = ax.pcolormesh(field.x_mm, field.y_mm, values, shading="nearest",
                             norm=norm, cmap=cmap, rasterized=True, antialiased=False)
        np.testing.assert_array_equal(np.asarray(mesh.get_array()).reshape(values.shape), values)
        assert not np.ma.getmaskarray(mesh.get_array()).any()
        assert norm.vmin == float(values.min()) and norm.vmax == float(values.max())
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlim(field.x_mm[0], field.x_mm[-1])
        ax.set_ylim(field.y_mm[0], field.y_mm[-1])
        ax.set_xlabel("x (mm)", labelpad=2)
        ax.set_ylabel("y (mm)", labelpad=3)
        ax.set_yticks([0, 1.5, 3], labels=["0", "1.5", "3"])
        ax.set_xticks(np.arange(0, 31, 5))
        ax.tick_params(labelsize=10, length=3, pad=3)
        ax.grid(False, which="both")
        ax.set_title(letter+title, loc="left", pad=7)
        cax = fig.add_axes([10.43/width, bottom_inch/height, .15/width, channel_height/height])
        bar = fig.colorbar(mesh, cax=cax, orientation="vertical")
        if isinstance(norm, LogNorm):
            ticks = [v for v in (.005, .01, .02, .04, .08, .15, .3) if norm.vmin <= v <= norm.vmax]
            cax.set_title("Log", fontsize=9, pad=6)
        else:
            ticks = np.linspace(norm.vmin, norm.vmax, 5)
        bar.set_ticks(ticks, labels=[f"{v:.4g}" for v in ticks])
        bar.ax.yaxis.set_minor_locator(NullLocator())
        bar.ax.tick_params(labelsize=9.5, length=2.5, pad=3)
        bar.set_label(label, fontsize=10, labelpad=9)
        cax.grid(False, which="both")
        axes_to_audit.append((fig, ax, cax))

    def save(fig, name):
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        labels = []
        for owner, ax, cax in axes_to_audit:
            if owner is not fig:
                continue
            bounds = ax.get_window_extent(renderer)
            assert abs(bounds.width/bounds.height-10) < 1e-9
            for current in (ax, cax):
                labels.extend([current.xaxis.label, current.yaxis.label,
                               current.title, current._left_title, *current.get_xticklabels(),
                               *current.get_yticklabels()])
            assert not any(line.get_visible() for line in ax.get_xgridlines()+ax.get_ygridlines())
        canvas = Bbox.from_extents(-1, -1, fig.bbox.width+1, fig.bbox.height+1)
        visible_labels = []
        for artist in labels+fig.texts:
            if not artist.get_visible() or not artist.get_text():
                continue
            box = artist.get_window_extent(renderer)
            if not canvas.fully_contains(box.x0, box.y0) or not canvas.fully_contains(box.x1, box.y1):
                raise RuntimeError(f"Clipped label in {name}: {artist.get_text()}")
            visible_labels.append((artist, box))
        for index, (artist, box) in enumerate(visible_labels):
            for other, other_box in visible_labels[index+1:]:
                if artist is not other and box.overlaps(other_box):
                    raise RuntimeError(f"Overlapping labels in {name}: {artist.get_text()} / {other.get_text()}")
        # User preference: save PNG only.
        path = destination / f"{name}.png"
        fig.savefig(path, dpi=300, facecolor="white")
        print(f"Saved: {path}")
        with Image.open(destination/f"{name}.png") as png:
            assert all(abs(value-300)<.01 for value in png.info.get("dpi", (0, 0)))
        plt.close(fig)

    for panel in panels:
        fig = plt.figure(figsize=(12, 2.15))
        draw(fig, panel, .62)
        save(fig, panel[0])
    fig = plt.figure(figsize=(12, 5.9))
    for panel, bottom, letter in zip(panels, (4.4, 2.65, .9), ("(a) ", "(b) ", "(c) ")):
        draw(fig, panel, bottom, letter)
    fig.text(.5, .025, "Velocity panels use different physical colour scales.",
             ha="center", va="bottom", fontsize=10)
    save(fig, "combined_channel_contours")
    assert all(hashlib.sha256(path.read_bytes()).hexdigest()==digest for path,digest in before.items())
    print("Figure changes: parula; separate physical velocity scales; logarithmic viscosity scale;")
    print("compact 10:1 physical channels; all N200 nodes and both ends retained without smoothing.")
    print(f"Replaced 4 PNGs (300 dpi; PNG only) in: {destination}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, AssertionError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
