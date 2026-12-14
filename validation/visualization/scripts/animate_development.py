"""Animate only genuine saved full 2D physical-time velocity snapshots."""
import argparse
import sys

from field_io import OUTPUT, transient_frames


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-inputs-only", action="store_true")
    args = parser.parse_args()
    frames, vtk_fields = transient_frames()
    path = OUTPUT / "animations/carreau_yasuda_velocity_development.gif"
    if not frames:
        print("GIF generated: NO.")
        print("No chronological intermediate 2D physical velocity fields are saved for Carreau–Yasuda N200.")
        print(f"VTK array names found: {', '.join(sorted(vtk_fields)) or '(none)'}. "
              "Geometry indices are not physical velocity time snapshots.")
        print("A physical transient GIF requires additional simulation output. "
              "No simulations are rerun and no intermediate fields are fabricated.")
        print(f"Animation output directory: {path.parent}")
        if path.exists():
            print(f"Existing GIF was not regenerated: {path}")
        return
    times = [f.time_s for f in frames]
    print(f"Validated {len(frames)} genuine 2D frames at physical times: {times} s")
    if args.check_inputs_only:
        print("Animation input compatibility: PASS. No GIF generated in check mode.")
        return

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter
    from matplotlib.colors import Normalize
    from matplotlib.ticker import MaxNLocator

    plt.rcParams.update({"font.family": "serif", "font.serif": ["DejaVu Serif"],
                         "font.size": 11, "axes.grid": False, "figure.facecolor": "white"})
    fig = plt.figure(figsize=(12, 3.1))
    ax = fig.add_axes([.085, .45, .88, .36])
    norm = Normalize(0, max(float(frame.speed.max()) for frame in frames))
    first = frames[0]
    mesh = ax.pcolormesh(first.x_mm, first.y_mm, first.speed, shading="nearest", cmap="viridis", norm=norm)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(first.x_mm[0], first.x_mm[-1]); ax.set_ylim(first.y_mm[0], first.y_mm[-1])
    ax.set_xlabel("x (mm)"); ax.set_ylabel("y (mm)"); ax.grid(False, which="both")
    title = ax.set_title("")
    bar = fig.colorbar(mesh, cax=fig.add_axes([.085, .20, .88, .055]), orientation="horizontal")
    bar.set_label(r"Velocity magnitude (m s$^{-1}$)")
    bar.locator = MaxNLocator(nbins=6); bar.update_ticks()

    def update(i):
        frame = frames[i]
        mesh.set_array(frame.speed)
        title.set_text(f"Carreau–Yasuda — N200, t = {frame.time_s:g} s")
        return mesh, title

    # One frame per actual saved time, in chronological order. No temporal
    # interpolation; animation playback is not a claim of real-time speed.
    animation = FuncAnimation(fig, update, frames=len(frames), blit=False, repeat=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    animation.save(path, writer=PillowWriter(fps=5), dpi=150)
    plt.close(fig)
    print(f"GIF generated: YES. Saved: {path}")
    print("Playback: 5 saved frames/s; physical time is shown on each frame.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, AssertionError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
