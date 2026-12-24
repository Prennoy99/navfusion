"""Figures and animation for the test drives, drawn from the committed results only.

    python -m navfusion.visualization.plot_results            # both figures and the animation
    python -m navfusion.visualization.plot_results --skip-animation

Needs ``results/`` (written by ``navfusion.evaluation.run_eval``), not the KITTI data.

* ``test_outages.png``  every simulated outage as one dot: the position error when GPS returns.
* ``test_drives.png``   one 30 s outage per test drive: the track and the error over time.
* ``outage.gif``        the 30 s outage on drive 0042, seen from above.

The example runs are always noise seed 0. They are examples, not the best or typical cases; the
first figure shows all runs.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402

from navfusion.data.kitti_loader import TEST_DRIVES  # noqa: E402
from navfusion.visualization import style  # noqa: E402

METHODS = (
    ("dead_reckoning", "Dead reckoning", style.DEAD_RECKONING),
    ("ekf", "EKF", style.EKF),
    ("aided_ekf", "Aided EKF", style.AIDED_EKF),
)
PATTERN_TITLES = {"A": "1-3 s gaps", "B": "10-15 s outages", "C": "30 s outages"}


@dataclass(frozen=True)
class Run:
    """One evaluated run: truth, estimates and outages on the IMU timeline."""

    t: np.ndarray
    truth: np.ndarray  # (N, 3) east, north, yaw
    tracks: dict[str, np.ndarray]  # method -> (N, 3), NaN where there is no estimate
    gps_t: np.ndarray
    gps_pos: np.ndarray
    gps_usable: np.ndarray
    outages: np.ndarray  # (K, 2) start, end [s]

    def error(self, method: str) -> np.ndarray:
        return np.linalg.norm(self.tracks[method][:, :2] - self.truth[:, :2], axis=1)

    def ranges(self) -> list[tuple[int, int]]:
        """Outages as index ranges [start, end). The half-millisecond margin absorbs the
        rounding of the stored single-precision times."""
        return [(int(np.searchsorted(self.t, a - 5e-4)), int(np.searchsorted(self.t, b - 5e-4)))
                for a, b in self.outages]


def load_run(results: Path, drive: str, pattern: str, seed: int) -> Run:
    with np.load(results / f"{drive}_{pattern}_seed{seed}.npz") as z:
        return Run(z["t"], z["truth"], {m: z[m] for m, _, _ in METHODS}, z["t"][z["gps_idx"]],
                   z["gps_pos"], z["gps_usable"], z["outages"])


def count_seeds(results: Path, drive: str) -> int:
    return len(list(results.glob(f"{drive}_B_seed*.npz")))


def _save(fig: plt.Figure, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {out}")


def plot_all_outages(results: Path, out: Path) -> None:
    """Every outage of both drives and all seeds as a dot, with the mean as a bar."""
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2), gridspec_kw={"wspace": 0.28})
    jitter = np.random.default_rng(0)
    for ax, (pattern, title) in zip(axes, PATTERN_TITLES.items(), strict=True):
        n = 0
        for i, (method, _, colour) in enumerate(METHODS):
            end = []
            for drive in TEST_DRIVES:
                for seed in range(count_seeds(results, drive)):
                    run = load_run(results, drive, pattern, seed)
                    end += [run.error(method)[b - 1] for _, b in run.ranges()]
            n = len(end)
            ax.scatter(i + jitter.uniform(-0.16, 0.16, n), end, s=42, color=colour, alpha=0.75,
                       edgecolors="white", linewidths=0.8, zorder=3)
            mean = float(np.mean(end))
            ax.hlines(mean, i - 0.28, i + 0.28, color=style.INK, lw=2, zorder=4)
            ax.annotate(f"{mean:.1f}", (i + 0.31, mean), va="center", ha="left", fontsize=10,
                        color=style.INK, zorder=5)
        style.style_axes(ax, "", "Error when GPS returns [m]" if pattern == "A" else "",
                         f"{title} ({n})")
        ax.set_xticks(range(3), [label for _, label, _ in METHODS])
        ax.set_xlim(-0.5, 2.7)
        ax.set_ylim(0, None)
        ax.grid(axis="x", visible=False)
    fig.text(0.125, -0.02, "One dot per outage on the two test drives, 5 noise seeds. Black line: "
             "mean. The vertical scales differ.", color=style.INK_MUTED, fontsize=9)
    _save(fig, out)


def plot_drives(results: Path, out: Path, pattern: str = "C", seed: int = 0) -> None:
    """Track and error over time for one run per test drive."""
    fig = plt.figure(figsize=(13, 8))
    grid = fig.add_gridspec(2, 2, width_ratios=(1, 1.35), hspace=0.38, wspace=0.18)
    for row, drive in enumerate(TEST_DRIVES):
        run = load_run(results, drive, pattern, seed)
        a, b = run.ranges()[0]
        ax = fig.add_subplot(grid[row, 0])
        shown = slice(max(a - 60, 0), min(b + 20, len(run.t)))
        ax.plot(*run.truth[shown, :2].T, color=style.TRUTH, lw=3.2, alpha=0.35, zorder=2,
                label="Ground truth")
        for z, (method, label, colour) in enumerate(METHODS):
            track = run.tracks[method].copy()
            if method != "dead_reckoning":
                track = track[shown]
            ax.plot(*track[:, :2].T, color=colour, lw=1.8, zorder=3 + z, label=label)
        ax.plot(*run.truth[a, :2], "o", color=style.INK, ms=6, zorder=7, label="GPS lost")
        ax.plot(*run.truth[b, :2], "s", color="white", mec=style.INK, ms=6, zorder=7,
                label="GPS returns")
        ax.set_aspect("equal", adjustable="datalim")
        style.style_axes(ax, "East [m]", "North [m]", f"Drive {drive[-4:]}: 30 s without GPS")

        ax_err = fig.add_subplot(grid[row, 1])
        ax_err.axvspan(run.t[a], run.t[b], color=style.OUTAGE_SHADE, lw=0, zorder=0)
        summary = ["When GPS returns:"]
        for method, label, colour in METHODS:
            err = run.error(method)
            ax_err.plot(run.t, err, color=colour, lw=1.8, zorder=3)
            summary.append(f"{label} {err[b - 1]:.1f} m")
        ax_err.text(0.02, 0.96, "\n".join(summary), transform=ax_err.transAxes, va="top",
                    color=style.INK, fontsize=9.5, linespacing=1.5)
        ax_err.set_xlim(20, run.t[-1])
        ax_err.set_ylim(0, None)
        style.style_axes(ax_err, "Time [s]", "Position error [m]", "Error, GPS outage shaded")
        if row == 0:
            handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=6, frameon=False, fontsize=10,
               bbox_to_anchor=(0.5, 0.965))
    _save(fig, out)


def animate_outage(
    results: Path, out: Path, drive: str = TEST_DRIVES[1], pattern: str = "C", seed: int = 0,
    half_width: float = 42.0, speedup: float = 4.0, fps: int = 10,
) -> None:
    """Bird's-eye view that follows the true car through one outage, next to the error."""
    run = load_run(results, drive, pattern, seed)
    a, b = run.ranges()[0]
    first = int(np.searchsorted(run.t, run.t[a] - 8.0))
    last = min(int(np.searchsorted(run.t, run.t[b] + 5.0)), len(run.t) - 1)
    frames = np.searchsorted(run.t, np.arange(run.t[first], run.t[last], speedup / fps))
    frames = np.r_[frames, np.full(int(1.5 * fps), frames[-1])]  # hold the final state

    fig, (ax, ax_err) = plt.subplots(1, 2, figsize=(9.6, 4.4), dpi=100, width_ratios=(1, 1.25))
    fig.subplots_adjust(left=0.03, right=0.985, bottom=0.13, top=0.8, wspace=0.16)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_color(style.GRID)
    ax.plot(*run.truth[:, :2].T, color=style.TRUTH, lw=7, alpha=0.12, zorder=1,
            solid_capstyle="round")
    ax.plot([], [], color=style.TRUTH, lw=7, alpha=0.12, label="True path")
    fixes = ax.scatter([], [], s=26, color=style.GPS, zorder=2, label="GPS fixes")
    lines, dots, curves = {}, {}, {}
    for z, (method, label, colour) in enumerate(METHODS):
        (lines[method],) = ax.plot([], [], color=colour, lw=2.4, zorder=3 + z, label=label)
        (dots[method],) = ax.plot([], [], "o", color=colour, mec="white", mew=1.5, ms=11,
                                  zorder=6 + z)
        (curves[method],) = ax_err.plot([], [], color=colour, lw=2.4, zorder=3 + z)
    bar = 20.0
    (scale,) = ax.plot([], [], color=style.INK_MUTED, lw=2, zorder=9)
    scale_text = ax.text(0.05, 0.075, f"{bar:.0f} m", transform=ax.transAxes, fontsize=9,
                         color=style.INK_MUTED)
    status = fig.text(0.03, 0.935, "", fontsize=13, color=style.INK, weight="bold")
    ax_err.axvspan(run.t[a], run.t[b], color=style.OUTAGE_SHADE, lw=0, zorder=0)
    top = 1.12 * max(np.nanmax(run.error(m)[first : last + 1]) for m, _, _ in METHODS)
    ax_err.set_xlim(run.t[first], run.t[last])
    ax_err.set_ylim(0, top)
    ax_err.text((run.t[a] + run.t[b]) / 2, 0.97 * top, "no GPS", ha="center", va="top",
                color=style.INK_MUTED, fontsize=10)
    style.style_axes(ax_err, "Time [s]", "", "Position error [m]")
    fig.legend(*ax.get_legend_handles_labels(), loc="upper left", ncol=5, frameon=False,
               fontsize=9.5, bbox_to_anchor=(0.02, 0.915), columnspacing=1.4, handlelength=1.4)

    def draw(k: int):
        centre = run.truth[k, :2]
        ax.set_xlim(centre[0] - half_width, centre[0] + half_width)
        ax.set_ylim(centre[1] - half_width, centre[1] + half_width)
        left = centre[0] - 0.9 * half_width
        scale.set_data([left, left + bar], [centre[1] - 0.92 * half_width] * 2)
        seen = run.gps_usable & (run.gps_t <= run.t[k]) & (run.gps_t > run.t[k] - 10.0)
        fixes.set_offsets(run.gps_pos[seen] if seen.any() else np.empty((0, 2)))
        for method, _, _ in METHODS:
            track = run.tracks[method]
            lines[method].set_data(*track[first : k + 1, :2].T)
            dots[method].set_data(track[k : k + 1, 0], track[k : k + 1, 1])  # NaN: not drawn
            curves[method].set_data(run.t[first : k + 1], run.error(method)[first : k + 1])
        if k < a:
            status.set_text("GPS available")
        elif k < b:
            status.set_text(f"GPS lost for {run.t[k] - run.t[a]:.0f} s")
        else:
            status.set_text("GPS is back")
        return [*lines.values(), *dots.values(), *curves.values(), fixes, scale, scale_text, status]

    out.parent.mkdir(parents=True, exist_ok=True)
    FuncAnimation(fig, draw, frames=frames).save(out, writer=PillowWriter(fps=fps))
    plt.close(fig)
    print(f"  saved {out} ({out.stat().st_size / 1e6:.1f} MB, {len(frames)} frames)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--out", type=Path, default=Path("assets"))
    parser.add_argument("--skip-animation", action="store_true")
    args = parser.parse_args()
    plot_all_outages(args.results, args.out / "test_outages.png")
    plot_drives(args.results, args.out / "test_drives.png")
    if not args.skip_animation:
        animate_outage(args.results, args.out / "outage.gif")


if __name__ == "__main__":
    main()
