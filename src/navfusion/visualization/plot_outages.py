"""Both EKF configurations and dead reckoning through simulated GPS outages.

    python -m navfusion.visualization.plot_outages                    # validation drive, pattern B
    python -m navfusion.visualization.plot_outages --pattern A --seeds 10

During an outage the EKF keeps integrating the IMU, now with its *estimated* biases removed and
with the non-holonomic constraint holding the velocity along the car's heading. For comparison,
dead reckoning restarts at each outage from the EKF's state just before the GPS is lost
(position, velocity, heading; no bias correction), so both start every outage from the same
state and the gap between them is what bias estimation and the NHC are worth.

The aided EKF also uses the GPS receiver's velocity (lost together with the position) and wheel
speed (never lost). It runs over the whole drive as its own filter, so its advantage has two parts:
it enters the outage with a better heading, and it drifts less inside it.

Prints, for every outage pattern over all seeds: the error when the GPS returns, the RMS error
inside outages, and the position NEES inside outages (ideal 2: is the filter's growing uncertainty
honest?). The figure shows one drive, pattern and seed.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from navfusion.data.gps_dropout import PATTERNS, simulate_outages  # noqa: E402
from navfusion.data.kitti_loader import VAL_DRIVE, ground_truth, load_drive  # noqa: E402
from navfusion.data.simulators import simulate_sensors  # noqa: E402
from navfusion.filters.dead_reckoning import dead_reckon  # noqa: E402
from navfusion.filters.ekf import AIDED, run_ekf  # noqa: E402
from navfusion.visualization import style  # noqa: E402


def run_with_outages(seq, gt, seed: int, pattern: str):
    """Both EKFs over the whole drive plus one dead-reckoning run per outage."""
    sim = simulate_sensors(seq, seed)
    outages = simulate_outages(sim.gps, seq.name, pattern, seed)
    res = run_ekf(sim.t, sim.imu.planar, sim.gps, gps_usable=outages.usable)
    aided = run_ekf(sim.t, sim.imu.planar, sim.gps, AIDED, outages.usable, sim.wheel)
    segments = []
    for ks, ke in outages.sample_ranges(sim.t):
        s = ks - 1  # last sample before the first lost fix: the shared starting state
        dr = dead_reckon(sim.t[s : ke + 1], sim.imu.planar[s : ke + 1], res.x[s, :5])
        segments.append((s, ke, dr))  # samples s..ke inclusive; GPS returns at ke
    return sim, outages, res, aided, segments


def outage_errors(res, gt, s: int, ke: int) -> tuple[float, float, float]:
    """(error at GPS return, RMS error, mean position NEES) over the samples s .. ke-1.

    The error "at return" is taken at ke-1, the last sample before the returning fix is applied:
    the stored state at ke is already corrected by it.
    """
    d = res.x[s:ke, :2] - gt.pos[s:ke]
    err = np.linalg.norm(d, axis=1)
    nees = np.einsum("ni,nij,nj->n", d, np.linalg.inv(res.P[s:ke, :2, :2]), d)
    return err[-1], np.sqrt(np.mean(err**2)), np.mean(nees)


def summarise(seq, gt, seeds: int) -> None:
    print(f"GPS outages on {seq.name}, {seeds} seeds. Errors in m, mean over outages.\n"
          f"'at return' = just before the first fix after the outage is applied.")
    print(f"  {'':<27}{'at return':^24}   {'RMS in outage':^24}   {'NEES (ideal 2)':^14}")
    print(f"  {'pattern':<8}{'outages':>8}{'mean len':>9}  "
          + f"{'DR':>8}{'EKF':>8}{'aided':>8}   " * 2 + f"{'EKF':>7}{'aided':>7}")
    for pattern in PATTERNS:
        rows, lengths = [], []
        for seed in range(seeds):
            _, outages, res, aided, segments = run_with_outages(seq, gt, seed, pattern)
            lengths += list(np.diff(outages.intervals, axis=1).ravel())
            for s, ke, dr in segments:
                e_dr = np.linalg.norm(dr[:-1, :2] - gt.pos[s:ke], axis=1)
                end, rms, nees = outage_errors(res, gt, s, ke)
                end_a, rms_a, nees_a = outage_errors(aided, gt, s, ke)
                rows.append([e_dr[-1], end, end_a,
                             np.sqrt(np.mean(e_dr**2)), rms, rms_a, nees, nees_a])
        m = np.mean(rows, axis=0)
        print(f"  {pattern:<8}{len(rows):>8}{np.mean(lengths):>8.1f}s  "
              f"{m[0]:>8.2f}{m[1]:>8.2f}{m[2]:>8.2f}   {m[3]:>8.2f}{m[4]:>8.2f}{m[5]:>8.2f}   "
              f"{m[6]:>7.2f}{m[7]:>7.2f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("drive", nargs="?", default=VAL_DRIVE)
    parser.add_argument("--pattern", choices=PATTERNS, default="B", help="pattern to plot")
    parser.add_argument("--seed", type=int, default=0, help="seed to plot")
    parser.add_argument("--seeds", type=int, default=5, help="seeds for the summary (0..n-1)")
    parser.add_argument("--out", type=Path, default=None,
                        help="figure path (default: assets/outages_<pattern>_<drive>.png)")
    args = parser.parse_args()

    seq = load_drive(args.drive)
    gt = ground_truth(seq)
    summarise(seq, gt, args.seeds)
    out = args.out or Path("assets") / f"outages_{args.pattern}_{args.drive}.png"
    plot(seq, gt, args.seed, args.pattern, out)


def plot(seq, gt, seed: int, pattern: str, out: Path) -> None:
    sim, outages, res, aided, segments = run_with_outages(seq, gt, seed, pattern)
    valid = slice(res.k0, None)

    fig = plt.figure(figsize=(13, 9))
    grid = fig.add_gridspec(2, 2, height_ratios=(1.35, 1), hspace=0.32, wspace=0.18)
    ax_traj = fig.add_subplot(grid[0, 0])
    ax_zoom = fig.add_subplot(grid[0, 1])
    ax_err = fig.add_subplot(grid[1, :])

    # Pick the outage where dead reckoning ends up worst, for the zoom panel.
    worst = int(np.argmax([np.linalg.norm(dr[-2, :2] - gt.pos[ke - 1]) for _, ke, dr in segments]))

    for ax in (ax_traj, ax_zoom):
        ax.plot(*gt.pos.T, color=style.TRUTH, lw=1.3, label="Ground truth", zorder=2)
        ax.plot(*res.x[valid, :2].T, color=style.EKF, lw=1.4, label="EKF", zorder=3)
        ax.plot(*aided.x[valid, :2].T, color=style.AIDED_EKF, lw=1.4,
                label="Aided EKF", zorder=4)
        for i, (s, _ke, dr) in enumerate(segments):
            ax.plot(*dr[:-1, :2].T, color=style.DEAD_RECKONING, lw=1.6, zorder=3,
                    label="Dead reckoning" if i == 0 else None)
            ax.plot(*res.x[s, :2], "o", color=style.INK, ms=4, zorder=5,
                    label="GPS lost" if i == 0 else None)
    ax_traj.set_aspect("equal", adjustable="datalim")

    s, ke, dr = segments[worst]
    pts = np.vstack([gt.pos[s:ke], res.x[s:ke, :2], aided.x[s:ke, :2], dr[:-1, :2]])
    centre = 0.5 * (pts.min(axis=0) + pts.max(axis=0))
    half = 0.5 * np.ptp(pts, axis=0).max() * 1.15 + 5.0  # square window around the outage
    ax_zoom.set_aspect("equal", adjustable="box")
    ax_zoom.set_xlim(centre[0] - half, centre[0] + half)
    ax_zoom.set_ylim(centre[1] - half, centre[1] + half)
    ax_traj.add_patch(plt.Rectangle(centre - half, 2 * half, 2 * half, fill=False,
                                    ec=style.INK_MUTED, lw=0.8, ls="--", zorder=6))
    style.style_axes(ax_traj, "East [m]", "North [m]",
                     f"{seq.name}: pattern {pattern}, seed {seed}")
    style.style_axes(ax_zoom, "East [m]", "North [m]",
                     f"Zoom: outage at t = {sim.t[s + 1]:.0f}-{sim.t[ke]:.0f} s")
    ax_zoom.legend(loc="best", frameon=False, fontsize=9)

    # Error over time
    t = gt.t[valid]
    err = np.linalg.norm(res.x[valid, :2] - gt.pos[valid], axis=1)
    err_aided = np.linalg.norm(aided.x[valid, :2] - gt.pos[valid], axis=1)
    sigma_r = np.sqrt(aided.P[valid, 0, 0] + aided.P[valid, 1, 1])
    for i, (start, end) in enumerate(outages.intervals):
        ax_err.axvspan(start, end, color=style.OUTAGE_SHADE, lw=0, zorder=0,
                       label="GPS outage" if i == 0 else None)
    ax_err.fill_between(t, 0, 2 * sigma_r, color=style.AIDED_EKF, alpha=0.18, lw=0,
                        label="Aided EKF 2σ (own covariance)")
    ax_err.plot(t, err, color=style.EKF, lw=1.3, label="EKF")
    ax_err.plot(t, err_aided, color=style.AIDED_EKF, lw=1.3,
                label="Aided EKF")
    for i, (s, ke, dr) in enumerate(segments):
        ax_err.plot(gt.t[s:ke], np.linalg.norm(dr[:-1, :2] - gt.pos[s:ke], axis=1),
                    color=style.DEAD_RECKONING, lw=1.6,
                    label="Dead reckoning" if i == 0 else None)
    ax_err.set_xlim(0, gt.t[-1])
    ax_err.set_ylim(0, None)
    style.style_axes(ax_err, "Time [s]", "Horizontal position error [m]",
                     "Position error, outages shaded")
    ax_err.legend(loc="upper left", frameon=False, fontsize=9, ncol=5)

    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, facecolor="white", bbox_inches="tight")
    print(f"  plot saved to {out}")


if __name__ == "__main__":
    main()
