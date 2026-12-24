"""Final comparison: dead reckoning, the EKF and the aided EKF on the two test drives.

    python -m navfusion.evaluation.run_eval                        # test drives, writes results/
    python -m navfusion.evaluation.run_eval --drives 2011_09_30_drive_0018 --out /tmp/val

Every method sees the same simulated sensors and the same outages for a given drive, pattern and
seed. All filter settings were fixed on the validation drive before the test drives were evaluated.

* **Both EKFs** run over the whole drive. Whole-drive metrics start 30 s after initialisation.
* **Dead reckoning** restarts at every outage from the EKF's state just before the GPS is lost, so
  it only has outage metrics. Running it without GPS over the whole drive would compare minutes of
  drift with filters that get a fix every second.

Writes ``metrics.csv`` (one row per drive, pattern, seed and method), one ``.npz`` with the
trajectories per run, and ``settings.json`` with every parameter behind the numbers.
"""

from __future__ import annotations

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from itertools import product
from pathlib import Path

import numpy as np

from navfusion.data.gps_dropout import PATTERNS, DropoutConfig, simulate_outages
from navfusion.data.integrity import check_truth_jumps, find_timestamp_gaps
from navfusion.data.kitti_loader import TEST_DRIVES, OxtsSequence, ground_truth, load_drive
from navfusion.data.simulators import (
    GpsConfig,
    ImuNoiseConfig,
    WheelConfig,
    simulate_sensors,
)
from navfusion.evaluation.metrics import drive_metrics, outage_metrics
from navfusion.filters.dead_reckoning import dead_reckon
from navfusion.filters.ekf import AIDED, EkfConfig, run_ekf

METHODS = ("dead_reckoning", "ekf", "aided_ekf")
LABELS = {"dead_reckoning": "Dead reckoning", "ekf": "EKF", "aided_ekf": "Aided EKF"}
SETTLE_S = 30.0  # whole-drive metrics start this long after initialisation


def evaluate_run(seq: OxtsSequence, pattern: str, seed: int) -> tuple[list[dict], dict]:
    """One drive, pattern and seed: a metrics row per method, and the trajectories."""
    gt = ground_truth(seq)
    sim = simulate_sensors(seq, seed)
    outages = simulate_outages(sim.gps, seq.name, pattern, seed)
    ranges = outages.sample_ranges(sim.t)
    ekf = run_ekf(sim.t, sim.imu.planar, sim.gps, gps_usable=outages.usable)
    aided = run_ekf(sim.t, sim.imu.planar, sim.gps, AIDED, outages.usable, sim.wheel)
    dr = np.full((len(sim.t), 5), np.nan)
    for a, b in ranges:
        dr[a:b] = dead_reckon(sim.t[a - 1 : b], sim.imu.planar[a - 1 : b], ekf.x[a - 1, :5])[1:]

    rows = []
    k = slice(int(np.searchsorted(sim.t, sim.t[ekf.k0] + SETTLE_S)), None)
    for method, x, P in (("dead_reckoning", dr, None), ("ekf", ekf.x, ekf.P),
                         ("aided_ekf", aided.x, aided.P)):
        row = {"drive": seq.name, "pattern": pattern, "seed": seed, "method": method}
        row |= outage_metrics(sim.t, x[:, :2], x[:, 4], gt.pos, gt.yaw, ranges,
                              None if P is None else P[:, :2, :2])
        if P is not None:
            row |= drive_metrics(sim.t[k], x[k, :2], x[k, 4], gt.pos[k], gt.yaw[k])
        rows.append(row)

    tracks = {"t": sim.t, "truth": np.column_stack([gt.pos, gt.yaw]), "gps_idx": sim.gps.idx,
              "gps_pos": sim.gps.pos, "gps_usable": outages.usable, "outages": outages.intervals,
              "dead_reckoning": dr[:, [0, 1, 4]]}
    for name, res in (("ekf", ekf), ("aided_ekf", aided)):
        tracks[name] = res.x[:, [0, 1, 4]]  # east, north, yaw
        tracks[f"{name}_cov"] = np.column_stack(  # P_ee, P_en, P_nn
            [res.P[:, 0, 0], res.P[:, 0, 1], res.P[:, 1, 1]]
        )
    return rows, tracks


def _job(args: tuple[str, str, int, Path]) -> list[dict]:
    drive, pattern, seed, out = args
    rows, tracks = evaluate_run(load_drive(drive), pattern, seed)
    compact = {k: v.astype(np.float32) if v.dtype == np.float64 else v for k, v in tracks.items()}
    np.savez_compressed(out / f"{drive}_{pattern}_seed{seed}.npz", **compact)
    return rows


def summarise(rows: list[dict], drives: list[str]) -> str:
    """Mean and standard deviation over seeds, per drive and pattern."""
    columns = (("outage_end_error", "at return [m]"), ("outage_ate", "outage ATE [m]"),
               ("outage_rpe10", "outage RPE [m]"), ("outage_yaw_deg", "outage yaw [deg]"),
               ("outage_nees", "NEES (2)"), ("ate", "drive ATE [m]"))
    lines = [f"  {'method':<16}" + "".join(f"{title:>18}" for _, title in columns)]
    for drive, pattern in product(drives, PATTERNS):
        group = [r for r in rows if r["drive"] == drive and r["pattern"] == pattern]
        n = sum(r["n_outages"] for r in group if r["method"] == "ekf")
        lines.append(f"\n{drive}, pattern {pattern}: {n} outages")
        for method in METHODS:
            line = f"  {LABELS[method]:<16}"
            for key, _ in columns:
                v = np.array([r.get(key, np.nan) for r in group if r["method"] == method], float)
                missing = np.isnan(v).all()
                line += f"{'-':>18}" if missing else f"{v.mean():>10.2f} ± {v.std():<5.2f}"
            lines.append(line)
    return "\n".join(lines)


def summarise_pooled(rows: list[dict]) -> str:
    """Error at GPS return averaged over all outages of all drives, and the worst error inside
    any outage. "wins" counts the runs in which the aided EKF has the smaller error at return."""
    lines = [f"  {'pattern':<8}{'outages':>8}   {'error at GPS return [m]':^27}   "
             f"{'worst error in an outage [m]':^30}   {'aided EKF':>9}",
             f"  {'':<16}" + f"   {'DR':>9}{'EKF':>9}{'aided':>9}" * 2 + f"      {'wins':>9}"]
    for pattern in PATTERNS:
        by = {m: [r for r in rows if r["pattern"] == pattern and r["method"] == m]
              for m in METHODS}
        n = [r["n_outages"] for r in by["ekf"]]
        end = {m: np.array([r["outage_end_error"] for r in by[m]]) for m in METHODS}
        line = f"  {pattern:<8}{sum(n):>8}   "
        line += "".join(f"{np.average(end[m], weights=n):>9.2f}" for m in METHODS) + "   "
        line += "".join(f"{max(r['outage_max'] for r in by[m]):>9.2f}" for m in METHODS)
        wins = int(np.sum(end["aided_ekf"] < end["ekf"]))
        lines.append(line + f"      {f'{wins} of {len(n)}':>9}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--drives", nargs="+", default=list(TEST_DRIVES))
    parser.add_argument("--seeds", type=int, default=5, help="noise seeds (0..n-1)")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()

    for drive in args.drives:
        seq = load_drive(drive)
        if len(find_timestamp_gaps(seq.t)) or not check_truth_jumps(seq).ok:
            raise SystemExit(f"{drive} fails the integrity checks; its errors would be meaningless")

    args.out.mkdir(parents=True, exist_ok=True)
    jobs = [(d, p, s, args.out) for d in args.drives for p in PATTERNS for s in range(args.seeds)]
    with ProcessPoolExecutor(args.workers) as pool:
        rows = [row for result in pool.map(_job, jobs) for row in result]

    fields = list(dict.fromkeys(key for row in rows for key in row))
    with open(args.out / "metrics.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fields, restval="", lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({
                k: "" if isinstance(v, float) and np.isnan(v)
                else f"{v:.4f}" if isinstance(v, float) else v
                for k, v in row.items()
            })
    settings = {
        "drives": args.drives, "seeds": args.seeds, "settle_s": SETTLE_S,
        "ekf": asdict(EkfConfig()), "aided_ekf": asdict(AIDED), "gps": asdict(GpsConfig()),
        "imu": asdict(ImuNoiseConfig()), "wheel": asdict(WheelConfig()),
        "outages": asdict(DropoutConfig()),
    }  # fmt: skip
    (args.out / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")
    print(f"Mean ± standard deviation over {args.seeds} seeds\n")
    print(summarise(rows, args.drives))
    print("\nAll drives together, mean over outages\n")
    print(summarise_pooled(rows))
    print(f"\nwritten to {args.out}/")


if __name__ == "__main__":
    main()
