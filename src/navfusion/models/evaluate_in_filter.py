"""Does the LSTM velocity help the EKF through GPS outages? Measured inside the filter.

    python -m navfusion.models.evaluate_in_filter             # validation drive, patterns B and C

A good velocity RMSE on isolated windows does not answer that question. What counts is the position
error when the GPS returns, after the filter has weighed the network's output against everything
else it knows.

**Protocol.** The basic EKF runs over the whole drive. At every outage each variant restarts from
the EKF's state and covariance just before the GPS is lost, so all of them enter the outage
identically and differ only in what they do inside it:

* ``EKF``            the non-holonomic constraint at every step, as usual
* ``IMU + speed``    the network measures [v_fwd, v_lat] at 2 Hz, with the uncertainty it predicts.
                     It replaces the constraint, because its v_lat carries the same information.
* ``IMU only``       the same, with the network that does not see the filter's speed
* ``v_fwd + NHC``    only the forward velocity of the ``IMU + speed`` network; the constraint stays
* ``3x std``         ``IMU + speed`` with its predicted standard deviation tripled, i.e. trusted 9x
                     less: is the problem only that the network is overconfident?

The network is applied at 2 Hz, not at every 10 Hz step, because consecutive 2 s windows are almost
the same data and their errors are far from independent.

**Diagnostics.** The Kalman update assumes a measurement error that is independent of the filter's
own error and of the previous measurement's. Two correlations test that directly: between the
network's forward-speed error and the filter's (``corr filter``), and between the errors of
consecutive updates in the same outage (``corr previous``). Both should be near 0.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from navfusion.data.gps_dropout import simulate_outages
from navfusion.data.kitti_loader import VAL_DRIVE, ground_truth, load_drive
from navfusion.data.simulators import simulate_sensors
from navfusion.filters.ekf import Ekf, body_velocity_model, run_ekf
from navfusion.models.lstm_correction import load_model, predict
from navfusion.models.training_data import WINDOW

UPDATE_EVERY = 5  # IMU steps between network updates (2 Hz)


@dataclass(frozen=True)
class Variant:
    name: str
    network: str | None = None  # "speed", "imu" or None for the plain EKF
    forward_only: bool = False  # use v_fwd only and keep the non-holonomic constraint
    std_scale: float = 1.0


VARIANTS = (
    Variant("EKF"),
    Variant("IMU + speed", "speed"),
    Variant("IMU only", "imu"),
    Variant("v_fwd + NHC", "speed", forward_only=True),
    Variant("3x std", "speed", std_scale=3.0),
)


def run_outage(t, imu_planar, imu_body, x, P, start: int, end: int, variant: Variant, network=None):
    """Continue the filter from sample ``start`` (the last one before the outage) to ``end - 1``.

    x, P: (N, 9), (N, 9, 9) states and covariances of the EKF run; only samples up to ``start``
    are read. Returns the states and covariances for start .. end-1 and, per network update,
    (measured v_fwd, filter's v_fwd just before the update, sample index).
    """
    ekf = Ekf(x[start], P[start])
    states, covs, updates = [ekf.x], [ekf.P], []
    speed = np.hypot(x[: start + 1, 2], x[: start + 1, 3])[-WINDOW:].tolist()
    keep_nhc = network is None or variant.forward_only
    components = (0,) if variant.forward_only else (0, 1)
    for k in range(start + 1, end):
        ekf.predict(imu_planar[k - 1], t[k] - t[k - 1])
        speed.append(float(np.hypot(*ekf.x[2:4])))
        if keep_nhc:
            ekf.update_nhc()
        if network is not None and (k - start - 1) % UPDATE_EVERY == 0:
            window = imu_body[k - WINDOW + 1 : k + 1]
            if variant.network == "speed":
                window = np.column_stack([window, speed[-WINDOW:]])
            mean, std = predict(*network, window[None])
            updates.append((mean[0, 0], body_velocity_model(ekf.x)[0][0], k))
            R = np.diag((variant.std_scale * std[0, list(components)]) ** 2)
            ekf.update_body_velocity(mean[0, list(components)], R, components)
        speed[-1] = float(np.hypot(*ekf.x[2:4]))
        states.append(ekf.x)
        covs.append(ekf.P)
    return np.array(states), np.array(covs), updates


def evaluate(seq, networks: dict, pattern: str, seeds: int) -> dict[str, dict]:
    """Mean results per variant over all outages of ``pattern`` and all seeds."""
    gt = ground_truth(seq)
    rows = {v.name: [] for v in VARIANTS}
    errors = {v.name: [] for v in VARIANTS}  # per outage: (n, 2) [network, filter] v_fwd error
    for seed in range(seeds):
        sim = simulate_sensors(seq, seed)
        outages = simulate_outages(sim.gps, seq.name, pattern, seed)
        base = run_ekf(sim.t, sim.imu.planar, sim.gps, gps_usable=outages.usable)
        for ks, ke in outages.sample_ranges(sim.t):
            s = ks - 1
            for v in VARIANTS:
                x, P, updates = run_outage(sim.t, sim.imu.planar, sim.imu.body, base.x, base.P,
                                           s, ke, v, networks.get(v.network))
                d = x[:, :2] - gt.pos[s:ke]
                err = np.linalg.norm(d, axis=1)
                nees = np.einsum("ni,nij,nj->n", d, np.linalg.inv(P[:, :2, :2]), d)
                rows[v.name].append([err[-1], np.sqrt(np.mean(err**2)), nees.mean()])
                if updates:
                    z, v_filter, k = np.array(updates).T
                    truth = gt.vf[k.astype(int)]
                    errors[v.name].append(np.column_stack([z - truth, v_filter - truth]))
    out = {}
    for v in VARIANTS:
        end, rms, nees = np.mean(rows[v.name], axis=0)
        out[v.name] = {"outages": len(rows[v.name]), "end": end, "rms": rms, "nees": nees}
        if errors[v.name]:
            both = np.vstack(errors[v.name])
            pairs = np.vstack([np.column_stack([e[:-1, 0], e[1:, 0]]) for e in errors[v.name]])
            out[v.name] |= {
                "speed_rmse": np.sqrt(np.mean(both[:, 0] ** 2)),
                "corr_filter": np.corrcoef(both.T)[0, 1],
                "corr_previous": np.corrcoef(pairs.T)[0, 1],
            }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seeds", type=int, default=5, help="noise seeds (0..n-1)")
    parser.add_argument("--models", type=Path, default=Path("models"))
    args = parser.parse_args()
    torch.set_num_threads(1)  # single small windows: more threads only add overhead

    networks = {
        kind: load_model(args.models / f"lstm_correction{suffix}.pt",
                         args.models / f"norm_stats{suffix}.json")
        for kind, suffix in (("speed", ""), ("imu", "_imu_only"))
    }
    # Validation drive only: the test drives are reserved for the final comparison.
    seq = load_drive(VAL_DRIVE)
    print(f"LSTM velocity inside the EKF on {seq.name}, {args.seeds} seeds")
    for pattern, label in (("B", "10-15 s"), ("C", "30 s")):
        result = evaluate(seq, networks, pattern, args.seeds)
        print(f"\n  {label} outages ({result['EKF']['outages']})")
        print(f"  {'variant':<13}{'at return':>10}{'RMS':>8}{'NEES (2)':>10}"
              f"{'v_fwd RMSE':>13}{'corr filter':>13}{'corr previous':>15}")
        for name, r in result.items():
            line = f"  {name:<13}{r['end']:>8.2f} m{r['rms']:>6.2f} m{r['nees']:>10.2f}"
            if "speed_rmse" in r:
                line += (f"{r['speed_rmse']:>9.2f} m/s{r['corr_filter']:>13.2f}"
                         f"{r['corr_previous']:>15.2f}")
            print(line)


if __name__ == "__main__":
    main()
