"""Trajectory metrics for the final comparison.

All position errors are horizontal and **unaligned**. Many papers first fit the estimate onto the
ground truth with a rigid transform; that would hide exactly the heading drift that matters here,
because a car needs its position in the map frame, not up to a rotation.

* **ATE**, absolute trajectory error: RMSE of the position error over a set of samples.
* **RPE**, relative position error: how much the *displacement* over 10 s is wrong (RMSE over all
  10 s windows). It measures drift, and unlike the ATE it does not charge a constant offset.
* **Yaw RMSE**, of the wrapped heading difference.
* **Error at GPS return**: the position error at the last sample of an outage, before the returning
  fix corrects it.
* **NEES**: position error squared, weighted by the inverse of the filter's own covariance. Its
  mean is 2 for a consistent filter; well above 2 means overconfident.
"""

from __future__ import annotations

import numpy as np

from navfusion.data.coordinate_transforms import wrap_angle


def position_error(pos: np.ndarray, pos_true: np.ndarray) -> np.ndarray:
    """(N,) horizontal distance between estimate and truth [m]."""
    return np.linalg.norm(pos - pos_true, axis=1)


def rmse(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x)))) if len(x) else np.nan


def yaw_rmse_deg(yaw: np.ndarray, yaw_true: np.ndarray) -> float:
    return float(np.rad2deg(rmse(wrap_angle(yaw - yaw_true))))


def relative_errors(
    t: np.ndarray, pos: np.ndarray, pos_true: np.ndarray, window_s: float = 10.0
) -> np.ndarray:
    """Displacement error over every window of ``window_s`` that fits [m].

    Window k runs from sample k to the first sample at least ``window_s`` later. Empty when the
    trajectory is shorter than one window.
    """
    end = np.searchsorted(t, t + window_s - 1e-6)
    start = np.flatnonzero(end < len(t))
    end = end[start]
    return position_error(pos[end] - pos[start], pos_true[end] - pos_true[start])


def nees(pos: np.ndarray, pos_true: np.ndarray, cov: np.ndarray) -> np.ndarray:
    """(N,) normalised position error squared for (N, 2, 2) covariances."""
    d = pos - pos_true
    return np.einsum("ni,nij,nj->n", d, np.linalg.inv(cov), d)


def outage_metrics(
    t: np.ndarray,
    pos: np.ndarray,
    yaw: np.ndarray,
    pos_true: np.ndarray,
    yaw_true: np.ndarray,
    ranges: list[tuple[int, int]],
    cov: np.ndarray | None = None,
) -> dict[str, float]:
    """Metrics over the outages of one run; ``ranges`` are index ranges [start, end).

    ATE, yaw and RPE pool the samples (windows) of all outages, so a longer outage weighs more.
    RPE only uses windows that lie completely inside one outage. The error at GPS return and the
    maximum are taken per outage, then averaged and maximised respectively.
    """
    err = [position_error(pos[a:b], pos_true[a:b]) for a, b in ranges]
    inside = np.concatenate([np.arange(a, b) for a, b in ranges])
    rel = np.concatenate([relative_errors(t[a:b], pos[a:b], pos_true[a:b]) for a, b in ranges])
    return {
        "n_outages": len(ranges),
        "outage_end_error": float(np.mean([e[-1] for e in err])),
        "outage_ate": rmse(np.concatenate(err)),
        "outage_max": float(max(e.max() for e in err)),
        "outage_rpe10": rmse(rel),
        "outage_yaw_deg": yaw_rmse_deg(yaw[inside], yaw_true[inside]),
        "outage_nees": np.nan if cov is None
        else float(np.mean(nees(pos[inside], pos_true[inside], cov[inside]))),
    }


def drive_metrics(
    t: np.ndarray, pos: np.ndarray, yaw: np.ndarray, pos_true: np.ndarray, yaw_true: np.ndarray
) -> dict[str, float]:
    """Metrics over a whole run (the caller cuts off the initialisation)."""
    err = position_error(pos, pos_true)
    return {
        "ate": rmse(err),
        "max": float(err.max()),
        "rpe10": rmse(relative_errors(t, pos, pos_true)),
        "yaw_deg": yaw_rmse_deg(yaw, yaw_true),
    }
