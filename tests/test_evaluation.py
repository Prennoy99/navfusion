"""Metrics on trajectories with known errors, and one full evaluation run on synthetic data."""

import numpy as np
import pytest

from navfusion.data.kitti_loader import ground_truth
from navfusion.evaluation.metrics import (
    drive_metrics,
    nees,
    outage_metrics,
    relative_errors,
    yaw_rmse_deg,
)
from navfusion.evaluation.run_eval import METHODS, evaluate_run, summarise, summarise_pooled

from .conftest import circle_drive

T = np.arange(0.0, 60.0, 0.1)
TRUTH = np.column_stack([10.0 * T, np.zeros_like(T)])  # 10 m/s due east
YAW = np.zeros_like(T)


def test_constant_offset_counts_in_ate_but_not_in_rpe():
    m = drive_metrics(T, TRUTH + [3.0, 4.0], YAW, TRUTH, YAW)
    assert m["ate"] == pytest.approx(5.0) and m["max"] == pytest.approx(5.0)
    assert m["rpe10"] == pytest.approx(0.0, abs=1e-9)
    assert m["yaw_deg"] == 0.0


def test_speed_error_gives_the_expected_drift():
    pos = TRUTH * [1.01, 1.0]  # 1% too fast: 0.1 m/s
    np.testing.assert_allclose(relative_errors(T, pos, TRUTH), 1.0, atol=1e-6)  # 1 m per 10 s
    assert drive_metrics(T, pos, YAW, TRUTH, YAW)["max"] == pytest.approx(5.99)


def test_heading_error_is_not_aligned_away():
    """A track rotated by 0.1 rad has zero error after alignment, and must not have it here."""
    c, s = np.cos(0.1), np.sin(0.1)
    m = drive_metrics(T, TRUTH @ np.array([[c, s], [-s, c]]), YAW + 0.1, TRUTH, YAW)
    assert m["max"] == pytest.approx(599 * 2 * np.sin(0.05), rel=1e-3)
    assert m["yaw_deg"] == pytest.approx(np.rad2deg(0.1))


def test_yaw_error_wraps():
    assert yaw_rmse_deg(np.array([np.pi - 0.01]), np.array([-np.pi + 0.01])) == pytest.approx(
        np.rad2deg(0.02)
    )


def test_windows_shorter_than_the_trajectory_only():
    assert len(relative_errors(T[:50], TRUTH[:50], TRUTH[:50])) == 0
    assert len(relative_errors(T[:101], TRUTH[:101], TRUTH[:101])) == 1


def test_outage_metrics_per_outage_and_pooled():
    pos = TRUTH.copy()
    pos[100:110, 1] += np.linspace(0.0, 2.0, 10)  # outage 1 ends 2 m off
    pos[300:310, 1] += 4.0  # outage 2: 4 m off throughout
    pos[200, 1] += 100.0  # outside both outages: must not count
    cov = np.tile(np.eye(2) * 4.0, (len(T), 1, 1))
    m = outage_metrics(T, pos, YAW, TRUTH, YAW, [(100, 110), (300, 310)], cov)
    assert m["n_outages"] == 2
    assert m["outage_end_error"] == pytest.approx(3.0)
    assert m["outage_max"] == pytest.approx(4.0)
    expected = np.r_[np.linspace(0.0, 2.0, 10), np.full(10, 4.0)]
    assert m["outage_ate"] == pytest.approx(np.sqrt(np.mean(expected**2)))
    assert m["outage_nees"] == pytest.approx(np.mean(expected**2) / 4.0)
    assert np.isnan(m["outage_rpe10"])  # no 10 s window fits into a 1 s outage


def test_nees_uses_the_full_covariance():
    cov = np.array([[[4.0, 1.0], [1.0, 2.0]]])
    d = np.array([[1.0, -2.0]])
    expected = (d @ np.linalg.inv(cov[0]) @ d.T)[0, 0]
    assert nees(d, np.zeros((1, 2)), cov)[0] == pytest.approx(expected)


def test_full_run_on_synthetic_data():
    seq = circle_drive(duration=130.0)
    rows, tracks = evaluate_run(seq, "B", seed=0)
    assert [r["method"] for r in rows] == list(METHODS)
    dr, ekf, aided = rows
    assert ekf["n_outages"] == len(tracks["outages"]) >= 1
    assert "ate" not in dr and ekf["ate"] > 0
    assert aided["outage_ate"] < ekf["outage_ate"] < dr["outage_ate"]
    # Dead reckoning exists inside the outages only, and starts from the EKF's state.
    inside = np.zeros(len(seq), bool)
    for a, b in tracks["outages"]:
        inside |= (seq.t >= a) & (seq.t < b)
    np.testing.assert_array_equal(np.isfinite(tracks["dead_reckoning"][:, 0]), inside)
    first = np.flatnonzero(inside)[0]
    gap = tracks["dead_reckoning"][first, :2] - tracks["ekf"][first, :2]
    assert np.linalg.norm(gap) < 0.05
    np.testing.assert_array_equal(tracks["truth"][:, :2], ground_truth(seq).pos)
    # The stored track reproduces the reported number.
    err = np.linalg.norm(tracks["aided_ekf"][inside, :2] - tracks["truth"][inside, :2], axis=1)
    assert np.sqrt(np.mean(err**2)) == pytest.approx(aided["outage_ate"])
    assert f"{ekf['n_outages']} outages" in summarise(rows, [seq.name])


def test_pooled_summary_weights_by_outages_and_counts_wins():
    def rows(seed, n, errors):
        return [{"pattern": p, "method": m, "seed": seed, "n_outages": n,
                 "outage_end_error": e, "outage_max": 2 * e}
                for p in "ABC" for m, e in zip(METHODS, errors, strict=True)]

    text = summarise_pooled(rows(0, 1, (10.0, 4.0, 1.0)) + rows(1, 3, (20.0, 8.0, 9.0)))
    line = next(ln for ln in text.splitlines() if ln.strip().startswith("B"))
    # (1 * 10 + 3 * 20) / 4 = 17.5, and so on; the aided EKF wins only the first run.
    assert line.split() == ["B", "4", "17.50", "7.00", "7.00", "40.00", "16.00", "18.00",
                            "1", "of", "2"]
