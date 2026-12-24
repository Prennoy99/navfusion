"""The LSTM-in-the-filter experiment: the replayed outages must match the real filter."""

import numpy as np
import pytest

from navfusion.data.kitti_loader import ground_truth
from navfusion.data.simulators import simulate_sensors
from navfusion.filters.ekf import run_ekf

from .conftest import circle_drive

pytest.importorskip("torch", reason="needs the [train] extra")

import navfusion.models.evaluate_in_filter as experiment  # noqa: E402

START, END = 799, 1000  # last sample before the outage, first sample with GPS again


@pytest.fixture(scope="module")
def run():
    seq = circle_drive(duration=110.0)
    sim = simulate_sensors(seq, seed=0)
    usable = (sim.gps.t < 80.0) | (sim.gps.t >= 100.0)
    return ground_truth(seq), sim, run_ekf(sim.t, sim.imu.planar, sim.gps, gps_usable=usable)


def replay(run, variant, network=None):
    _, sim, base = run
    return experiment.run_outage(
        sim.t, sim.imu.planar, sim.imu.body, base.x, base.P, START, END, variant, network
    )


def test_without_a_network_the_replay_is_the_ekf(run):
    x, P, updates = replay(run, experiment.Variant("EKF"))
    np.testing.assert_allclose(x, run[2].x[START:END], atol=1e-12)
    np.testing.assert_allclose(P, run[2].P[START:END], atol=1e-12)
    assert updates == []


def test_a_perfect_network_helps_and_gets_causal_windows(run, monkeypatch):
    gt, sim, base = run
    windows = []

    def perfect(name, window):
        windows.append(window[0])
        return np.array([[10.0, 0.0]]), np.array([[0.05, 0.05]])  # the true circle speed

    monkeypatch.setattr(experiment, "predict", lambda net, stats, w: perfect(net, w))
    x, _, updates = replay(run, experiment.Variant("lstm", "speed"), ("net", None))
    k = np.array([u[2] for u in updates])
    assert k[0] == START + 1 and np.all(np.diff(k) == experiment.UPDATE_EVERY)
    for i, window in zip(k, windows, strict=True):
        assert window.shape == (20, 7)
        np.testing.assert_array_equal(window[:, :6], sim.imu.body[i - 19 : i + 1])
    # The speed channel is the filter's own estimate, never the truth.
    np.testing.assert_allclose(windows[0][:19, 6], np.hypot(*base.x[START - 18 : START + 1, 2:4].T))
    speed_error = np.abs(np.hypot(*x[-50:, 2:4].T) - gt.speed[END - 50 : END])
    assert speed_error.max() < 0.1
