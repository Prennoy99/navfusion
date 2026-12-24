"""LSTM training windows: alignment, sensor errors, reproducibility (synthetic data only)."""

import numpy as np

from navfusion.data.simulators import ImuNoiseConfig, make_rng
from navfusion.models.training_data import (
    SpeedDriftConfig,
    corrupt_windows,
    ekf_speed_errors,
    make_windows,
)

from .conftest import circle_drive, make_sequence

NO_IMU_ERROR = ImuNoiseConfig((0.0, 0.0), 0.0, (0.0, 0.0), 0.0)
NO_DRIFT = SpeedDriftConfig(initial_std=0.0, walk_std=0.0)


def test_windows_are_causal_and_aligned() -> None:
    """The target is the velocity at the window's last sample, never a later one."""
    t = np.arange(30) * 0.1
    seq = make_sequence(t, ax=np.arange(30.0), vf=100.0 + np.arange(30), vl=np.full(30, 0.5))
    w = make_windows([seq], length=20)
    assert len(w) == 11
    np.testing.assert_allclose(w.imu[0, :, 0], np.arange(20))
    np.testing.assert_allclose(w.target[0], [119.0, 0.5])
    np.testing.assert_allclose(w.imu[-1, -1, 0], 29)
    np.testing.assert_allclose(w.target[-1], [129.0, 0.5])


def test_windows_never_cross_gaps_or_drives() -> None:
    t = np.arange(60) * 0.1
    t[30:] += 5.0  # 5 s without data
    w = make_windows([make_sequence(t), circle_drive(duration=4.0)], length=20)
    assert len(w) == 11 + 11 + 21
    assert np.diff(w.t, axis=1).max() < 0.15


def test_no_errors_configured_leaves_the_clean_signals() -> None:
    w = make_windows([circle_drive()])
    x = corrupt_windows(w, make_rng(0, "test"), NO_IMU_ERROR, NO_DRIFT)
    np.testing.assert_allclose(x[..., :6], w.imu, rtol=1e-6)
    np.testing.assert_allclose(x[..., 6], w.speed, rtol=1e-6)


def test_imu_errors_match_the_sensor_model() -> None:
    """One constant bias per window, inside the configured range, different between windows."""
    cfg = ImuNoiseConfig(accel_noise_std=0.0, gyro_noise_std=0.0)
    w = make_windows([circle_drive()])
    err = corrupt_windows(w, make_rng(0, "test"), cfg)[..., :6] - w.imu
    np.testing.assert_allclose(err, np.broadcast_to(err[:, :1], err.shape), atol=1e-5)
    accel, gyro = np.abs(err[:, 0, :3]), np.abs(err[:, 0, 3:])
    assert accel.min() > 0.049 and accel.max() < 0.101
    assert gyro.min() > np.deg2rad(0.09) and gyro.max() < np.deg2rad(0.51)
    assert len(np.unique(err[:, 0, 0].round(6))) > 100


def test_speed_drift_grows_as_configured() -> None:
    drift = SpeedDriftConfig(initial_std=0.3, walk_std=0.2, max_outage_s=15.0)
    w = make_windows([circle_drive(duration=2000.0)])
    e = corrupt_windows(w, make_rng(0, "test"), NO_IMU_ERROR, drift)[..., 6] - w.speed
    # At the end of the window tau ~ U(0, 15), so the variance is 0.3^2 + 0.2^2 * 7.5.
    assert abs(e[:, -1].std() - np.sqrt(0.09 + 0.04 * 7.5)) < 0.02
    # It drifts inside a window instead of jumping: neighbouring samples are nearly equal.
    assert np.diff(e, axis=1).std() < 0.08


def test_same_stream_same_inputs() -> None:
    w = make_windows([circle_drive()])
    a, b, c = (corrupt_windows(w, make_rng(0, "epoch", k)) for k in ("1", "1", "2"))
    np.testing.assert_array_equal(a, b)
    assert not np.allclose(a, c)


def test_ekf_speed_errors_cover_the_outages() -> None:
    e = ekf_speed_errors(circle_drive(duration=200.0), seed=0)
    assert len(e) > 100
    assert e[:, 0].min() == 0.0 and 9.0 < e[:, 0].max() < 15.0
    assert np.isfinite(e).all()
