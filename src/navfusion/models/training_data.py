"""Training windows for the LSTM velocity measurement, in plain NumPy.

One training example is what the network will see at one filter step during a GPS outage:

    input    the last W = 20 samples (~2 s) of [ax, ay, az, wx, wy, wz, speed]
    target   the true body-frame velocity [v_fwd, v_lat] at the last sample of the window

Windows are causal (nothing after the target time) and never cross a drive or a timestamp gap.

**Where the inputs come from.** The clean OXTS signals only provide the targets and the starting
point for the corruption. The IMU channels get the same MEMS error model as the simulated sensors.
Each window draws its own bias and noise, and every epoch draws new ones. Five drives with one bias
each would let the network memorise five biases; this way it has to work for any bias in the range.

**The speed channel.** Two seconds of IMU data say little about the absolute speed on a straight
road, so the network also gets the filter's own speed estimate. During an outage that estimate is
wrong by a slowly changing amount. Training on the true speed would teach the network to copy its
input, so the true speed is corrupted with a random walk whose size is calibrated on what the EKF
really does in outages on the training drives (see ``SpeedDriftConfig``).
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

from navfusion.data.gps_dropout import simulate_outages
from navfusion.data.integrity import split_at_gaps
from navfusion.data.kitti_loader import OxtsSequence, ground_truth
from navfusion.data.simulators import ImuNoiseConfig, simulate_sensors
from navfusion.filters.ekf import run_ekf

WINDOW = 20
IMU_CHANNELS = ("ax", "ay", "az", "wx", "wy", "wz")
CHANNELS = (*IMU_CHANNELS, "speed")


@dataclass(frozen=True)
class SpeedDriftConfig:
    """Error of the filter's speed estimate: std^2(tau) = initial^2 + walk^2 * tau, where tau is
    the time since the GPS was lost. Defaults are calibrated on the training drives with
    ``ekf_speed_errors`` (110 long outages): the error is ~0.35 m/s when the GPS is lost, and
    changes by ~0.13 m/s within one 2 s window."""

    initial_std: float = 0.35  # [m/s]
    walk_std: float = 0.10  # [m/s / sqrt(s)]
    max_outage_s: float = 15.0


@dataclass(frozen=True)
class Windows:
    """N clean windows of length W."""

    imu: np.ndarray  # (N, W, 6) clean body-frame IMU
    speed: np.ndarray  # (N, W) true horizontal speed [m/s]
    t: np.ndarray  # (N, W) timestamps [s]
    target: np.ndarray  # (N, 2) true [v_fwd, v_lat] at the last sample [m/s]

    def __len__(self) -> int:
        return len(self.target)


def make_windows(sequences: Iterable[OxtsSequence], length: int = WINDOW) -> Windows:
    """All stride-1 windows of the given drives."""

    def slide(x: np.ndarray) -> np.ndarray:
        return np.moveaxis(np.lib.stride_tricks.sliding_window_view(x, length, axis=0), -1, 1)

    imu, speed, t, target = [], [], [], []
    for seq in sequences:
        for seg in split_at_gaps(seq):
            if len(seg) < length:
                continue
            imu.append(slide(seg.imu_body))
            speed.append(slide(np.hypot(seg["vf"], seg["vl"])))
            t.append(slide(seg.t))
            target.append(seg.fields("vf", "vl")[length - 1 :])
    if not imu:
        raise ValueError(f"no segment has {length} samples")
    return Windows(*(np.concatenate(parts) for parts in (imu, speed, t, target)))


def corrupt_windows(
    windows: Windows,
    rng: np.random.Generator,
    imu_config: ImuNoiseConfig | None = None,
    drift: SpeedDriftConfig | None = None,
) -> np.ndarray:
    """(N, W, 7) network inputs: MEMS errors on the IMU, random-walk drift on the speed."""
    cfg, drift = imu_config or ImuNoiseConfig(), drift or SpeedDriftConfig()
    n, w, _ = windows.imu.shape

    def error(bias_range: tuple[float, float], noise_std: float) -> np.ndarray:
        bias = rng.uniform(*bias_range, size=(n, 1, 3)) * rng.choice([-1.0, 1.0], size=(n, 1, 3))
        return bias + rng.normal(0.0, noise_std, size=(n, w, 3))

    x = np.empty((n, w, len(CHANNELS)), dtype=np.float32)
    x[..., :3] = windows.imu[..., :3] + error(cfg.accel_bias_range, cfg.accel_noise_std)
    x[..., 3:6] = windows.imu[..., 3:] + error(cfg.gyro_bias_range, cfg.gyro_noise_std)

    # Each window ends at a random time into an outage; samples before the outage don't drift.
    end = rng.uniform(0.0, drift.max_outage_s, size=(n, 1))
    tau = np.maximum(end + windows.t - windows.t[:, -1:], 0.0)
    variance_steps = np.diff(tau, axis=1, prepend=0.0) * drift.walk_std**2
    variance_steps[:, 0] += drift.initial_std**2
    error_speed = np.cumsum(rng.normal(size=(n, w)) * np.sqrt(variance_steps), axis=1)
    x[..., 6] = np.abs(windows.speed + error_speed)  # the filter's speed is a norm, so >= 0
    return x


def ekf_speed_errors(seq: OxtsSequence, seed: int) -> np.ndarray:
    """(M, 2) [time since GPS loss, EKF speed error] for every sample inside the long outages of
    one drive and seed. This is the data behind ``SpeedDriftConfig``."""
    sim = simulate_sensors(seq, seed)
    outages = simulate_outages(sim.gps, seq.name, "B", seed)
    result = run_ekf(sim.t, sim.imu.planar, sim.gps, gps_usable=outages.usable)
    error = np.hypot(result.x[:, 2], result.x[:, 3]) - ground_truth(seq).speed
    rows = [
        np.column_stack([sim.t[s:e] - sim.t[s], error[s:e]])
        for s, e in outages.sample_ranges(sim.t)
    ]
    return np.concatenate(rows) if rows else np.empty((0, 2))
