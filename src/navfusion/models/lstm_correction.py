"""LSTM that measures the car's body-frame velocity from 2 s of IMU data, with its uncertainty.

    [ax, ay, az, wx, wy, wz, speed] x 20  ->  2-layer LSTM (64)  ->  [v_fwd, v_lat] and variances

The network is a *sensor*, not a correction: it outputs a velocity and how much to trust it, and
the EKF decides through its Kalman gain what to do with that. Training minimises the Gaussian
negative log-likelihood

    L = 1/2 [ log s^2 + (v - mu)^2 / s^2 ]

which rewards honest uncertainty. Claiming a small s^2 is expensive when the error is large, and
claiming a large one costs log s^2 even when the error is small.

Inputs and targets are normalised with statistics of the training set, stored next to the weights.
``predict`` takes and returns physical units.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

LOGVAR_RANGE = (-12.0, 6.0)  # normalised units; keeps exp() finite early in training


@dataclass(frozen=True)
class NormStats:
    """Training-set mean and standard deviation per input channel and per target."""

    channels: list[str]
    input_mean: list[float]
    input_std: list[float]
    target_mean: list[float]
    target_std: list[float]

    @classmethod
    def from_training_data(cls, x: np.ndarray, y: np.ndarray, channels) -> NormStats:
        def std(a: np.ndarray) -> list[float]:
            s = a.std(axis=0)
            return np.where(s > 0, s, 1.0).tolist()  # a constant channel is only centred

        flat = x.reshape(-1, x.shape[-1]).astype(np.float64)
        return cls(
            channels=list(channels),
            input_mean=flat.mean(axis=0).tolist(),
            input_std=std(flat),
            target_mean=y.mean(axis=0).tolist(),
            target_std=std(y),
        )

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2) + "\n")

    @classmethod
    def load(cls, path: str | Path) -> NormStats:
        return cls(**json.loads(Path(path).read_text()))


class VelocityLstm(nn.Module):
    """(B, W, C) normalised windows -> normalised mean (B, 2) and log-variance (B, 2)."""

    def __init__(self, input_size: int = 7, hidden_size: int = 64, num_layers: int = 2):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.head = nn.Linear(hidden_size, 4)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out, _ = self.lstm(x)
        mean, logvar = self.head(out[:, -1]).chunk(2, dim=-1)
        return mean, logvar.clamp(*LOGVAR_RANGE)


def gaussian_nll(mean: torch.Tensor, logvar: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Mean Gaussian negative log-likelihood, without the constant log(2 pi) / 2."""
    return 0.5 * (logvar + (target - mean) ** 2 * torch.exp(-logvar)).mean()


@torch.no_grad()
def predict(
    model: VelocityLstm, stats: NormStats, x: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Physical windows (B, W, C) -> velocity mean and std, both (B, 2) in m/s."""
    model.eval()
    device = next(model.parameters()).device
    z = (x - np.array(stats.input_mean)) / np.array(stats.input_std)
    mean, logvar = model(torch.as_tensor(z, dtype=torch.float32, device=device))
    scale = np.array(stats.target_std)
    mean = mean.cpu().numpy() * scale + np.array(stats.target_mean)
    return mean, np.exp(0.5 * logvar.cpu().numpy()) * scale


def load_model(weights: str | Path, stats: str | Path) -> tuple[VelocityLstm, NormStats]:
    norm = NormStats.load(stats)
    model = VelocityLstm(input_size=len(norm.channels))
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    return model.eval(), norm
