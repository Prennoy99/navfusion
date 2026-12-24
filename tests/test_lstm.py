"""LSTM velocity measurement: shapes, loss, save / load, and that training learns something."""

import json
from pathlib import Path

import numpy as np
import pytest

from .conftest import circle_drive

torch = pytest.importorskip("torch", reason="needs the [train] extra")

from navfusion.models.lstm_correction import (  # noqa: E402
    NormStats,
    VelocityLstm,
    gaussian_nll,
    load_model,
    predict,
)
from navfusion.models.train import train  # noqa: E402
from navfusion.models.training_data import make_windows  # noqa: E402


def test_nll_matches_pytorch() -> None:
    torch.manual_seed(0)
    mean, logvar, y = torch.randn(3, 50, 2)
    expected = torch.nn.functional.gaussian_nll_loss(mean, y, logvar.exp())
    torch.testing.assert_close(gaussian_nll(mean, logvar, y), expected)


def test_nll_is_minimal_at_the_true_variance() -> None:
    torch.manual_seed(0)
    y = 0.5 * torch.randn(20000, 1)
    logvars = torch.linspace(-3, 1, 41)
    losses = [gaussian_nll(torch.zeros_like(y), lv.expand_as(y), y).item() for lv in logvars]
    assert abs(logvars[int(np.argmin(losses))].item() - np.log(0.25)) < 0.11


def test_save_and_load_give_the_same_predictions(tmp_path) -> None:
    x = np.random.default_rng(0).normal(size=(8, 20, 6)).astype(np.float32)
    y = np.random.default_rng(1).normal(10.0, 3.0, size=(8, 2))
    stats = NormStats.from_training_data(x, y, ("ax", "ay", "az", "wx", "wy", "wz"))
    model = VelocityLstm(input_size=6)
    torch.save(model.state_dict(), tmp_path / "m.pt")
    stats.save(tmp_path / "s.json")
    mean, std = predict(model, stats, x)
    mean2, std2 = predict(*load_model(tmp_path / "m.pt", tmp_path / "s.json"), x)
    np.testing.assert_allclose(mean, mean2)
    np.testing.assert_allclose(std, std2)
    assert mean.shape == std.shape == (8, 2) and (std > 0).all()


def test_training_learns_and_is_reproducible() -> None:
    """Speeds 6 / 10 / 14 m/s on circles: the network has to tell them apart."""
    windows = make_windows([circle_drive(duration=40.0, speed=v) for v in (6.0, 10.0, 14.0)])
    runs = [
        train(windows, windows, seed=0, max_epochs=6, batch_size=64, verbose=False)[2]
        for _ in range(2)
    ]
    assert runs[0]["validation"]["rmse_fwd"] < 1.0  # the speeds spread by 3.3 m/s
    assert runs[0]["history"] == runs[1]["history"]


@pytest.mark.parametrize(("suffix", "channels"), [("", 7), ("_imu_only", 6)])
def test_the_committed_networks_load_and_run(suffix, channels) -> None:
    folder = Path(__file__).parents[1] / "models"
    model, stats = load_model(folder / f"lstm_correction{suffix}.pt",
                              folder / f"norm_stats{suffix}.json")
    assert len(stats.channels) == channels
    # Driving straight at 10 m/s: gravity on az, everything else quiet.
    window = np.zeros((1, 20, 7))
    window[..., 2], window[..., 6] = 9.81, 10.0
    mean, std = predict(model, stats, window[..., :channels])
    assert np.isfinite(mean).all() and (std > 0).all()
    assert abs(mean[0, 1]) < 0.5  # a car barely moves sideways
    if channels == 7:
        assert mean[0, 0] == pytest.approx(10.0, abs=1.0)  # it follows its speed input
    log = json.loads((folder / f"training_log{suffix}.json").read_text())
    assert log["best_epoch"] < len(log["history"])
