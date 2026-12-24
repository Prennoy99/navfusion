"""Train the LSTM velocity measurement.

    python -m navfusion.models.train                      # IMU + filter speed (default)
    python -m navfusion.models.train --variant imu        # IMU only, for comparison

Adam, early stopping on the validation likelihood, new sensor errors every epoch. The split is by
drive, never by window: neighbouring windows overlap by 95%, so a random split would put
near-copies of the training data into the validation set. The whole dataset is ~17,000 small
windows and stays in memory, so there are no data-loader processes.

The validation report compares the network with two free alternatives: believing the speed input as
it is, and assuming zero lateral velocity (the non-holonomic constraint). A network that does not
beat them adds nothing to the filter.
"""

from __future__ import annotations

import argparse
import copy
import json
import resource
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch

from navfusion.data.kitti_loader import TRAIN_DRIVES, VAL_DRIVE, load_drive
from navfusion.data.simulators import make_rng
from navfusion.models.lstm_correction import NormStats, VelocityLstm, gaussian_nll, predict
from navfusion.models.training_data import CHANNELS, Windows, corrupt_windows, make_windows

VARIANTS = {"speed": len(CHANNELS), "imu": len(CHANNELS) - 1}  # number of input channels
VAL_REALISATIONS = 5  # fixed noise realisations of the validation drive


def validation_report(model, stats: NormStats, x: np.ndarray, y: np.ndarray, speed) -> dict:
    """RMSE in m/s against the free alternatives, and the calibration of the uncertainty."""
    mean, std = predict(model, stats, x)
    rmse = np.sqrt(np.mean((mean - y) ** 2, axis=0))
    return {
        "rmse_fwd": float(rmse[0]),
        "rmse_fwd_speed_input": float(np.sqrt(np.mean((speed - y[:, 0]) ** 2))),
        "rmse_lat": float(rmse[1]),
        "rmse_lat_zero": float(np.sqrt(np.mean(y[:, 1] ** 2))),
        # mean of (error / predicted std)^2: 1 is ideal, above 1 is overconfident
        "nees_fwd": float(np.mean(((mean - y) / std)[:, 0] ** 2)),
        "nees_lat": float(np.mean(((mean - y) / std)[:, 1] ** 2)),
    }


def train(
    train_windows: Windows,
    val_windows: Windows,
    variant: str = "speed",
    seed: int = 0,
    max_epochs: int = 200,
    patience: int = 20,
    batch_size: int = 256,
    lr: float = 1e-3,
    device: str = "cpu",
    verbose: bool = True,
    on_best: Callable[[dict, NormStats], None] | None = None,
) -> tuple[VelocityLstm, NormStats, dict]:
    """Returns the best model on validation, its normalisation and the training log.

    ``on_best(weights, stats)`` is called whenever the validation likelihood improves, so that an
    interrupted run still leaves its best model behind.
    """
    n_in = VARIANTS[variant]
    torch.manual_seed(seed)

    def inputs(windows: Windows, *stream: str) -> np.ndarray:
        return corrupt_windows(windows, make_rng(seed, *stream))

    x0 = inputs(train_windows, "lstm-train", "0")
    stats = NormStats.from_training_data(x0[..., :n_in], train_windows.target, CHANNELS[:n_in])
    x_mean, x_std = np.array(stats.input_mean), np.array(stats.input_std)
    y_mean, y_std = np.array(stats.target_mean), np.array(stats.target_std)

    def tensor(a: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(a, dtype=torch.float32, device=device)

    # Fixed validation noise, so the early-stopping curve moves only because the model changes.
    x_val = np.concatenate(
        [inputs(val_windows, "lstm-val", str(r)) for r in range(VAL_REALISATIONS)]
    )
    y_val = np.tile(val_windows.target, (VAL_REALISATIONS, 1))
    x_val_t = tensor((x_val[..., :n_in] - x_mean) / x_std)
    y_val_t = tensor((y_val - y_mean) / y_std)
    y_train = tensor((train_windows.target - y_mean) / y_std)

    model = VelocityLstm(n_in).to(device)
    optimiser = torch.optim.Adam(model.parameters(), lr=lr)
    best, best_epoch, best_state = np.inf, 0, None
    history = []
    start = time.perf_counter()
    for epoch in range(1, max_epochs + 1):
        x = inputs(train_windows, "lstm-train", str(epoch))[..., :n_in]
        x = tensor((x - x_mean) / x_std)
        model.train()
        order = torch.randperm(len(x))
        total = 0.0
        for idx in order.split(batch_size):
            idx = idx.to(device)
            loss = gaussian_nll(*model(x[idx]), y_train[idx])
            optimiser.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimiser.step()
            total += loss.item() * len(idx)
        model.eval()
        with torch.no_grad():
            val = gaussian_nll(*model(x_val_t), y_val_t).item()
        history.append({"epoch": epoch, "train_nll": total / len(x), "val_nll": val})
        if val < best:
            best, best_epoch, best_state = val, epoch, copy.deepcopy(model.state_dict())
            if on_best is not None:
                on_best(best_state, stats)
        if verbose and (epoch == 1 or epoch % 5 == 0):
            print(f"  epoch {epoch:3d}  train {total / len(x):+.3f}  val {val:+.3f}  "
                  f"best {best:+.3f} @ {best_epoch}  {time.perf_counter() - start:.0f} s",
                  flush=True)
        if epoch - best_epoch >= patience:
            break

    model.load_state_dict(best_state)
    log = {
        "variant": variant,
        "seed": seed,
        "best_epoch": best_epoch,
        "seconds": time.perf_counter() - start,
        "validation": validation_report(model, stats, x_val[..., :n_in], y_val, x_val[:, -1, 6]),
        "history": history,
    }
    return model, stats, log


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--variant", choices=VARIANTS, default="speed")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=200, help="upper limit; stops early")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--threads", type=int, default=4, help="CPU threads")
    parser.add_argument("--out", type=Path, default=Path("models"))
    args = parser.parse_args()
    torch.set_num_threads(args.threads)

    train_windows = make_windows(load_drive(d) for d in TRAIN_DRIVES)
    val_windows = make_windows([load_drive(VAL_DRIVE)])
    print(f"{len(train_windows)} training and {len(val_windows)} validation windows, "
          f"variant '{args.variant}', seed {args.seed}, {args.device}")
    suffix = "" if args.variant == "speed" else "_imu_only"
    args.out.mkdir(parents=True, exist_ok=True)

    def save(weights: dict, stats: NormStats) -> None:
        cpu = {k: v.cpu() for k, v in weights.items()}
        torch.save(cpu, args.out / f"lstm_correction{suffix}.pt")
        stats.save(args.out / f"norm_stats{suffix}.json")

    _, _, log = train(train_windows, val_windows, args.variant, args.seed,
                      max_epochs=args.epochs, device=args.device, on_best=save)
    (args.out / f"training_log{suffix}.json").write_text(json.dumps(log, indent=2) + "\n")

    v = log["validation"]
    print(f"best epoch {log['best_epoch']}, {log['seconds']:.0f} s, peak memory "
          f"{resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1048576:.1f} GB")
    print(f"  forward RMSE {v['rmse_fwd']:.3f} m/s   (speed input as is: "
          f"{v['rmse_fwd_speed_input']:.3f})   NEES {v['nees_fwd']:.2f} (ideal 1)")
    print(f"  lateral RMSE {v['rmse_lat']:.3f} m/s   (assuming zero:     "
          f"{v['rmse_lat_zero']:.3f})   NEES {v['nees_lat']:.2f} (ideal 1)")


if __name__ == "__main__":
    main()
