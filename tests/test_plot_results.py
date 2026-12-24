"""The results figures are drawn from saved runs and show the numbers of the evaluation."""

import csv
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from navfusion.data.kitti_loader import TEST_DRIVES
from navfusion.evaluation.run_eval import evaluate_run
from navfusion.visualization import plot_results

from .conftest import circle_drive


@pytest.fixture(scope="module")
def results(tmp_path_factory):
    """Saved runs of a synthetic drive under the names of the two test drives."""
    folder = tmp_path_factory.mktemp("results")
    rows = {}
    for pattern in "ABC":
        rows[pattern], tracks = evaluate_run(circle_drive(duration=130.0), pattern, seed=0)
        single = {k: v.astype(np.float32) if v.dtype == np.float64 else v
                  for k, v in tracks.items()}
        for drive in TEST_DRIVES:
            np.savez_compressed(folder / f"{drive}_{pattern}_seed0.npz", **single)
    return folder, rows


def test_saved_runs_give_the_reported_errors(results):
    folder, rows = results
    for pattern in "ABC":
        run = plot_results.load_run(folder, TEST_DRIVES[0], pattern, 0)
        for row in rows[pattern]:
            end = [run.error(row["method"])[b - 1] for _, b in run.ranges()]
            assert len(end) == row["n_outages"]
            assert np.mean(end) == pytest.approx(row["outage_end_error"], abs=1e-3)


def test_figures_and_animation_are_written(results, tmp_path):
    folder, _ = results
    plot_results.plot_all_outages(folder, tmp_path / "all.png")
    plot_results.plot_drives(folder, tmp_path / "drives.png")
    plot_results.animate_outage(folder, tmp_path / "outage.gif", speedup=80.0)
    for name in ("all.png", "drives.png", "outage.gif"):
        with Image.open(tmp_path / name) as image:
            assert min(image.size) > 300
            if name.endswith("gif"):
                assert image.n_frames > 3


def test_the_committed_results_are_consistent():
    """metrics.csv and the saved trajectories come from the same evaluation."""
    folder = Path(__file__).parents[1] / "results"
    with open(folder / "metrics.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2 * 3 * 5 * 3  # drives x patterns x seeds x methods
    for row in rows:
        run = plot_results.load_run(folder, row["drive"], row["pattern"], int(row["seed"]))
        end = [run.error(row["method"])[b - 1] for _, b in run.ranges()]
        assert len(end) == int(row["n_outages"])
        assert np.mean(end) == pytest.approx(float(row["outage_end_error"]), abs=2e-3)
