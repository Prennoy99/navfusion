"""GPS outage simulation: lost fraction, gap lengths, warm-up, spacing, reproducibility."""

import numpy as np
import pytest

from navfusion.data.gps_dropout import DropoutConfig, simulate_outages
from navfusion.data.simulators import GpsMeasurements


def gps_track(duration_s: float, rng_seed: int = 0) -> GpsMeasurements:
    """1 Hz GPS epochs on a KITTI-like 10 Hz timeline with 0.10 / 0.11 s steps."""
    rng = np.random.default_rng(rng_seed)
    steps = rng.choice([0.10, 0.11], size=int(duration_s * 10.5))
    t_imu = np.concatenate([[0.0], np.cumsum(steps)])
    t_imu = t_imu[t_imu <= duration_s]
    idx = np.unique(np.searchsorted(t_imu, np.arange(0.0, t_imu[-1] + 1e-9, 1.0) - 1e-9))
    return GpsMeasurements(idx=idx, t=t_imu[idx], pos=np.zeros((len(idx), 2)), sigma_m=2.5)


def runs(lengths):
    """Lengths of the consecutive-False runs in a bool array, and the True runs between them."""
    edges = np.flatnonzero(np.diff(np.r_[1, lengths.astype(int), 1]))
    lost = edges[1::2] - edges[0::2]
    good_between = edges[2::2] - edges[1:-1:2]
    return lost, good_between


SEEDS = range(20)
CFG = DropoutConfig()


@pytest.mark.parametrize("duration", [114.0, 290.0, 540.0])  # shortest test drive .. longest
def test_pattern_a_fraction_and_gap_lengths(duration):
    gps = gps_track(duration)
    eligible = gps.t >= CFG.warmup_s
    for seed in SEEDS:
        out = simulate_outages(gps, "drive", "A", seed)
        n_lost = np.sum(~out.usable)
        assert n_lost == round(CFG.a_fraction * eligible.sum())
        lost, good = runs(out.usable[eligible])
        assert lost.min() >= 1 and lost.max() <= 3
        assert good.min() >= CFG.a_min_between


@pytest.mark.parametrize("duration", [114.0, 121.0, 290.0, 540.0])
def test_pattern_b_block_lengths_and_spacing(duration):
    gps = gps_track(duration)
    for seed in SEEDS:
        out = simulate_outages(gps, "drive", "B", seed)
        assert len(out) >= 1
        lost, good = runs(out.usable)
        assert lost.min() >= 10 and lost.max() <= 15
        if len(good):
            assert good.min() >= CFG.b_min_between
    # A ~290 s drive leaves ~230 s after warm-up: room for 4-5 blocks.
    assert 4 <= len(simulate_outages(gps_track(290.0), "drive", "B", 0)) <= 6


@pytest.mark.parametrize("duration", [114.0, 121.0, 290.0, 540.0])
def test_pattern_c_blocks_are_30_epochs(duration):
    gps = gps_track(duration)
    for seed in SEEDS:
        out = simulate_outages(gps, "drive", "C", seed)
        lost, good = runs(out.usable)
        assert len(out) >= 1 and np.all(lost == 30)
        if len(good):
            assert good.min() >= CFG.c_min_between


def test_short_drives_fit_one_30_s_outage():
    for duration in (114.0, 121.0):  # the two test drives
        assert len(simulate_outages(gps_track(duration), "drive", "C", 0)) == 1


@pytest.mark.parametrize("pattern", ["A", "B", "C"])
def test_warmup_and_gps_returns(pattern):
    gps = gps_track(290.0)
    for seed in SEEDS:
        out = simulate_outages(gps, "drive", pattern, seed)
        assert np.all(out.usable[gps.t < CFG.warmup_s])
        assert out.usable[-1]  # GPS always comes back before the end
        assert np.all(out.intervals[:, 0] >= CFG.warmup_s)


@pytest.mark.parametrize("pattern", ["A", "B", "C"])
def test_reproducible_and_seed_dependent(pattern):
    gps = gps_track(290.0)
    a = simulate_outages(gps, "drive", pattern, 3)
    b = simulate_outages(gps, "drive", pattern, 3)
    np.testing.assert_array_equal(a.usable, b.usable)
    assert not np.array_equal(a.usable, simulate_outages(gps, "drive", pattern, 4).usable)
    assert not np.array_equal(a.usable, simulate_outages(gps, "other", pattern, 3).usable)


def test_intervals_and_masks_are_consistent():
    gps = gps_track(290.0)
    out = simulate_outages(gps, "drive", "B", 1)
    # Every lost epoch lies inside an interval, every usable one outside.
    np.testing.assert_array_equal(out.mask(gps.t), ~out.usable)
    # Interval end = the epoch at which GPS returns, which is usable.
    for (s, e), (ks, ke) in zip(out.intervals, out.sample_ranges(gps.t), strict=True):
        assert gps.t[ks] == s and gps.t[ke] == e
        assert not out.usable[ks] and out.usable[ke]
        assert 10.0 <= e - s <= 15.5  # 10-15 lost epochs; KITTI epochs jitter by tens of ms


def test_lost_epochs_spread_over_the_drive():
    """Placement is uniform: over many seeds, the lost epochs cover the whole eligible span."""
    gps = gps_track(290.0)
    lost_count = np.zeros(len(gps))
    for seed in range(200):
        lost_count += ~simulate_outages(gps, "drive", "A", seed).usable
    eligible = lost_count[gps.t >= CFG.warmup_s][:-1]
    assert eligible.min() > 0
    assert eligible.max() < 3 * eligible.mean()


def test_unknown_pattern():
    with pytest.raises(ValueError):
        simulate_outages(gps_track(120.0), "drive", "Z", 0)
