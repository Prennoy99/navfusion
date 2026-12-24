"""Seeded GPS outage simulation: which 1 Hz GPS epochs are lost.

Outages remove whole GPS epochs; the IMU stream is never touched (a tunnel blocks the satellites,
not the accelerometers). Three patterns cover the regimes that matter in practice:

* **Pattern A, intermittent:** 10% of the GPS epochs are lost in short gaps of 1-3 epochs
  (urban canyon, overpasses, trees). The filter rarely goes more than a few seconds without a fix.
* **Pattern B, long outages:** blocks of 10-15 consecutive lost epochs with at least 30 s of GPS
  between them (tunnels, parking structures). This is where dead reckoning drifts badly and a
  better velocity source pays off.
* **Pattern C, 30 s outages:** blocks of exactly 30 lost epochs, again at least 30 s apart (a
  700 m tunnel at 80 km/h). Small speed and heading errors have time to grow into metres. Longer
  blocks would not fit: the test drives last about 2 minutes, warm-up included.

No outage starts within the first 60 s of a drive, so the filter's bias estimates have time to
converge first, and every outage ends before the last epoch, so the GPS always comes back and
the "error when GPS returns" can be measured.

**Placement.** Both patterns use the same procedure. Draw gap lengths, then scatter them uniformly
over the eligible epochs subject to a minimum number of good epochs between consecutive gaps.
The free epochs left after the gaps and mandatory spacings ("slack") are split into k + 1 random
bins (before the first gap, between gaps, after the last one), a uniform random composition.
Patterns B and C place as many blocks as fit, to get as many outages as possible out of the short
test drives.

**Reproducibility.** ``simulate_outages(gps, drive, pattern, seed)`` draws from the named stream
``make_rng(seed, "dropout", drive, pattern)``. Every method evaluated with the same seed sees
the same outages, and the outages are independent of the GPS and IMU noise streams.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from navfusion.data.simulators import GpsMeasurements, make_rng

PATTERNS = ("A", "B", "C")


@dataclass(frozen=True)
class DropoutConfig:
    warmup_s: float = 60.0  # no outage starts before this (bias convergence)
    # Pattern A: intermittent short gaps
    a_fraction: float = 0.10  # share of the eligible epochs that are lost
    a_gap_epochs: tuple[int, int] = (1, 3)  # inclusive range of gap lengths
    a_min_between: int = 1  # good epochs between gaps, so that gaps never merge
    # Pattern B: long outages
    b_block_epochs: tuple[int, int] = (10, 15)
    b_min_between: int = 30
    # Pattern C: 30 s outages
    c_block_epochs: tuple[int, int] = (30, 30)
    c_min_between: int = 30


@dataclass(frozen=True)
class GpsOutages:
    """Simulated outages for one drive, pattern and seed."""

    usable: np.ndarray  # (M,) bool per GPS epoch: False = lost
    intervals: np.ndarray  # (K, 2) [t_first_lost_epoch, t_gps_returns) per outage [s]
    pattern: str

    def __len__(self) -> int:
        return len(self.intervals)

    def mask(self, t: np.ndarray) -> np.ndarray:
        """(N,) bool over a timeline: True inside an outage interval."""
        inside = np.zeros(len(t), dtype=bool)
        for start, end in self.intervals:
            inside |= (t >= start) & (t < end)
        return inside

    def sample_ranges(self, t: np.ndarray) -> list[tuple[int, int]]:
        """Each outage as an index range [k_start, k_end) on timeline ``t``.

        k_end is the sample at which the returning GPS fix arrives.
        """
        return [(int(np.searchsorted(t, s)), int(np.searchsorted(t, e))) for s, e in self.intervals]


def _place_gaps(
    lengths: np.ndarray, n_slots: int, min_between: int, rng: np.random.Generator
) -> np.ndarray:
    """Start offsets (within ``n_slots``) for gaps of the given lengths, in order.

    One good epoch is reserved after the last gap so that the GPS comes back before the end.
    """
    k = len(lengths)
    slack = n_slots - int(lengths.sum()) - min_between * (k - 1) - 1
    if slack < 0:
        raise ValueError("gaps do not fit")
    # Uniform random composition of `slack` into k + 1 non-negative parts (stars and bars).
    bars = np.sort(rng.choice(slack + k, size=k, replace=False))
    parts = np.diff(np.concatenate([[-1], bars, [slack + k]])) - 1
    spacing = np.r_[0, np.full(k - 1, min_between)]
    return np.cumsum(parts[:k] + spacing) + np.r_[0, np.cumsum(lengths[:-1])]


def _draw_lengths_a(n_eligible: int, cfg: DropoutConfig, rng: np.random.Generator) -> np.ndarray:
    """Gap lengths in [lo, hi] summing to exactly round(fraction * n_eligible)."""
    target = int(round(cfg.a_fraction * n_eligible))
    lo, hi = cfg.a_gap_epochs
    lengths: list[int] = []
    while sum(lengths) < target:
        lengths.append(int(rng.integers(lo, hi + 1)))
    excess = sum(lengths) - target
    if excess:  # shorten the last gap, or drop it if it would fall below the minimum length
        if lengths[-1] - excess >= lo:
            lengths[-1] -= excess
        else:
            lengths.pop()
            # The remaining deficit is < lo <= hi; spread it over gaps that have room to grow.
            deficit = target - sum(lengths)
            for i in range(len(lengths)):
                grow = min(deficit, hi - lengths[i])
                lengths[i] += grow
                deficit -= grow
    return np.array(lengths, dtype=int)


def _draw_block_lengths(
    n_eligible: int, block_epochs: tuple[int, int], min_between: int, rng: np.random.Generator
) -> np.ndarray:
    """As many block lengths as fit, each followed by the minimum spacing."""
    lo, hi = block_epochs
    lengths: list[int] = []
    while True:
        nxt = int(rng.integers(lo, hi + 1))
        needed = sum(lengths) + nxt + min_between * len(lengths) + 1
        if needed > n_eligible:
            return np.array(lengths, dtype=int)
        lengths.append(nxt)


def simulate_outages(
    gps: GpsMeasurements,
    drive: str,
    pattern: str,
    seed: int,
    config: DropoutConfig | None = None,
) -> GpsOutages:
    """Outages of ``pattern`` ("A", "B" or "C") for one drive and seed."""
    if pattern not in PATTERNS:
        raise ValueError(f"pattern must be one of {PATTERNS}, got {pattern!r}")
    cfg = config or DropoutConfig()
    rng = make_rng(seed, "dropout", drive, pattern)
    first = int(np.searchsorted(gps.t, gps.t[0] + cfg.warmup_s - 1e-9))
    n_eligible = len(gps) - first

    if pattern == "A":
        lengths, min_between = _draw_lengths_a(n_eligible, cfg, rng), cfg.a_min_between
    else:
        blocks, min_between = (
            (cfg.b_block_epochs, cfg.b_min_between)
            if pattern == "B"
            else (cfg.c_block_epochs, cfg.c_min_between)
        )
        lengths = _draw_block_lengths(n_eligible, blocks, min_between, rng)

    usable = np.ones(len(gps), dtype=bool)
    intervals = np.empty((0, 2))
    if len(lengths):
        starts = first + _place_gaps(lengths, n_eligible, min_between, rng)
        for s, n in zip(starts, lengths, strict=True):
            usable[s : s + n] = False
        intervals = np.column_stack([gps.t[starts], gps.t[starts + lengths]])
    return GpsOutages(usable=usable, intervals=intervals, pattern=pattern)
