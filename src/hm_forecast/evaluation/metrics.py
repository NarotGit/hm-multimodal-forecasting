"""Stage 6, Step 1: probabilistic forecast metrics for the 19-quantile grid (D-010).

A forecast is an array ``q`` of shape (rows, horizon, 19): for each row (one article at one origin)
and each horizon step, the 19 quantiles at levels 0.05, 0.10, ... 0.95. The truth ``y`` has shape
(rows, horizon). Everything is accumulated as exact sums, so the result does not depend on how the
rows are split into batches.

Metrics (proposal D-012, to be confirmed):

* ``mean_pinball``      average pinball (quantile) loss over all rows, steps and 19 levels. Lower is better.
* ``wql``               weighted quantile loss, ``2 * sum(pinball) / sum(y)`` averaged over the levels.
                        Scale-free, so it can be compared across splits. ``None`` if all targets are 0.
* ``pinball_by_level`` / ``pinball_by_step``   the same loss broken down.
* ``below_rate``        share of targets with ``y <= q_level``. A calibrated forecast gives about ``level``.
                        Counts are integers, so a share above the level on a discrete target is normal.
* ``coverage_80/90``    share of targets inside [q10, q90] and [q05, q95] (nominal 0.80 / 0.90).
* ``mae_p50``           mean absolute error of the median.
* ``crossing_rate``     share of (row, step) forecasts whose quantiles are not non-decreasing.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

PERCENTS = tuple(range(5, 100, 5))  # integer percent levels: exact arithmetic for ranks
QUANTILE_LEVELS = tuple(p / 100 for p in PERCENTS)  # 0.05 .. 0.95, 19 levels
N_LEVELS = len(QUANTILE_LEVELS)


class MetricsError(Exception):
    """The forecast or the truth has the wrong shape or contains impossible values."""


def level_index(level: float, levels: tuple[float, ...] = QUANTILE_LEVELS) -> int:
    for i, value in enumerate(levels):
        if abs(value - level) < 1e-9:
            return i
    raise MetricsError(f"level {level} is not on the grid {levels}")


def pinball_loss(y: np.ndarray, q: np.ndarray, levels: np.ndarray) -> np.ndarray:
    """Elementwise pinball loss. ``y`` (...,), ``q`` (..., K), ``levels`` (K,) -> (..., K)."""
    diff = y[..., None] - q
    return np.maximum(levels * diff, (levels - 1.0) * diff)


@dataclass
class MetricAccumulator:
    horizon: int
    levels: tuple[float, ...] = QUANTILE_LEVELS
    n_rows: int = 0  # (row, step) pairs
    y_sum: float = 0.0
    zero_count: int = 0
    abs_err_p50: float = 0.0
    crossings: int = 0
    pinball: np.ndarray = field(init=False)  # (horizon, K) sums
    below: np.ndarray = field(init=False)  # (K,) counts of y <= q
    in80: int = 0
    in90: int = 0
    _lv: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if not isinstance(self.horizon, int) or self.horizon < 1:
            raise MetricsError(f"horizon must be a positive integer, got {self.horizon!r}")
        lv = np.asarray(self.levels, dtype=np.float64)
        if lv.ndim != 1 or lv.size < 1 or np.any(np.diff(lv) <= 0) or lv[0] <= 0 or lv[-1] >= 1:
            raise MetricsError("levels must be strictly increasing and inside (0, 1)")
        self._lv = lv
        self.pinball = np.zeros((self.horizon, lv.size))
        self.below = np.zeros(lv.size, dtype=np.int64)

    def update(self, y: np.ndarray, q: np.ndarray) -> None:
        y = np.asarray(y)
        q = np.asarray(q, dtype=np.float64)
        k = self._lv.size
        if y.ndim != 2 or y.shape[1] != self.horizon:
            raise MetricsError(f"y must have shape (rows, {self.horizon}), got {y.shape}")
        if q.shape != (y.shape[0], self.horizon, k):
            raise MetricsError(f"q must have shape {(y.shape[0], self.horizon, k)}, got {q.shape}")
        if y.shape[0] == 0:
            return
        if not np.all(np.isfinite(q)) or not np.all(np.isfinite(y.astype(np.float64))):
            raise MetricsError("y and q must be finite (no NaN or inf)")
        yf = y.astype(np.float64)
        if np.any(yf < 0):
            raise MetricsError("y contains negative counts")

        n = y.shape[0] * self.horizon
        self.n_rows += n
        self.y_sum += float(yf.sum())
        self.zero_count += int((yf == 0).sum())
        self.pinball += pinball_loss(yf, q, self._lv).sum(axis=0)
        self.below += (yf[..., None] <= q).sum(axis=(0, 1))
        self.crossings += int((np.diff(q, axis=2) < 0).any(axis=2).sum())

        def inside(lo_level: float, hi_level: float) -> int:
            lo, hi = q[..., level_index(lo_level, self.levels)], q[..., level_index(hi_level, self.levels)]
            return int(((yf >= lo) & (yf <= hi)).sum())

        self.in80 += inside(0.10, 0.90)
        self.in90 += inside(0.05, 0.95)
        self.abs_err_p50 += float(np.abs(yf - q[..., level_index(0.50, self.levels)]).sum())

    def result(self) -> dict:
        n = self.n_rows
        if n == 0:
            raise MetricsError("no rows were scored")
        k = self._lv.size
        total = self.pinball.sum()
        by_level = self.pinball.sum(axis=0) / n
        wql = None if self.y_sum == 0 else float(np.mean(2.0 * self.pinball.sum(axis=0) / self.y_sum))
        return {
            "n_rows": n,
            "mean_y": self.y_sum / n,
            "zero_share": self.zero_count / n,
            "mean_pinball": float(total / (n * k)),
            "wql": wql,
            "pinball_by_level": [float(v) for v in by_level],
            "pinball_by_step": [float(v) for v in self.pinball.sum(axis=1) / (n / self.horizon * k)],
            "below_rate": [float(v) for v in self.below / n],
            "coverage_80": self.in80 / n,
            "coverage_90": self.in90 / n,
            "mae_p50": self.abs_err_p50 / n,
            "crossing_rate": self.crossings / n,
            "levels": list(self.levels),
        }
