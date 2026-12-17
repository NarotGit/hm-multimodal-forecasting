"""Tests for hm_forecast.evaluation.metrics (synthetic data only)."""

from __future__ import annotations

import random

import numpy as np
import pytest

from hm_forecast.evaluation import metrics as mt

LV = np.array(mt.QUANTILE_LEVELS)
K = len(LV)


def const_q(values, horizon=1):
    """Forecast with the same value at every level: values (rows,) -> (rows, horizon, K)."""
    v = np.asarray(values, dtype=float)
    return np.broadcast_to(v[:, None, None], (len(v), horizon, K)).copy()


def test_the_grid_is_the_19_levels_from_5_to_95_percent():
    assert K == 19 and mt.QUANTILE_LEVELS[0] == 0.05 and mt.QUANTILE_LEVELS[-1] == 0.95
    assert mt.QUANTILE_LEVELS[9] == 0.5 and mt.PERCENTS == tuple(range(5, 100, 5))
    assert mt.level_index(0.9) == 17
    with pytest.raises(mt.MetricsError):
        mt.level_index(0.33)


def test_pinball_loss_by_hand():
    # level 0.5: y=3, q=2 under-forecast costs 0.5 * 1; y=1, q=3 over-forecast costs 0.5 * 2; level 0.9: y=1, q=3 costs 0.1 * 2
    got = mt.pinball_loss(np.array([3.0, 1.0]), np.array([[2.0], [3.0]]), np.array([0.5]))
    assert got[0, 0] == pytest.approx(0.5) and got[1, 0] == pytest.approx(1.0)
    got = mt.pinball_loss(np.array([1.0]), np.array([[3.0]]), np.array([0.9]))
    assert got[0, 0] == pytest.approx(0.2)
    assert mt.pinball_loss(np.array([4.0]), np.array([[4.0]]), np.array([0.3]))[0, 0] == 0.0


def test_pinball_matches_a_plain_python_loop():
    rng = random.Random(1)
    y = np.array([[rng.randint(0, 6) for _ in range(3)] for _ in range(20)])
    q = np.sort(np.array([[[rng.uniform(0, 7) for _ in range(K)] for _ in range(3)] for _ in range(20)]), axis=2)
    acc = mt.MetricAccumulator(3)
    acc.update(y, q)
    total = 0.0
    for i in range(20):
        for s in range(3):
            for k, tau in enumerate(mt.QUANTILE_LEVELS):
                d = y[i, s] - q[i, s, k]
                total += tau * d if d >= 0 else (tau - 1) * d
    assert acc.result()["mean_pinball"] == pytest.approx(total / (20 * 3 * K), rel=1e-12)


def test_constant_forecast_by_hand():
    # q = 2 at every level. y=5: loss = tau*3, mean over levels = 0.5*3 = 1.5. y=0: (tau-1)*(-2), mean = 2*0.5 = 1.0
    acc = mt.MetricAccumulator(1)
    acc.update(np.array([[5], [0]]), const_q([2, 2]))
    r = acc.result()
    assert r["mean_pinball"] == pytest.approx((1.5 + 1.0) / 2)
    assert r["mean_y"] == 2.5 and r["zero_share"] == 0.5 and r["n_rows"] == 2
    assert r["wql"] == pytest.approx(2 * (1.5 + 1.0) / 5.0)  # 2 * sum(pinball per level avg) / sum(y)
    assert r["mae_p50"] == pytest.approx((3 + 2) / 2)
    assert r["below_rate"] == [0.5] * K  # y=0 is <= 2, y=5 is not


def test_the_zero_forecast_has_closed_forms():
    rng = np.random.default_rng(0)
    y = rng.poisson(0.7, size=(500, 7))
    acc = mt.MetricAccumulator(7)
    acc.update(y, np.zeros((500, 7, K)))
    r = acc.result()
    assert r["mean_pinball"] == pytest.approx(LV.mean() * y.mean())
    assert r["wql"] == pytest.approx(2 * LV.mean())
    assert r["mae_p50"] == pytest.approx(y.mean())
    assert r["pinball_by_level"] == pytest.approx(list(LV * y.mean()))


def test_an_oracle_forecast_scores_perfectly():
    rng = np.random.default_rng(2)
    y = rng.integers(0, 9, size=(60, 4))
    acc = mt.MetricAccumulator(4)
    acc.update(y, np.repeat(y[:, :, None].astype(float), K, axis=2))
    r = acc.result()
    assert r["mean_pinball"] == 0 and r["wql"] == 0 and r["mae_p50"] == 0
    assert r["coverage_80"] == r["coverage_90"] == 1 and r["below_rate"] == [1.0] * K


def test_batches_give_the_same_result_as_one_pass():
    rng = np.random.default_rng(3)
    y = rng.poisson(1.2, size=(90, 7))
    q = np.sort(rng.poisson(1.5, size=(90, 7, K)).astype(float), axis=2)
    whole = mt.MetricAccumulator(7)
    whole.update(y, q)
    parts = mt.MetricAccumulator(7)
    for lo, hi in [(0, 13), (13, 13), (13, 60), (60, 90)]:
        parts.update(y[lo:hi], q[lo:hi])
    a, b = whole.result(), parts.result()
    assert a.keys() == b.keys()
    for key in a:
        assert a[key] == pytest.approx(b[key], rel=1e-12), key


def test_coverage_includes_the_interval_ends():
    q = np.zeros((3, 1, K))
    q[:, 0, :] = np.linspace(0, 18, K)  # q05 = 0, q10 = 1, q90 = 17, q95 = 18
    y = np.array([[1], [17], [18]])  # on q10, on q90, above q90 but on q95
    acc = mt.MetricAccumulator(1)
    acc.update(y, q)
    r = acc.result()
    assert r["coverage_80"] == pytest.approx(2 / 3) and r["coverage_90"] == 1.0


def test_below_rate_counts_equal_values_as_below():
    acc = mt.MetricAccumulator(1)
    acc.update(np.array([[2]]), const_q([2]))
    assert acc.result()["below_rate"] == [1.0] * K


def test_crossing_rate():
    q = np.zeros((4, 1, K))
    q[:, 0, :] = np.arange(K)
    q[1, 0, 7], q[1, 0, 8] = 9.0, 3.0  # one crossing row
    acc = mt.MetricAccumulator(1)
    acc.update(np.zeros((4, 1), dtype=int), q)
    assert acc.result()["crossing_rate"] == 0.25


def test_pinball_by_step_separates_the_steps():
    y = np.array([[0, 4]])
    q = np.zeros((1, 2, K))
    acc = mt.MetricAccumulator(2)
    acc.update(y, q)
    r = acc.result()
    assert r["pinball_by_step"][0] == 0 and r["pinball_by_step"][1] == pytest.approx(LV.mean() * 4)


def test_wql_is_none_when_every_target_is_zero():
    acc = mt.MetricAccumulator(1)
    acc.update(np.zeros((3, 1), dtype=int), const_q([0, 1, 0]))
    assert acc.result()["wql"] is None


def test_empty_updates_are_ignored_and_empty_results_refused():
    acc = mt.MetricAccumulator(2)
    acc.update(np.zeros((0, 2), dtype=int), np.zeros((0, 2, K)))
    with pytest.raises(mt.MetricsError):
        acc.result()


@pytest.mark.parametrize(
    "y, q",
    [
        (np.zeros((2, 3), dtype=int), np.zeros((2, 3, K))),  # wrong horizon
        (np.zeros((2, 1), dtype=int), np.zeros((2, 1, K - 1))),  # wrong level count
        (np.zeros((2, 1), dtype=int), np.zeros((3, 1, K))),  # wrong rows
        (np.array([[-1], [0]]), np.zeros((2, 1, K))),  # negative count
        (np.zeros((2, 1), dtype=int), np.full((2, 1, K), np.nan)),  # NaN forecast
        (np.array([[np.nan], [1.0]]), np.zeros((2, 1, K))),  # NaN truth
        (np.zeros(2, dtype=int), np.zeros((2, 1, K))),  # y not 2-D
    ],
)
def test_bad_inputs_are_refused(y, q):
    with pytest.raises(mt.MetricsError):
        mt.MetricAccumulator(1).update(y, q)


@pytest.mark.parametrize("levels", [(0.5, 0.5), (0.0, 0.5), (0.5, 1.0), (0.9, 0.1), ()])
def test_bad_levels_are_refused(levels):
    with pytest.raises(mt.MetricsError):
        mt.MetricAccumulator(1, levels)


def test_a_bad_horizon_is_refused():
    for bad in (0, -1, 1.5):
        with pytest.raises(mt.MetricsError):
            mt.MetricAccumulator(bad)
