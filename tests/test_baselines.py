"""Tests for hm_forecast.evaluation.baselines (synthetic data only)."""

from __future__ import annotations

import json
import random
from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest

from hm_forecast.data import splits
from hm_forecast.evaluation import baselines as bl
from hm_forecast.evaluation import metrics as mt
from hm_forecast.features import origin_dataset as ds
from hm_forecast.features import origin_grid as og

D = date
REAL_SPLITS = {
    "horizon_days": 7,
    "lookback_days": 28,
    "origin_step_days": 1,
    "train_first_origin": D(2018, 10, 17),
    "validation_target_start": D(2020, 6, 3),
    "test_target_start": D(2020, 7, 29),
    "target_end": D(2020, 9, 22),
}
DATA_START = D(2018, 9, 20)
LAST_VISIBLE = D(2020, 7, 28)
LEVELS = mt.QUANTILE_LEVELS
PCT = np.array(mt.PERCENTS)


def make_counts(rows) -> pl.DataFrame:
    return pl.DataFrame(rows, schema={"article_id": pl.String, "date": pl.Date, "n_events": pl.Int32}, orient="row")


def synthetic_counts(seed: int = 0, n_articles: int = 40) -> pl.DataFrame:
    rng = random.Random(seed)
    n_days = (LAST_VISIBLE - DATA_START).days + 1
    rows = [("9999999999", DATA_START, 1), ("9999999999", LAST_VISIBLE, 1)]
    for k in range(n_articles):
        begin = rng.randrange(0, n_days - 30)
        end = min(n_days, begin + rng.randrange(20, 250))
        p = rng.choice([0.1, 0.3, 0.6])
        for off in range(begin, end):
            if rng.random() < p:
                rows.append((f"{k:010d}", DATA_START + timedelta(days=off), rng.randint(1, 5)))
    return make_counts(rows)


@pytest.fixture(scope="module")
def cfg() -> dict:
    return splits.settings({"splits": dict(REAL_SPLITS)})


@pytest.fixture(scope="module")
def counts() -> pl.DataFrame:
    return synthetic_counts()


@pytest.fixture(scope="module")
def origins(cfg) -> list[date]:
    return splits.origins(cfg, "train")[100::120]


def ref_quantile(values: list[float], pct: int) -> float:
    """Inverted-CDF quantile with exact integer ranks, in plain Python."""
    vals = sorted(v for v in values if v == v)
    if not vals:
        return 0.0
    rank = -(-pct * len(vals) // 100)  # ceil(pct * n / 100)
    return vals[min(max(rank, 1), len(vals)) - 1]


# ---------------------------------------------------------------- rank quantiles


def test_rank_quantiles_equal_the_plain_python_reference():
    rng = random.Random(5)
    rows = []
    for _ in range(200):
        n = rng.randint(1, 28)
        row = [float(rng.randint(0, 6)) for _ in range(n)] + [float("nan")] * (28 - n)
        rng.shuffle(row)
        rows.append(row)
    hist = np.array(rows)
    got, n_obs = bl.rank_quantiles(hist, PCT)
    for i, row in enumerate(rows):
        assert n_obs[i] == sum(v == v for v in row)
        assert list(got[i]) == [ref_quantile(row, int(p)) for p in PCT]


def test_rank_boundaries_have_no_float_noise():
    # 20 values 1..20: level 0.05 is exactly rank 1 (0.05 * 20 is 1.0000000000000002 in floats)
    got, _ = bl.rank_quantiles(np.arange(1.0, 21.0)[None, :], PCT)
    assert got[0, 0] == 1 and got[0, 9] == 10 and got[0, 18] == 19
    # 7 values: level 0.5 -> ceil(3.5) = rank 4
    got, _ = bl.rank_quantiles(np.arange(1.0, 8.0)[None, :], PCT)
    assert got[0, 9] == 4


def test_masked_days_are_not_zeros():
    row = np.array([[np.nan] * 25 + [3.0, 3.0, 3.0]])
    got, n_obs = bl.rank_quantiles(row, PCT)
    assert n_obs[0] == 3 and list(got[0]) == [3.0] * 19


def test_a_row_with_nothing_observed_gives_zero_and_zero_count():
    got, n_obs = bl.rank_quantiles(np.full((1, 7), np.nan), PCT)
    assert n_obs[0] == 0 and list(got[0]) == [0.0] * 19


def test_levels_must_be_whole_percents():
    with pytest.raises(bl.BaselineError):
        bl._percents((0.05, 0.125))


# ---------------------------------------------------------------- forecasters


def hist_of(n=6, seed=0):
    rng = np.random.default_rng(seed)
    h = rng.poisson(1.0, size=(n, 28)).astype(float)
    h[0, :10] = np.nan  # an article that started selling 10 days into the window
    return h


def test_forecast_shapes_and_monotone_quantiles():
    h = hist_of()
    for name, fn in bl.FORECASTERS.items():
        q = fn(h, 7, LEVELS)
        assert q.shape == (6, 7, 19), name
        assert np.all(np.diff(q, axis=2) >= 0), name


def test_zero_baseline_is_zero():
    assert not bl.forecast_zero(hist_of(), 7, LEVELS).any()


def test_empirical_7_uses_only_the_last_7_days():
    h = hist_of()
    base = bl.forecast_empirical_7(h, 7, LEVELS)
    h2 = h.copy()
    h2[:, :21] = 99.0
    assert np.array_equal(base, bl.forecast_empirical_7(h2, 7, LEVELS))
    h3 = h.copy()
    h3[:, 21:] += 5.0
    assert not np.array_equal(base, bl.forecast_empirical_7(h3, 7, LEVELS))


def test_empirical_forecasts_repeat_over_the_horizon():
    q = bl.forecast_empirical_28(hist_of(), 7, LEVELS)
    assert all(np.array_equal(q[:, 0, :], q[:, s, :]) for s in range(7))


def test_weekday_baseline_reads_the_same_weekday_lags():
    # lag L sits at column 27 - L. Horizon step s looks at lags 7k - s for k = 1..4.
    h = np.zeros((1, 28))
    for step in range(1, 8):
        h[0, :] = 0.0
        for k, value in zip(range(1, 5), (10.0, 20.0, 30.0, 40.0)):
            h[0, 27 - (7 * k - step)] = value
        q = bl.forecast_weekday_28(h, 7, LEVELS)[0, step - 1]
        assert sorted(set(q)) == [10.0, 20.0, 30.0, 40.0], step
        assert q[mt.level_index(0.5)] == 20.0  # ceil(0.5 * 4) = rank 2
        assert q[0] == 10.0 and q[-1] == 40.0


def test_weekday_baseline_falls_back_to_empirical_28_when_no_same_weekday_is_observed():
    h = np.full((1, 28), np.nan)
    h[0, 27] = 4.0  # only the origin day is observed (lag 0): steps 1..7 look at lags 6..0 at k=1... see below
    # step 7 reads lag 0 (k=1), so it has a value; steps 1..6 read lags 6..1, 13..8, 20..15, 27..22 -> none observed
    q = bl.forecast_weekday_28(h, 7, LEVELS)
    fb = bl.forecast_empirical_28(h, 7, LEVELS)
    for step in range(6):
        assert np.array_equal(q[0, step], fb[0, step])
    assert list(q[0, 6]) == [4.0] * 19


def test_weekday_baseline_ignores_masked_values_in_its_ranks():
    h = np.full((1, 28), np.nan)
    h[0, 27 - 6] = 8.0  # step 1, k=1 observed; k=2..4 masked
    q = bl.forecast_weekday_28(h, 7, LEVELS)
    assert list(q[0, 0]) == [8.0] * 19


def test_bad_windows_are_refused():
    with pytest.raises(bl.BaselineError):
        bl.forecast_weekday_28(np.zeros((1, 14)), 7, LEVELS)
    with pytest.raises(bl.BaselineError):
        bl._forecast_empirical(np.zeros((1, 14)), 7, LEVELS, 28)


# ---------------------------------------------------------------- grid and target adapters


def test_history_matrix_columns_are_lags(cfg, counts, origins):
    o = origins[1]
    grid = og.build_origin_grid(counts, o, 28, og.data_start_of(cfg))
    hist, ids = bl.history_matrix(grid)
    assert hist.shape == (grid.articles.height, 28) and ids == grid.articles["article_id"].to_list()
    rows = {(a, d): n for a, d, n in counts.iter_rows()}
    first = {}
    for a, d, _ in counts.iter_rows():
        if d <= o:
            first[a] = min(first.get(a, d), d)
    for i, a in enumerate(ids):
        for lag in range(28):
            day = o - timedelta(days=lag)
            want = np.nan if day < first[a] else float(rows.get((a, day), 0))
            got = hist[i, 27 - lag]
            assert (np.isnan(want) and np.isnan(got)) or want == got


def test_history_does_not_depend_on_anything_after_the_origin(cfg, counts, origins):
    o = origins[1]
    altered = counts.with_columns(
        n_events=pl.when(pl.col("date") > o).then(pl.col("n_events") * 7 + 1).otherwise(pl.col("n_events")).cast(pl.Int32)
    )
    a = bl.history_matrix(og.build_origin_grid(counts, o, 28, og.data_start_of(cfg)))[0]
    b = bl.history_matrix(og.build_origin_grid(altered, o, 28, og.data_start_of(cfg)))[0]
    assert np.array_equal(a, b, equal_nan=True)
    for fn in bl.FORECASTERS.values():
        assert np.array_equal(fn(a, 7, LEVELS), fn(b, 7, LEVELS))


# ---------------------------------------------------------------- the run


def test_run_matches_a_plain_python_scoring_of_one_origin(cfg, counts, origins):
    o = origins[2]
    run = bl.run_baselines(counts, cfg, [o], names=("empirical_28", "zero"))
    rows = {(a, d): n for a, d, n in counts.iter_rows()}
    sales = {}
    for a, d, _ in counts.iter_rows():
        sales.setdefault(a, []).append(d)
    total = {"empirical_28": 0.0, "zero": 0.0}
    n_rows = 0
    for a, days in sales.items():
        if not any(o - timedelta(days=27) <= d <= o for d in days):
            continue
        first = min(d for d in days)
        window = [np.nan if o - timedelta(days=l) < first else float(rows.get((a, o - timedelta(days=l)), 0)) for l in range(28)]
        qs = [ref_quantile(window, int(p)) for p in PCT]
        for s in range(1, 8):
            y = rows.get((a, o + timedelta(days=s)), 0)
            n_rows += 1
            for k, tau in enumerate(LEVELS):
                for name, q in (("empirical_28", qs[k]), ("zero", 0.0)):
                    d = y - q
                    total[name] += tau * d if d >= 0 else (tau - 1) * d
    assert run["rows_eligible"] * 7 == n_rows
    for name in total:
        assert run["results"][name]["mean_pinball"] == pytest.approx(total[name] / (n_rows * 19), rel=1e-12)


def test_run_checks_pass_on_clean_data(cfg, counts, origins):
    run = bl.run_baselines(counts, cfg, origins)
    checks = bl.run_checks(run, counts, cfg)
    assert all(c["ok"] for c in checks), [c for c in checks if not c["ok"]]
    assert {c["name"] for c in checks} >= {"eligible_matches_planner", "row_count", "events_match_target", "events_accounted",
                                           "no_crossing", "calibration_monotone", "zero_closed_form_pinball", "zero_closed_form_wql"}


def test_run_is_independent_of_the_order_of_origins(cfg, counts, origins):
    a = bl.run_baselines(counts, cfg, origins, names=("empirical_7",))["results"]["empirical_7"]
    b = bl.run_baselines(counts, cfg, origins[::-1], names=("empirical_7",))["results"]["empirical_7"]
    for key in ("mean_pinball", "wql", "coverage_80", "mae_p50"):
        assert a[key] == pytest.approx(b[key], rel=1e-12)


def test_a_better_baseline_scores_better_than_zero_on_active_articles(cfg, counts, origins):
    res = bl.run_baselines(counts, cfg, origins)["results"]
    assert res["empirical_28"]["mean_pinball"] < res["zero"]["mean_pinball"]
    assert res["empirical_7"]["mean_pinball"] < res["zero"]["mean_pinball"]


def test_the_checks_notice_a_planner_disagreement(cfg, counts, origins, monkeypatch):
    run = bl.run_baselines(counts, cfg, origins, names=("zero",))
    real = ds.eligible_per_origin
    monkeypatch.setattr(ds, "eligible_per_origin", lambda *a, **k: {o: n + 1 for o, n in real(*a, **k).items()})
    failed = {c["name"] for c in bl.run_checks(run, counts, cfg) if not c["ok"]}
    assert {"eligible_matches_planner", "row_count"} <= failed


def test_the_checks_notice_a_crossing_forecast(cfg, counts, origins, monkeypatch):
    def crossing(hist, horizon, levels):
        q = bl.forecast_empirical_28(hist, horizon, levels).copy()
        q[:, :, 5] += 50.0
        return q

    monkeypatch.setitem(bl.FORECASTERS, "crossing", crossing)
    run = bl.run_baselines(counts, cfg, origins, names=("zero", "crossing"))
    failed = {c["name"] for c in bl.run_checks(run, counts, cfg) if not c["ok"]}
    assert "no_crossing" in failed


def test_a_run_that_runs_past_the_data_is_refused(cfg, counts):
    # an origin whose target window is not fully inside the counts would turn missing data into zeros
    late = splits.origins(cfg, "validation")[-1] + timedelta(days=1)
    with pytest.raises(og.OriginGridError):
        bl.run_baselines(counts.filter(pl.col("date") <= late), cfg, [late])


def test_save_json_round_trip(tmp_path, cfg, counts, origins):
    run = bl.run_baselines(counts, cfg, origins, names=("zero", "empirical_7"))
    checks = bl.run_checks(run, counts, cfg)
    path = bl.save_json(run, "train", cfg, checks, tmp_path / "out")
    data = json.loads(path.read_text())
    assert path.name == "baselines_train.json" and data["checks_passed"] is True
    assert data["results"]["zero"]["mean_pinball"] == run["results"]["zero"]["mean_pinball"]
    assert data["split_definition_sha256"] == splits.definition_sha256(cfg)
    assert not list((tmp_path / "out").glob("*.tmp"))


def test_report_names_every_baseline_and_the_result(cfg, counts, origins):
    run = bl.run_baselines(counts, cfg, origins)
    text = bl.format_report(run, "train", bl.run_checks(run, counts, cfg), cfg)
    for name in bl.BASELINES:
        assert name in text
    assert "RESULT: all checks passed" in text and "<- best" in text


# ---------------------------------------------------------------- the command line


def test_the_test_split_cannot_be_requested():
    with pytest.raises(SystemExit) as exc:
        bl.main(["--split", "test"])
    assert exc.value.code == 2
    assert "test" not in bl.CLI_SPLITS


def test_a_missing_config_is_exit_2(tmp_path, capsys):
    assert bl.main(["--split", "validation", "--config", str(tmp_path / "nope.yaml")]) == 2
    assert "could not run" in capsys.readouterr().err
