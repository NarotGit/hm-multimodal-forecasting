"""Tests for hm_forecast.features.origin_features (synthetic data only)."""

from __future__ import annotations

import dataclasses
import random
from datetime import date, timedelta

import polars as pl
import pytest
import yaml

from hm_forecast.features import origin_features as of
from hm_forecast.features import origin_grid as og

D = date
DATA_START = D(2020, 1, 1)
ORIGIN = D(2020, 3, 10)
LOOKBACK = 5            # history grid 2020-03-06 .. 2020-03-10
WINDOWS = (2, 3, 5)     # small windows so every number can be checked by hand
HORIZON = 3             # calendar for 2020-03-11 .. 2020-03-13

REAL_SPLITS = {
    "horizon_days": 7,
    "lookback_days": 28,
    "origin_step_days": 1,
    "train_first_origin": D(2018, 10, 17),
    "validation_target_start": D(2020, 6, 3),
    "test_target_start": D(2020, 7, 29),
    "target_end": D(2020, 9, 22),
}


def make_counts(rows) -> pl.DataFrame:
    return pl.DataFrame(
        rows, schema={"article_id": pl.String, "date": pl.Date, "n_events": pl.Int32}, orient="row"
    )


# Eligible at the origin: A, B, C, F. D is one day too old, E and G are not eligible. Rows after 03-10 are the
# future and must never matter.
FIXTURE_ROWS = [
    ("A", D(2020, 1, 1), 5),
    ("A", D(2020, 3, 7), 3),
    ("A", D(2020, 3, 10), 1),
    ("B", D(2020, 3, 8), 2),
    ("B", D(2020, 3, 9), 1),
    ("C", D(2020, 2, 1), 4),
    ("C", D(2020, 3, 6), 5),
    ("D", D(2020, 3, 5), 6),
    ("F", D(2020, 3, 10), 2),
    ("G", D(2020, 3, 1), 1),
    ("A", D(2020, 3, 11), 4),
    ("A", D(2020, 3, 13), 1),
    ("B", D(2020, 3, 12), 2),
    ("F", D(2020, 3, 11), 1),
    ("E", D(2020, 3, 12), 7),
    ("G", D(2020, 3, 11), 9),
    ("A", D(2020, 3, 14), 50),
    ("B", D(2020, 4, 1), 60),
]


@pytest.fixture
def counts() -> pl.DataFrame:
    return make_counts(FIXTURE_ROWS)


@pytest.fixture
def grid(counts) -> og.OriginGrid:
    return og.build_origin_grid(counts, ORIGIN, LOOKBACK, DATA_START)


@pytest.fixture
def result(grid) -> of.OriginFeatures:
    return of.build_origin_features(grid, HORIZON, WINDOWS)


def rows_by_article(history: pl.DataFrame) -> dict:
    return {r["article_id"]: r for r in history.iter_rows(named=True)}


# Hand calculation. Grid (None = masked, before the first sale), days 03-06 .. 03-10:
#   A: 0 3 0 0 1     B: - - 2 1 0     C: 5 0 0 0 0     F: - - - - 2
# Windows 2/3/5 = the last 2/3/5 days; the "previous" window of the change feature = lags 2..3 = 03-08 and 03-07.
EXPECTED = {
    "A": dict(sum_2=1, mean_2=0.5, zero_share_2=0.5, observed_days_2=2,
              sum_3=1, mean_3=1 / 3, zero_share_3=2 / 3, observed_days_3=3,
              sum_5=4, mean_5=0.8, zero_share_5=0.6, observed_days_5=5,
              sum_change_2=-2, days_since_last_sale=0, days_since_first_sale=69, unknown_age=True),
    "B": dict(sum_2=1, mean_2=0.5, zero_share_2=0.5, observed_days_2=2,
              sum_3=3, mean_3=1.0, zero_share_3=1 / 3, observed_days_3=3,
              sum_5=3, mean_5=1.0, zero_share_5=1 / 3, observed_days_5=3,
              sum_change_2=-1, days_since_last_sale=1, days_since_first_sale=2, unknown_age=False),
    "C": dict(sum_2=0, mean_2=0.0, zero_share_2=1.0, observed_days_2=2,
              sum_3=0, mean_3=0.0, zero_share_3=1.0, observed_days_3=3,
              sum_5=5, mean_5=1.0, zero_share_5=0.8, observed_days_5=5,
              sum_change_2=0, days_since_last_sale=4, days_since_first_sale=38, unknown_age=False),
    "F": dict(sum_2=2, mean_2=2.0, zero_share_2=0.0, observed_days_2=1,
              sum_3=2, mean_3=2.0, zero_share_3=0.0, observed_days_3=1,
              sum_5=2, mean_5=2.0, zero_share_5=0.0, observed_days_5=1,
              sum_change_2=2, days_since_last_sale=0, days_since_first_sale=0, unknown_age=False),
}


# ---------------------------------------------------------------- hand-checked values


def test_history_features_match_hand_calculation(result):
    got = rows_by_article(result.history)
    assert sorted(got) == ["A", "B", "C", "F"]
    for art, expected in EXPECTED.items():
        for name, value in expected.items():
            assert got[art][name] == pytest.approx(value), (art, name)


def test_masked_days_are_not_counted_as_zero_days(result):
    f = rows_by_article(result.history)["F"]  # first sale on the origin day: 4 masked days, 1 observed day
    assert f["observed_days_5"] == 1 and f["zero_share_5"] == 0.0
    b = rows_by_article(result.history)["B"]
    assert b["observed_days_5"] == 3 and b["zero_share_5"] == pytest.approx(1 / 3)


def test_calendar_features_match_hand_calculation(result):
    # 2020-03-10 was a Tuesday, so the target days are Wed, Thu, Fri of ISO week 11.
    assert result.calendar.rows() == [
        (D(2020, 3, 11), 1, 3, 11, 3, 11, 70),
        (D(2020, 3, 12), 2, 4, 12, 3, 11, 71),
        (D(2020, 3, 13), 3, 5, 13, 3, 11, 72),
    ]


def test_schema_order_and_names(result):
    assert dict(result.history.schema) == of.history_schema(WINDOWS)
    assert dict(result.calendar.schema) == of.CALENDAR_SCHEMA
    assert result.history.columns[0] == "article_id" and result.feature_names == result.history.columns[1:]
    assert "sum_change_2" in result.feature_names
    assert result.history.equals(result.history.sort("article_id"))


def test_default_windows_are_7_14_28():
    assert of.WINDOWS == (7, 14, 28)
    assert of.history_columns(of.WINDOWS)[:5] == ["article_id", "sum_7", "mean_7", "zero_share_7", "observed_days_7"]
    assert "sum_change_7" in of.history_columns(of.WINDOWS)


# ---------------------------------------------------------------- leakage


def test_rows_after_the_origin_cannot_change_any_feature(counts, result):
    more = make_counts(
        [("A", D(2020, 3, 11), 999), ("B", D(2020, 3, 20), 5), ("Z", D(2020, 3, 12), 4), ("C", D(2020, 6, 1), 8)]
    )
    both = pl.concat([counts, more])
    g2 = og.build_origin_grid(both, ORIGIN, LOOKBACK, DATA_START)
    r2 = of.build_origin_features(g2, HORIZON, WINDOWS)
    assert r2.history.equals(result.history) and r2.calendar.equals(result.calendar)


def test_features_are_identical_when_the_future_is_removed(counts, result):
    only_history = counts.filter(pl.col("date") <= ORIGIN)
    g2 = og.build_origin_grid(only_history, ORIGIN, LOOKBACK, DATA_START)
    r2 = of.build_origin_features(g2, HORIZON, WINDOWS)
    assert r2.history.equals(result.history) and r2.calendar.equals(result.calendar)


def test_calendar_does_not_depend_on_the_counts(grid, result):
    other = make_counts([("Q", D(2020, 1, 1), 1), ("Q", D(2020, 3, 10), 9)])
    g2 = og.build_origin_grid(other, ORIGIN, LOOKBACK, DATA_START)
    r2 = of.build_origin_features(g2, HORIZON, WINDOWS)
    assert r2.calendar.equals(result.calendar)


def test_leakage_check_catches_a_leaky_grid_builder(counts, monkeypatch):
    real = og.build_origin_grid

    def leaky(c, origin, lookback, data_start, unknown_age_days=og.UNKNOWN_AGE_DAYS):
        # pretend every later sale happened on the origin day
        folded = (
            c.with_columns(pl.when(pl.col("date") > origin).then(pl.lit(origin)).otherwise(pl.col("date")).alias("date"))
            .group_by("article_id", "date")
            .agg(pl.col("n_events").sum())
            .select("article_id", "date", "n_events")
        )
        return real(folded, origin, lookback, data_start, unknown_age_days)

    bad_grid = leaky(counts, ORIGIN, LOOKBACK, DATA_START)
    bad_result = of.build_origin_features(bad_grid, HORIZON, WINDOWS)
    monkeypatch.setattr(of, "build_origin_grid", leaky)
    names = {c["name"] for c in of.run_checks(bad_grid, bad_result, counts) if not c["ok"]}
    assert "features_no_future_dependence" in names and "features_match_recomputation" in names


# ---------------------------------------------------------------- brute-force reference


def random_rows(seed: int, n_articles: int = 60, n_days: int = 100):
    rng = random.Random(seed)
    rows = [("9999999999", DATA_START, 1)]
    for k in range(n_articles):
        begin = rng.randrange(0, n_days - 5)
        end = rng.randrange(begin + 1, n_days)
        p = rng.choice([0.05, 0.2, 0.6])
        for off in range(begin, end):
            if rng.random() < p:
                rows.append((f"{k:010d}", DATA_START + timedelta(days=off), rng.randint(1, 6)))
    return rows


def reference_features(rows, origin, lookback, windows):
    """Plain-Python version of the feature rules, written independently of the Polars code."""
    cell, first, last = {}, {}, {}
    for art, day, n in rows:
        if day > origin:
            continue
        cell[(art, day)] = cell.get((art, day), 0) + n
        first[art] = min(first.get(art, day), day)
        last[art] = max(last.get(art, day), day)
    start = origin - timedelta(days=lookback - 1)
    out = {}
    for art in sorted(first):
        if last[art] < start:
            continue

        def values(lo_lag, hi_lag):
            vals = []
            for lag in range(lo_lag, hi_lag):
                day = origin - timedelta(days=lag)
                if day >= first[art]:  # earlier days are masked, not zero
                    vals.append(cell.get((art, day), 0))
            return vals

        row = {}
        for w in windows:
            v = values(0, w)
            row[f"sum_{w}"] = sum(v)
            row[f"observed_days_{w}"] = len(v)
            row[f"mean_{w}"] = sum(v) / len(v)
            row[f"zero_share_{w}"] = sum(1 for x in v if x == 0) / len(v)
        w0 = windows[0]
        row[f"sum_change_{w0}"] = sum(values(0, w0)) - sum(values(w0, 2 * w0))
        row["days_since_last_sale"] = (origin - last[art]).days
        row["days_since_first_sale"] = (origin - first[art]).days
        row["unknown_age"] = first[art] < DATA_START + timedelta(days=og.UNKNOWN_AGE_DAYS)
        out[art] = row
    return out


@pytest.mark.parametrize("seed", [1, 2, 3])
@pytest.mark.parametrize("lookback,windows", [(28, (7, 14, 28)), (5, (2, 3, 5)), (12, (3, 6, 9))])
def test_matches_brute_force_reference(seed, lookback, windows):
    rows = random_rows(seed)
    counts = make_counts(rows)
    for origin in [DATA_START + timedelta(days=x) for x in (lookback - 1, 40, 63, 99)]:
        g = og.build_origin_grid(counts, origin, lookback, DATA_START)
        r = of.build_origin_features(g, 7, windows)
        ref = reference_features(rows, origin, lookback, windows)
        got = rows_by_article(r.history)
        assert sorted(got) == sorted(ref)
        for art, expected in ref.items():
            for name, value in expected.items():
                assert got[art][name] == pytest.approx(value), (origin, art, name)
        bad = [c for c in of.run_checks(g, r, counts) if not c["ok"]]
        assert not bad, bad


# ---------------------------------------------------------------- inputs that must be refused or handled


@pytest.mark.parametrize(
    "windows",
    [(), (0, 3), (3, 2), (2, 2), (2, 6), (3, 4), (2.5, 3), (True, 3), 5],
)
def test_bad_windows_are_refused(grid, windows):
    with pytest.raises(of.OriginFeaturesError):
        of.build_origin_features(grid, HORIZON, windows)


@pytest.mark.parametrize("horizon", [0, -1, 2.5, True, "7"])
def test_bad_horizon_is_refused(grid, horizon):
    with pytest.raises(of.OriginFeaturesError):
        of.build_origin_features(grid, horizon, WINDOWS)


def test_incomplete_history_grid_is_refused(grid):
    broken = dataclasses.replace(grid, grid=grid.grid.slice(1))
    with pytest.raises(of.OriginFeaturesError, match="incomplete"):
        of.build_origin_features(broken, HORIZON, WINDOWS)


def test_errors_are_origin_grid_errors_so_the_cli_catches_them():
    assert issubclass(of.OriginFeaturesError, og.OriginGridError)


def test_no_eligible_articles_gives_empty_history_but_a_full_calendar():
    counts = make_counts([("A", D(2020, 1, 1), 1)])
    g = og.build_origin_grid(counts, ORIGIN, LOOKBACK, DATA_START)
    r = of.build_origin_features(g, HORIZON, WINDOWS)
    assert r.history.height == 0 and dict(r.history.schema) == of.history_schema(WINDOWS)
    assert r.calendar.height == HORIZON
    assert all(c["ok"] for c in of.run_checks(g, r, counts))
    assert "eligible articles : 0" in of.format_report(g, r, "train", [], 0.0)


def test_inputs_are_not_modified(grid):
    before_grid, before_articles = grid.grid.clone(), grid.articles.clone()
    of.build_origin_features(grid, HORIZON, WINDOWS)
    assert grid.grid.equals(before_grid) and grid.articles.equals(before_articles)


# ---------------------------------------------------------------- run_checks must catch broken features


def failed(grid, result, counts):
    return {c["name"] for c in of.run_checks(grid, result, counts) if not c["ok"]}


def set_value(df, article, column, value):
    hit = pl.col("article_id") == article
    new = pl.lit(value).cast(df.schema[column]) if value is not None else pl.lit(None, dtype=df.schema[column])
    return df.with_columns(pl.when(hit).then(new).otherwise(pl.col(column)).alias(column))


def test_checks_pass_on_correct_features(grid, result, counts):
    assert failed(grid, result, counts) == set()


@pytest.mark.parametrize(
    "name,expected",
    [
        ("wrong_sum", "features_match_recomputation"),
        ("wrong_mean", "features_match_recomputation"),
        ("wrong_zero_share", "features_match_recomputation"),
        ("wrong_observed", "features_match_recomputation"),
        ("wrong_change", "features_match_recomputation"),
        ("wrong_days_since_first", "features_match_recomputation"),
        ("wrong_unknown_age", "features_match_recomputation"),
        ("drop_row", "features_articles_match_grid"),
        ("null_value", "features_no_nulls"),
        ("nan_value", "features_no_nulls"),
        ("negative_sum", "features_value_ranges"),
        ("share_above_one", "features_value_ranges"),
        ("not_nested", "features_windows_nested"),
        ("wrong_dtype", "features_schema"),
        ("calendar_weekday", "calendar_values"),
        ("calendar_drop_row", "calendar_values"),
        ("calendar_dtype", "calendar_schema"),
    ],
)
def test_checks_catch_corruption(grid, result, counts, name, expected):
    h, cal = result.history, result.calendar
    if name == "wrong_sum":
        bad = dataclasses.replace(result, history=set_value(h, "A", "sum_3", 2))
    elif name == "wrong_mean":
        bad = dataclasses.replace(result, history=set_value(h, "B", "mean_5", 0.9))
    elif name == "wrong_zero_share":
        bad = dataclasses.replace(result, history=set_value(h, "C", "zero_share_2", 0.9))
    elif name == "wrong_observed":
        bad = dataclasses.replace(result, history=set_value(h, "F", "observed_days_5", 5))
    elif name == "wrong_change":
        bad = dataclasses.replace(result, history=set_value(h, "A", "sum_change_2", 2))
    elif name == "wrong_days_since_first":
        bad = dataclasses.replace(result, history=set_value(h, "C", "days_since_first_sale", 37))
    elif name == "wrong_unknown_age":
        bad = dataclasses.replace(result, history=set_value(h, "A", "unknown_age", False))
    elif name == "drop_row":
        bad = dataclasses.replace(result, history=h.slice(1))
    elif name == "null_value":
        bad = dataclasses.replace(result, history=set_value(h, "A", "mean_2", None))
    elif name == "nan_value":
        bad = dataclasses.replace(result, history=set_value(h, "A", "mean_2", float("nan")))
    elif name == "negative_sum":
        bad = dataclasses.replace(result, history=set_value(h, "A", "sum_2", -1))
    elif name == "share_above_one":
        bad = dataclasses.replace(result, history=set_value(h, "C", "zero_share_5", 1.5))
    elif name == "not_nested":
        bad = dataclasses.replace(result, history=set_value(h, "A", "sum_2", 99))
    elif name == "wrong_dtype":
        bad = dataclasses.replace(result, history=h.with_columns(pl.col("sum_2").cast(pl.Int32)))
    elif name == "calendar_weekday":
        bad = dataclasses.replace(result, calendar=cal.with_columns((pl.col("weekday") % 7 + 1).cast(pl.Int32).alias("weekday")))
    elif name == "calendar_drop_row":
        bad = dataclasses.replace(result, calendar=cal.slice(1))
    else:
        bad = dataclasses.replace(result, calendar=cal.with_columns(pl.col("month").cast(pl.Int64)))
    assert expected in failed(grid, bad, counts)


# ---------------------------------------------------------------- report and CLI


def test_report_contains_the_key_numbers(grid, result, counts):
    checks = og.run_checks(grid, counts) + of.run_checks(grid, result, counts)
    text = of.format_report(grid, result, "train", checks, 0.3)
    assert "eligible articles : 4" in text
    assert "windows           : 2, 3, 5 days; horizon 3 steps" in text
    assert "sum_change_2" in text and "step 1  2020-03-11  weekday 3" in text
    assert "all checks passed" in text


def test_report_shows_failures(grid, result, counts):
    bad = dataclasses.replace(result, history=result.history.slice(1))
    text = of.format_report(grid, bad, "train", of.run_checks(grid, bad, counts), 0.1)
    assert "[FAIL] features_articles_match_grid" in text and "SOME CHECKS FAILED" in text


def _write_config(tmp_path):
    config = {"splits": dict(REAL_SPLITS), "canonical": {"output_dir": str(tmp_path)}}
    path = tmp_path / "data.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return path


def test_main_returns_2_when_the_counts_file_is_missing(tmp_path, capsys):
    assert of.main(["--config", str(_write_config(tmp_path)), "--origin", "2020-05-26"]) == 2
    assert "Could not build the features" in capsys.readouterr().err


def test_main_refuses_a_test_origin_and_a_gap_origin(tmp_path, capsys):
    path = _write_config(tmp_path)
    assert of.main(["--config", str(path), "--origin", "2020-08-05"]) == 2
    assert "SplitLockedError" in capsys.readouterr().err
    assert of.main(["--config", str(path), "--origin", "2020-05-29"]) == 2
    assert "OriginGridError" in capsys.readouterr().err
