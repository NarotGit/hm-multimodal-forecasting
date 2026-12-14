"""Tests for hm_forecast.features.origin_target (synthetic data only)."""

from __future__ import annotations

import dataclasses
import random
from datetime import date, timedelta

import polars as pl
import pytest
import yaml

from hm_forecast.data import splits
from hm_forecast.features import origin_grid as og
from hm_forecast.features import origin_target as ot

D = date
DATA_START = D(2020, 1, 1)
ORIGIN = D(2020, 3, 10)
LOOKBACK = 5   # history window 2020-03-06 .. 2020-03-10
HORIZON = 3    # target window  2020-03-11 .. 2020-03-13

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


# Eligible at the origin: A, B, C, F (same idea as the Step 1 fixture). D is one day too old, E/G sell only
# after the origin (not eligible).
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
    # ---- target window 03-11 .. 03-13
    ("A", D(2020, 3, 11), 4),
    ("A", D(2020, 3, 13), 1),
    ("B", D(2020, 3, 12), 2),
    ("F", D(2020, 3, 11), 1),
    ("E", D(2020, 3, 12), 7),  # never sold before the origin -> not eligible
    ("G", D(2020, 3, 11), 9),  # last sale before the origin is outside the history window -> not eligible
    # ---- after the target window: must never appear anywhere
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
def result(counts, grid) -> ot.OriginTarget:
    return ot.build_origin_target(counts, grid, HORIZON)


def target_dict(t: pl.DataFrame) -> dict:
    return {(r["article_id"], r["date"]): r["n_events"] for r in t.iter_rows(named=True)}


# ---------------------------------------------------------------- hand-checked values


def test_target_values_match_hand_calculation(result):
    d = lambda day: D(2020, 3, day)  # noqa: E731
    expected = {
        ("A", d(11)): 4, ("A", d(12)): 0, ("A", d(13)): 1,
        ("B", d(11)): 0, ("B", d(12)): 2, ("B", d(13)): 0,
        ("C", d(11)): 0, ("C", d(12)): 0, ("C", d(13)): 0,
        ("F", d(11)): 1, ("F", d(12)): 0, ("F", d(13)): 0,
    }
    assert target_dict(result.target) == expected


def test_same_articles_as_the_history_grid(grid, result):
    assert result.target["article_id"].unique().sort().to_list() == grid.articles["article_id"].to_list() == ["A", "B", "C", "F"]


def test_horizon_steps_and_schema(result):
    assert dict(result.target.schema) == ot.TARGET_SCHEMA
    steps = result.target.filter(pl.col("article_id") == "A").sort("date")["horizon_step"].to_list()
    assert steps == [1, 2, 3]
    assert result.target.equals(result.target.sort("article_id", "date"))
    assert (result.target_start, result.target_end) == (D(2020, 3, 11), D(2020, 3, 13))


def test_events_outside_the_eligible_set_are_counted_not_hidden(result):
    assert result.events_outside_eligible == 7 + 9
    assert result.events_in_window == (4 + 1 + 2 + 1) + 16


def test_no_target_cell_is_ever_masked(result):
    assert result.target["n_events"].null_count() == 0


# ---------------------------------------------------------------- leakage


def test_events_after_the_target_window_change_nothing(counts, grid, result):
    more = make_counts([("A", D(2020, 3, 14), 999), ("Z", D(2020, 3, 20), 4), ("C", D(2020, 6, 1), 8)])
    both = pl.concat([counts, more])
    grid2 = og.build_origin_grid(both, ORIGIN, LOOKBACK, DATA_START)
    res2 = ot.build_origin_target(both, grid2, HORIZON)
    assert grid2.grid.equals(grid.grid) and grid2.articles.equals(grid.articles)
    assert res2.target.equals(result.target)
    assert res2.events_outside_eligible == result.events_outside_eligible


def test_target_window_events_cannot_reach_the_history_grid(counts, grid):
    changed = pl.concat([counts, make_counts([("A", D(2020, 3, 12), 77), ("H", D(2020, 3, 13), 5)])])
    grid2 = og.build_origin_grid(changed, ORIGIN, LOOKBACK, DATA_START)
    assert grid2.grid.equals(grid.grid) and grid2.articles.equals(grid.articles)


def test_history_events_cannot_enter_the_target(counts, result):
    # an extra sale inside the history window changes the grid, but target cells for the same dates stay as they were
    more = pl.concat([counts, make_counts([("C", D(2020, 3, 9), 40)])])
    grid2 = og.build_origin_grid(more, ORIGIN, LOOKBACK, DATA_START)
    res2 = ot.build_origin_target(more, grid2, HORIZON)
    assert res2.target.equals(result.target)


def test_a_future_sale_does_not_make_an_article_eligible(result):
    assert "G" not in result.target["article_id"].to_list() and "E" not in result.target["article_id"].to_list()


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
    rows.append(("9999999998", DATA_START + timedelta(days=n_days - 1), 1))  # counts always reach the end
    return rows


def reference_target(rows, origin, lookback, horizon):
    """Plain-Python D-008 / D-010: eligible = sold in the last `lookback` days; target = next `horizon` days."""
    start = origin - timedelta(days=lookback - 1)
    eligible = sorted({a for a, d, _ in rows if start <= d <= origin})
    cell = {}
    for a, d, n in rows:
        cell[(a, d)] = cell.get((a, d), 0) + n
    out = {(a, origin + timedelta(days=s)): cell.get((a, origin + timedelta(days=s)), 0) for a in eligible for s in range(1, horizon + 1)}
    outside = sum(n for (a, d), n in cell.items() if origin < d <= origin + timedelta(days=horizon) and a not in set(eligible))
    return out, outside


@pytest.mark.parametrize("seed", [1, 2, 3])
@pytest.mark.parametrize("lookback,horizon", [(7, 3), (28, 7)])
def test_matches_brute_force_reference(seed, lookback, horizon):
    rows = random_rows(seed)
    counts = make_counts(rows)
    for origin in [DATA_START + timedelta(days=x) for x in (lookback - 1, 40, 63, 90)]:
        g = og.build_origin_grid(counts, origin, lookback, DATA_START)
        r = ot.build_origin_target(counts, g, horizon)
        ref, outside = reference_target(rows, origin, lookback, horizon)
        assert target_dict(r.target) == ref
        assert r.events_outside_eligible == outside
        bad = [c for c in ot.run_checks(g, r, counts) if not c["ok"]]
        assert not bad, bad


# ---------------------------------------------------------------- inputs that must be refused or handled


def test_counts_ending_before_the_target_window_are_refused(grid):
    short = make_counts([r for r in FIXTURE_ROWS if r[1] <= D(2020, 3, 12)])
    with pytest.raises(og.OriginGridError, match="before the end of the target window"):
        ot.build_origin_target(short, grid, HORIZON)


def test_empty_counts_are_refused(grid):
    with pytest.raises(og.OriginGridError, match="target window"):
        ot.build_origin_target(make_counts([]), grid, HORIZON)


def test_zero_rows_and_nulls_in_the_window_are_refused(counts, grid):
    with pytest.raises(og.OriginGridError, match="n_events < 1"):
        ot.build_origin_target(pl.concat([counts, make_counts([("A", D(2020, 3, 12), 0)])]), grid, HORIZON)
    nulled = counts.with_columns(
        pl.when((pl.col("article_id") == "A") & (pl.col("date") == D(2020, 3, 11))).then(None).otherwise(pl.col("n_events")).alias("n_events")
    )
    with pytest.raises(og.OriginGridError, match="nulls"):
        ot.build_origin_target(nulled, grid, HORIZON)


def test_bad_horizon_and_missing_columns_are_refused(counts, grid):
    for bad in (0, -1, 2.5, True):
        with pytest.raises(og.OriginGridError):
            ot.build_origin_target(counts, grid, bad)
    with pytest.raises(og.OriginGridError, match="missing columns"):
        ot.build_origin_target(counts.drop("date"), grid, HORIZON)


def test_no_eligible_articles_gives_an_empty_target_with_the_right_schema():
    counts = make_counts([("A", D(2020, 1, 1), 1), ("A", D(2020, 3, 13), 1)])
    g = og.build_origin_grid(counts, ORIGIN, LOOKBACK, DATA_START)
    r = ot.build_origin_target(counts, g, HORIZON)
    assert r.target.height == 0 and dict(r.target.schema) == ot.TARGET_SCHEMA
    assert r.events_outside_eligible == 1
    assert all(c["ok"] for c in ot.run_checks(g, r, counts))


def test_inputs_are_not_modified(counts, grid):
    before_c, before_g = counts.clone(), grid.grid.clone()
    ot.build_origin_target(counts, grid, HORIZON)
    assert counts.equals(before_c) and grid.grid.equals(before_g)


# ---------------------------------------------------------------- run_checks must catch broken targets


def failed(grid, result, counts):
    return {c["name"] for c in ot.run_checks(grid, result, counts) if not c["ok"]}


def edit(result, **kw):
    return dataclasses.replace(result, **kw)


def set_cell(t, article, day, value):
    hit = (pl.col("article_id") == article) & (pl.col("date") == day)
    return t.with_columns(pl.when(hit).then(pl.lit(value, dtype=pl.Int32)).otherwise(pl.col("n_events")).alias("n_events"))


def test_checks_pass_on_a_correct_target(grid, result, counts):
    assert failed(grid, result, counts) == set()


@pytest.mark.parametrize(
    "name,expected",
    [
        ("drop_row", "target_rows_per_article"),
        ("duplicate_row", "target_key_unique"),
        ("extra_article", "target_rows_per_article"),
        ("negative", "target_values_valid"),
        ("null_value", "target_values_valid"),
        ("wrong_count", "target_conservation"),
        ("history_date", "no_overlap_with_history"),
        ("shifted_dates", "target_dates"),
        ("wrong_step", "horizon_step_consistent"),
        ("wrong_dtype", "target_schema"),
        ("wrong_accounting", "event_accounting"),
    ],
)
def test_checks_catch_corruption(grid, result, counts, name, expected):
    t = result.target
    if name == "drop_row":
        bad = edit(result, target=t.slice(1))
    elif name == "duplicate_row":
        bad = edit(result, target=pl.concat([t, t.head(1)]))
    elif name == "extra_article":
        extra = t.filter(pl.col("article_id") == "A").with_columns(pl.lit("Z").alias("article_id"))
        bad = edit(result, target=pl.concat([t, extra]))
    elif name == "negative":
        bad = edit(result, target=set_cell(t, "A", D(2020, 3, 12), -1))
    elif name == "null_value":
        bad = edit(result, target=set_cell(t, "A", D(2020, 3, 12), None))
    elif name == "wrong_count":
        bad = edit(result, target=set_cell(t, "A", D(2020, 3, 11), 5))
    elif name == "history_date":
        bad = edit(result, target=t.with_columns(pl.when(pl.col("date") == D(2020, 3, 11)).then(pl.lit(ORIGIN)).otherwise(pl.col("date")).alias("date")))
    elif name == "shifted_dates":
        bad = edit(result, target=t.with_columns((pl.col("date") + pl.duration(days=1)).alias("date")))
    elif name == "wrong_step":
        bad = edit(result, target=t.with_columns((pl.col("horizon_step") + 1).cast(pl.Int32).alias("horizon_step")))
    elif name == "wrong_dtype":
        bad = edit(result, target=t.with_columns(pl.col("n_events").cast(pl.Int64)))
    else:
        bad = edit(result, events_outside_eligible=result.events_outside_eligible + 1)
    assert expected in failed(grid, bad, counts)


# ---------------------------------------------------------------- report and CLI


def test_report_contains_the_key_numbers(grid, result, counts):
    checks = og.run_checks(grid, counts) + ot.run_checks(grid, result, counts)
    text = ot.format_report(grid, result, "train", checks, 0.2)
    assert "eligible articles : 4" in text and "target rows       : 12" in text
    assert "outside eligible  : 16 of 24 events" in text
    assert "all checks passed" in text


def test_report_shows_failures(grid, result, counts):
    bad = edit(result, target=result.target.slice(1))
    text = ot.format_report(grid, bad, "train", ot.run_checks(grid, bad, counts), 0.1)
    assert "[FAIL] target_rows_per_article" in text and "SOME CHECKS FAILED" in text


def _write_config(tmp_path):
    config = {"splits": dict(REAL_SPLITS), "canonical": {"output_dir": str(tmp_path)}}
    path = tmp_path / "data.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return path


def test_main_returns_2_when_the_counts_file_is_missing(tmp_path, capsys):
    assert ot.main(["--config", str(_write_config(tmp_path)), "--origin", "2020-05-26"]) == 2
    assert "Could not build the target" in capsys.readouterr().err


def test_main_refuses_a_test_origin_and_a_gap_origin(tmp_path, capsys):
    path = _write_config(tmp_path)
    assert ot.main(["--config", str(path), "--origin", "2020-08-05"]) == 2
    assert "SplitLockedError" in capsys.readouterr().err
    assert ot.main(["--config", str(path), "--origin", "2020-05-29"]) == 2
    assert "OriginGridError" in capsys.readouterr().err
