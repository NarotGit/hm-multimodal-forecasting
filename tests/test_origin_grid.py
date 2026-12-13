"""Tests for hm_forecast.features.origin_grid (synthetic data only)."""

from __future__ import annotations

import dataclasses
import random
from datetime import date, timedelta
from pathlib import Path

import polars as pl
import pytest
import yaml

from hm_forecast.data import splits
from hm_forecast.features import origin_grid as og

D = date
DATA_START = D(2020, 1, 1)
ORIGIN = D(2020, 3, 10)
LOOKBACK = 5  # window 2020-03-06 .. 2020-03-10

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


# Hand-checkable fixture. Window = 03-06..03-10 (5 days), data starts 01-01 so "unknown age" = first sale before 01-29.
FIXTURE_ROWS = [
    ("A", D(2020, 1, 1), 5),   # A: old article (first sale inside the first 28 days -> unknown age)
    ("A", D(2020, 3, 7), 3),
    ("A", D(2020, 3, 10), 1),
    ("B", D(2020, 3, 8), 2),   # B: new article, first sale inside the window
    ("B", D(2020, 3, 9), 1),
    ("C", D(2020, 2, 1), 4),   # C: last sale exactly on the first window day (boundary: eligible)
    ("C", D(2020, 3, 6), 5),
    ("D", D(2020, 3, 5), 6),   # D: last sale one day before the window (boundary: NOT eligible)
    ("E", D(2020, 3, 12), 7),  # E: sells only after the origin (future)
    ("F", D(2020, 3, 10), 2),  # F: first sale on the origin day
    ("G", D(2020, 3, 1), 1),   # G: last visible sale is outside the window ...
    ("G", D(2020, 3, 11), 9),  # ... and a future sale must NOT make it eligible
]


@pytest.fixture
def counts() -> pl.DataFrame:
    return make_counts(FIXTURE_ROWS)


@pytest.fixture
def result(counts) -> og.OriginGrid:
    return og.build_origin_grid(counts, ORIGIN, LOOKBACK, DATA_START)


def grid_dict(grid: pl.DataFrame) -> dict:
    return {(r["article_id"], r["date"]): r["n_events"] for r in grid.iter_rows(named=True)}


# ---------------------------------------------------------------- hand-checked values


def test_eligible_set_is_exact(result):
    assert result.articles["article_id"].to_list() == ["A", "B", "C", "F"]
    assert result.n_articles_seen == 6  # A B C D F G (E has no sale up to the origin)


def test_grid_values_match_hand_calculation(result):
    d = lambda day: D(2020, 3, day)  # noqa: E731
    expected = {
        ("A", d(6)): 0, ("A", d(7)): 3, ("A", d(8)): 0, ("A", d(9)): 0, ("A", d(10)): 1,
        ("B", d(6)): None, ("B", d(7)): None, ("B", d(8)): 2, ("B", d(9)): 1, ("B", d(10)): 0,
        ("C", d(6)): 5, ("C", d(7)): 0, ("C", d(8)): 0, ("C", d(9)): 0, ("C", d(10)): 0,
        ("F", d(6)): None, ("F", d(7)): None, ("F", d(8)): None, ("F", d(9)): None, ("F", d(10)): 2,
    }
    assert grid_dict(result.grid) == expected


def test_article_columns_match_hand_calculation(result):
    rows = {r["article_id"]: r for r in result.articles.iter_rows(named=True)}
    assert rows["A"]["first_sale_date"] == D(2020, 1, 1) and rows["A"]["last_sale_date"] == D(2020, 3, 10)
    assert [rows[k]["days_since_last_sale"] for k in "ABCF"] == [0, 1, 4, 0]
    assert [rows[k]["unknown_age"] for k in "ABCF"] == [True, False, False, False]


def test_lag_days_count_back_from_origin(result):
    lags = result.grid.filter(pl.col("article_id") == "A").sort("date")["lag_days"].to_list()
    assert lags == [4, 3, 2, 1, 0]


def test_schema_and_sort_order(result):
    assert dict(result.grid.schema) == og.GRID_SCHEMA
    assert dict(result.articles.schema) == og.ARTICLE_SCHEMA
    assert result.grid.equals(result.grid.sort("article_id", "date"))


def test_unknown_age_threshold_is_configurable(counts):
    r = og.build_origin_grid(counts, ORIGIN, LOOKBACK, DATA_START, unknown_age_days=60)
    flags = dict(zip(r.articles["article_id"].to_list(), r.articles["unknown_age"].to_list()))
    assert flags["C"] is True  # first sale 02-01 is inside the first 60 days


# ---------------------------------------------------------------- leakage


def test_future_rows_cannot_change_the_result(counts, result):
    future = make_counts(
        [
            ("A", D(2020, 3, 11), 999),
            ("B", D(2020, 4, 1), 5),
            ("Z", D(2020, 3, 11), 4),  # brand-new article that only exists after the origin
            ("D", D(2020, 3, 20), 8),  # makes an ineligible article look active in the future
        ]
    )
    changed = og.build_origin_grid(pl.concat([counts, future]), ORIGIN, LOOKBACK, DATA_START)
    assert changed.grid.equals(result.grid)
    assert changed.articles.equals(result.articles)
    assert changed.n_articles_seen == result.n_articles_seen


def test_deleting_all_future_rows_changes_nothing(counts, result):
    only_history = counts.filter(pl.col("date") <= ORIGIN)
    again = og.build_origin_grid(only_history, ORIGIN, LOOKBACK, DATA_START)
    assert again.grid.equals(result.grid)


# ---------------------------------------------------------------- brute-force cross-check


def reference(rows, origin, lookback, data_start, unknown_age_days):
    """Plain-Python version of D-008 / D-009, written independently of the Polars code."""
    first, last, cell = {}, {}, {}
    for art, day, n in rows:
        if day > origin:
            continue
        first[art] = min(first.get(art, day), day)
        last[art] = max(last.get(art, day), day)
        cell[(art, day)] = cell.get((art, day), 0) + n
    start = origin - timedelta(days=lookback - 1)
    arts, grid = {}, {}
    for art in sorted(first):
        if last[art] < start:
            continue
        arts[art] = (first[art], last[art], (origin - last[art]).days, first[art] < data_start + timedelta(days=unknown_age_days))
        for i in range(lookback):
            day = start + timedelta(days=i)
            grid[(art, day)] = None if day < first[art] else cell.get((art, day), 0)
    return arts, grid


def random_rows(seed: int, n_articles: int = 70, n_days: int = 100):
    rng = random.Random(seed)
    rows = [("9999999999", DATA_START, 1)]  # a sale on the first data day, as in the real data
    for k in range(n_articles):
        begin = rng.randrange(0, n_days - 5)
        end = rng.randrange(begin + 1, n_days)
        p = rng.choice([0.05, 0.2, 0.6])
        for off in range(begin, end):
            if rng.random() < p:
                rows.append((f"{k:010d}", DATA_START + timedelta(days=off), rng.randint(1, 6)))
    return rows


@pytest.mark.parametrize("seed", [1, 2, 3])
@pytest.mark.parametrize("lookback,unknown_age_days", [(7, 14), (28, 28)])
def test_matches_brute_force_reference(seed, lookback, unknown_age_days):
    rows = random_rows(seed)
    counts = make_counts(rows)
    for origin in [DATA_START + timedelta(days=x) for x in (lookback - 1, 40, 63, 99)]:
        r = og.build_origin_grid(counts, origin, lookback, DATA_START, unknown_age_days)
        ref_arts, ref_grid = reference(rows, origin, lookback, DATA_START, unknown_age_days)
        assert grid_dict(r.grid) == ref_grid
        got = {
            x["article_id"]: (x["first_sale_date"], x["last_sale_date"], x["days_since_last_sale"], x["unknown_age"])
            for x in r.articles.iter_rows(named=True)
        }
        assert got == ref_arts
        assert all(c["ok"] for c in og.run_checks(r, counts)), [c for c in og.run_checks(r, counts) if not c["ok"]]


# ---------------------------------------------------------------- inputs that must be refused or handled


def test_origin_too_early_for_the_window_is_refused(counts):
    with pytest.raises(og.OriginGridError, match="data starts"):
        og.build_origin_grid(counts, DATA_START + timedelta(days=LOOKBACK - 2), LOOKBACK, DATA_START)


def test_first_usable_origin_is_accepted(counts):
    r = og.build_origin_grid(counts, DATA_START + timedelta(days=LOOKBACK - 1), LOOKBACK, DATA_START)
    assert r.window_start == DATA_START


def test_zero_count_rows_are_refused(counts):
    bad = pl.concat([counts, make_counts([("A", D(2020, 3, 9), 0)])])
    with pytest.raises(og.OriginGridError, match="n_events < 1"):
        og.build_origin_grid(bad, ORIGIN, LOOKBACK, DATA_START)


def test_nulls_are_refused(counts):
    bad = counts.with_columns(pl.when(pl.col("article_id") == "A").then(None).otherwise(pl.col("n_events")).alias("n_events"))
    with pytest.raises(og.OriginGridError, match="nulls"):
        og.build_origin_grid(bad, ORIGIN, LOOKBACK, DATA_START)


def test_missing_columns_are_refused(counts):
    with pytest.raises(og.OriginGridError, match="missing columns"):
        og.build_origin_grid(counts.drop("n_events"), ORIGIN, LOOKBACK, DATA_START)


def test_bad_origin_and_lookback_are_refused(counts):
    with pytest.raises(og.OriginGridError):
        og.build_origin_grid(counts, "2020-03-10", LOOKBACK, DATA_START)
    with pytest.raises(og.OriginGridError):
        og.build_origin_grid(counts, ORIGIN, 0, DATA_START)


def test_no_eligible_article_gives_an_empty_grid_with_the_right_schema():
    counts = make_counts([("A", D(2020, 1, 1), 1)])
    r = og.build_origin_grid(counts, ORIGIN, LOOKBACK, DATA_START)
    assert r.articles.height == 0 and r.grid.height == 0
    assert dict(r.grid.schema) == og.GRID_SCHEMA and dict(r.articles.schema) == og.ARTICLE_SCHEMA
    assert all(c["ok"] for c in og.run_checks(r, counts))


def test_empty_counts_give_an_empty_grid():
    counts = make_counts([])
    r = og.build_origin_grid(counts, ORIGIN, LOOKBACK, DATA_START)
    assert r.grid.height == 0 and r.n_articles_seen == 0


def test_input_is_not_modified(counts):
    before = counts.clone()
    og.build_origin_grid(counts, ORIGIN, LOOKBACK, DATA_START)
    assert counts.equals(before)


# ---------------------------------------------------------------- run_checks must catch broken grids


def failed(result, counts):
    return {c["name"] for c in og.run_checks(result, counts) if not c["ok"]}


def edit(result, grid=None, articles=None):
    return dataclasses.replace(
        result, grid=result.grid if grid is None else grid, articles=result.articles if articles is None else articles
    )


def set_cell(grid, article, day, value):
    hit = (pl.col("article_id") == article) & (pl.col("date") == day)
    return grid.with_columns(pl.when(hit).then(pl.lit(value, dtype=pl.Int32)).otherwise(pl.col("n_events")).alias("n_events"))


def test_checks_pass_on_a_correct_grid(result, counts):
    assert failed(result, counts) == set()


@pytest.mark.parametrize(
    "name,expected",
    [
        ("drop_row", "rows_per_article"),
        ("duplicate_row", "key_unique"),
        ("unmask", "masking_rule"),
        ("mask_after_first_sale", "masking_rule"),
        ("negative_count", "counts_valid"),
        ("wrong_count", "conservation"),
        ("future_date", "window_dates"),
        ("wrong_lag", "lag_consistent"),
        ("missing_eligible", "eligible_set_complete"),
        ("wrong_days_since", "eligibility_and_recency"),
        ("wrong_dtype", "schema"),
    ],
)
def test_checks_catch_corruption(result, counts, name, expected):
    g, a = result.grid, result.articles
    if name == "drop_row":
        bad = edit(result, grid=g.slice(1))
    elif name == "duplicate_row":
        bad = edit(result, grid=pl.concat([g, g.head(1)]))
    elif name == "unmask":
        bad = edit(result, grid=set_cell(g, "B", D(2020, 3, 6), 0))
    elif name == "mask_after_first_sale":
        bad = edit(result, grid=set_cell(g, "A", D(2020, 3, 8), None))
    elif name == "negative_count":
        bad = edit(result, grid=set_cell(g, "A", D(2020, 3, 8), -1))
    elif name == "wrong_count":
        bad = edit(result, grid=set_cell(g, "A", D(2020, 3, 7), 4))
    elif name == "future_date":
        bad = edit(result, grid=g.with_columns(pl.when(pl.col("date") == ORIGIN).then(pl.lit(D(2020, 3, 11))).otherwise(pl.col("date")).alias("date")))
    elif name == "wrong_lag":
        bad = edit(result, grid=g.with_columns((pl.col("lag_days") + 1).alias("lag_days")))
    elif name == "missing_eligible":
        bad = edit(result, grid=g.filter(pl.col("article_id") != "F"), articles=a.filter(pl.col("article_id") != "F"))
    elif name == "wrong_days_since":
        bad = edit(result, articles=a.with_columns((pl.col("days_since_last_sale") + 1).cast(pl.Int32).alias("days_since_last_sale")))
    else:
        bad = edit(result, grid=g.with_columns(pl.col("n_events").cast(pl.Int64)))
    assert expected in failed(bad, counts)


def test_checks_catch_wrong_data_start(counts):
    r = og.build_origin_grid(counts, ORIGIN, LOOKBACK, D(2019, 12, 1))
    assert "data_start_matches_counts" in failed(r, counts)


# ---------------------------------------------------------------- split-aware loading


@pytest.fixture
def cfg():
    return splits.settings({"splits": dict(REAL_SPLITS)})


def test_data_start_from_config(cfg):
    assert og.data_start_of(cfg) == D(2018, 9, 20)


def test_gap_origin_is_refused(cfg):
    with pytest.raises(og.OriginGridError, match="not a forecast origin"):
        og.load_origin_counts(Path("unused.json"), cfg, D(2020, 5, 29))


def test_test_origin_is_locked_before_any_file_is_read(cfg):
    with pytest.raises(splits.SplitLockedError):
        og.load_origin_counts(Path("does-not-exist.json"), cfg, D(2020, 8, 5))


def test_loader_asks_the_guarded_reader_for_the_owning_split(cfg, monkeypatch):
    seen = []

    def fake_read(manifest_path, cfg_, split, allow_test=False):
        seen.append((Path(manifest_path), split, allow_test))
        return make_counts([("A", D(2020, 5, 1), 1)])

    monkeypatch.setattr(og.splits, "read_split_counts", fake_read)
    assert og.load_origin_counts(Path("m.json"), cfg, D(2020, 5, 26))[0] == "train"
    assert og.load_origin_counts(Path("m.json"), cfg, D(2020, 6, 2))[0] == "validation"
    assert seen == [(Path("m.json"), "train", False), (Path("m.json"), "validation", False)]


# ---------------------------------------------------------------- report and CLI


def test_report_contains_the_key_numbers(result, counts):
    text = og.format_report(result, "train", og.run_checks(result, counts), 0.5)
    assert "eligible articles : 4 of 6" in text
    assert "20 (" in text or "grid rows         : 20" in text
    assert "all checks passed" in text


def test_report_shows_failures(result, counts):
    bad = edit(result, grid=result.grid.slice(1))
    text = og.format_report(bad, "train", og.run_checks(bad, counts), 0.1)
    assert "[FAIL] rows_per_article" in text and "SOME CHECKS FAILED" in text


def test_main_returns_2_when_the_counts_file_is_missing(tmp_path, capsys):
    config = {"splits": dict(REAL_SPLITS), "canonical": {"output_dir": str(tmp_path)}}
    path = tmp_path / "data.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    assert og.main(["--config", str(path), "--origin", "2020-05-26"]) == 2
    assert "Could not build the grid" in capsys.readouterr().err


def test_main_refuses_a_test_origin(tmp_path, capsys):
    config = {"splits": dict(REAL_SPLITS), "canonical": {"output_dir": str(tmp_path)}}
    path = tmp_path / "data.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    assert og.main(["--config", str(path), "--origin", "2020-08-05"]) == 2
    assert "SplitLockedError" in capsys.readouterr().err
