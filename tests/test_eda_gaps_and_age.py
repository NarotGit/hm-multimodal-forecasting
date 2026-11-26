"""Tests for the gaps-and-age EDA (Stage 3, Step 2). Synthetic data only.

The main fixture is small enough to verify by hand. Data window: 2020-01-01 .. 2020-01-12.
Test settings: ages 0-3 get one bin each, then one bin for ages 4-7, then "8+";
launch not observed if first sale is before Jan 3 (margin 2 days); "new" = age < 3 days.

    article  record days (events)                        events active span  gaps (days w/o record)
    A        Jan 1 (2), Jan 2 (1), Jan 5 (1)                 4      3     5   Jan 3-4            -> one gap of 2
    B        Jan 4 (1), Jan 5 (1), Jan 8 (2), Jan 12 (1)     5      4     9   Jan 6-7, Jan 9-11  -> gaps of 2 and 3
    C        Jan 10 (3)                                      3      1     1   none
    D        Jan 3 (1), Jan 4 (1)                            2      2     2   none

A has unknown age (first sale Jan 1 < Jan 3). B, C, D have an observed launch.
Age curve (B, C, D only), by bin start:
    bin   record cells  events  observable cells  within-span cells
    0          3           5          3                 3        (B Jan4, C Jan10, D Jan3)
    1          2           2          3                 2        (B Jan5, D Jan4)
    2          0           0          3                 1
    3          0           0          2                 1
    4 (4-7)    1           2          8                 4        (B Jan8 is age 4)
    8 (8+)     1           1          3                 1        (B Jan12 is age 8)
Monthly mix (all January): unknown_age 4 events; new (age < 3) 7 events; established 3 events.
"""

import csv
import json
import random
from datetime import date, timedelta

import polars as pl
import pytest

from hm_forecast.data import profile_transactions as pt
from hm_forecast.eda import gaps_and_age as ga

HEADER = ["t_dat", "customer_id", "article_id", "price", "sales_channel_id"]
A, B, C, D = "0000000101", "0000000102", "0000000103", "0000000104"


def rows_for(article, days_and_counts):
    return [(f"2020-01-{d:02d}", f"c{i}", article, "0.1", "1") for d, n in days_and_counts for i in range(n)]


ROWS = (
    rows_for(A, [(1, 2), (2, 1), (5, 1)])
    + rows_for(B, [(4, 1), (5, 1), (8, 2), (12, 1)])
    + rows_for(C, [(10, 3)])
    + rows_for(D, [(3, 1), (4, 1)])
)

CFG = {
    **ga.DEFAULTS,
    "gap_hist_cap_days": 2,
    "gap_threshold_days": [2, 3],
    "age_daily_bins_until": 4,
    "age_cap_days": 8,
    "left_censor_margin_days": 2,
    "young_age_days": 3,
    "age_points_reported": [0, 1, 4, 8],
}


def write_tx(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(HEADER)
        w.writerows(rows)
    return path


def eda(tmp_path, rows=ROWS, cfg=CFG, **kwargs):
    path = write_tx(tmp_path / "tx.csv", rows)
    return ga.build_eda(pt.scan_transactions(path), cfg, **kwargs)


def status(result, name):
    return next(c["status"] for c in result.summary["checks"] if c["name"] == name)


# ------------------------------------------------------------------------- gaps


def test_gap_histogram_hand_computed(tmp_path):
    h = eda(tmp_path).gap_histogram
    assert dict(zip(h["gap_days"], h["n_gaps"])) == {2: 2, 3: 1}
    assert dict(zip(h["gap_days"], h["n_gap_days"])) == {2: 4, 3: 3}


def test_gap_summary_and_thresholds(tmp_path):
    g = eda(tmp_path).summary["gaps"]
    assert g["n_gaps"] == 3 and g["n_gap_days_total"] == 7
    assert g["n_articles"] == 4 and g["n_articles_with_2plus_active_days"] == 3  # C has one active day
    assert g["n_articles_with_at_least_one_gap"] == 2  # A and B
    t = {row["k"]: row for row in g["thresholds"]}
    assert t[2]["n_gaps_ge_k"] == 3 and t[2]["n_articles_with_a_gap_ge_k"] == 2
    assert t[3]["n_gaps_ge_k"] == 1 and t[3]["share_of_gap_days_in_gaps_ge_k"] == pytest.approx(3 / 7)
    assert t[3]["n_articles_with_a_gap_ge_k"] == 1 and t[3]["share_of_articles_with_2plus_active_days"] == pytest.approx(1 / 3)
    assert g["histogram_exact"] == {"2": 2} and g["histogram_pooled_above_cap"] == 1  # cap 2 pools the gap of 3


def test_article_gap_stats_include_articles_without_gaps(tmp_path):
    s = {r["article_id"]: r for r in eda(tmp_path).article_gap_stats.iter_rows(named=True)}
    assert (s[A]["n_gap_runs"], s[A]["longest_gap_days"], s[A]["total_gap_days"]) == (1, 2, 2)
    assert (s[B]["n_gap_runs"], s[B]["longest_gap_days"], s[B]["total_gap_days"]) == (2, 3, 5)
    assert (s[C]["n_gap_runs"], s[C]["longest_gap_days"], s[C]["total_gap_days"]) == (0, 0, 0)
    assert (s[D]["n_gap_runs"], s[D]["longest_gap_days"], s[D]["total_gap_days"]) == (0, 0, 0)  # consecutive days: no gap


def test_article_id_stays_text_with_leading_zeros_in_parquet(tmp_path):
    r = eda(tmp_path)
    ga.write_outputs(r, tmp_path / "out")
    back = pl.read_parquet(tmp_path / "out" / "article_gap_stats.parquet")
    assert back.schema["article_id"] == pl.String and sorted(back["article_id"]) == [A, B, C, D]


def test_no_gaps_at_all_is_handled(tmp_path):
    r = eda(tmp_path, rows=rows_for(A, [(1, 1), (2, 1), (3, 1)]))
    assert r.summary["gaps"]["n_gaps"] == 0 and r.gap_histogram.is_empty()
    assert not ga.has_failed_checks(r)
    assert "Gaps" in ga.format_summary(r)  # formatting copes with an empty gap table


# -------------------------------------------------------------------------- age


def test_age_bins_layout():
    assert ga.age_bins(4, 8) == [(0, 0), (1, 1), (2, 2), (3, 3), (4, 7), (8, ga.BIG)]
    assert ga.age_bins(2, 10) == [(0, 0), (1, 1), (2, 8), (9, 9), (10, ga.BIG)]  # last weekly bin is cut at cap - 1
    # bins are contiguous and cover every age exactly once
    bins = ga.age_bins(28, 364)
    assert bins[0][0] == 0 and all(b[0] == a[1] + 1 for a, b in zip(bins, bins[1:]))


def test_age_bin_expr_matches_bins():
    ages = list(range(0, 40))
    out = pl.DataFrame({"age": ages}).select(ga.age_bin_expr(pl.col("age"), 4, 8).alias("b"))["b"].to_list()
    for age, b in zip(ages, out):
        lo, hi = next((lo, hi) for lo, hi in ga.age_bins(4, 8) if lo <= age <= hi)
        assert b == lo


def test_age_curve_hand_computed(tmp_path):
    c = {r["age_bin_start"]: r for r in eda(tmp_path).age_curve.iter_rows(named=True)}
    assert set(c) == {0, 1, 2, 3, 4, 8}
    expected = {  # bin: (record cells, events, observable cells, within-span cells)
        0: (3, 5, 3, 3),
        1: (2, 2, 3, 2),
        2: (0, 0, 3, 1),
        3: (0, 0, 2, 1),
        4: (1, 2, 8, 4),
        8: (1, 1, 3, 1),
    }
    for k, (rec, ev, obs, span) in expected.items():
        assert (c[k]["n_record_cells"], c[k]["n_events"], c[k]["n_cells_observable"], c[k]["n_cells_within_span"]) == (rec, ev, obs, span), k
    assert c[0]["record_share_observable"] == pytest.approx(1.0)
    assert c[1]["record_share_observable"] == pytest.approx(2 / 3)
    assert c[4]["record_share_observable"] == pytest.approx(1 / 8) and c[4]["record_share_within_span"] == pytest.approx(1 / 4)
    assert c[0]["mean_events_per_record_cell"] == pytest.approx(5 / 3)
    assert c[8]["age_bin_end"] is None and c[4]["age_bin_end"] == 7


def test_unknown_age_article_is_excluded_from_age_curve(tmp_path):
    r = eda(tmp_path)
    a = r.summary["age"]
    assert a["n_articles_observed_launch"] == 3 and a["n_articles_unknown_age"] == 1  # A is unknown
    assert int(r.age_curve["n_events"].sum()) == 5 + 3 + 2  # B + C + D events; A's 4 are not in the curve


def test_format_summary_prints_na_not_nan_for_empty_age_bins(tmp_path):
    """Age bin 3 has no record cell in the fixture, so its mean events per record cell is 0/0."""
    text = ga.format_summary(eda(tmp_path, cfg={**CFG, "age_points_reported": [0, 3]}))
    assert "age 3" in text and "n/a" in text and "nan" not in text.lower()


def test_age_summary_points(tmp_path):
    pts = {p["age_bin_start"]: p for p in eda(tmp_path).summary["age"]["points"]}
    assert set(pts) == {0, 1, 4, 8}
    assert pts[0]["record_share_observable"] == pytest.approx(1.0)


# ---------------------------------------------------------------------- monthly


def test_monthly_mix_hand_computed(tmp_path):
    m = eda(tmp_path).monthly_age_mix
    got = {r["age_group"]: (r["n_record_cells"], r["n_events"]) for r in m.iter_rows(named=True)}
    assert got == {"unknown_age": (3, 4), "new": (5, 7), "established": (2, 3)}
    assert m["share_of_month_events"].to_list() == pytest.approx([3 / 14, 7 / 14, 4 / 14])  # established, new, unknown (sorted by name)
    assert set(m["month"].to_list()) == {date(2020, 1, 1)}


def test_monthly_mix_splits_months(tmp_path):
    rows = [("2020-01-31", "c1", A, "0.1", "1"), ("2020-02-01", "c1", A, "0.1", "1"), ("2020-02-02", "c2", A, "0.1", "1")]
    m = eda(tmp_path, rows=rows).monthly_age_mix
    by_month = {r["month"]: r["n_events"] for r in m.iter_rows(named=True)}
    assert by_month == {date(2020, 1, 1): 1, date(2020, 2, 1): 2}


def test_mix_summary_first_and_last_month(tmp_path):
    rows = [("2020-01-31", "c1", A, "0.1", "1"), ("2020-03-15", "c1", B, "0.1", "1")]
    mix = eda(tmp_path, rows=rows).summary["age_mix"]
    assert mix["first_month"]["month"] == "2020-01-01" and mix["last_month"]["month"] == "2020-03-01"
    assert mix["first_month"]["unknown_age"] == pytest.approx(1.0)  # first sale on the first date of the data
    assert mix["last_month"]["new"] == pytest.approx(1.0)  # B first sold 44 days after the data start, age 0


# ----------------------------------------------------------------------- checks


def test_all_checks_pass_and_reference_skipped_without_summary(tmp_path):
    r = eda(tmp_path)
    assert not ga.has_failed_checks(r)
    for name in ["gap_days_equal_span_minus_active_days", "age_curve_conserves_within_span_cells", "age_curve_conserves_observable_cells", "age_curve_conserves_record_cells", "age_curve_conserves_events", "monthly_mix_conserves_events", "one_gap_stats_row_per_article"]:
        assert status(r, name) == ga.PASS, name
    assert status(r, "reference_summary") == ga.SKIPPED


def test_reference_summary_match_and_mismatch(tmp_path):
    ref = {"n_rows": 14, "n_articles": 4, "n_record_cells": 10, "n_cells_within_spans": 5 + 9 + 1 + 2}
    ok = eda(tmp_path, reference=ref)
    assert not ga.has_failed_checks(ok) and status(ok, "matches_step1_n_record_cells") == ga.PASS
    bad = eda(tmp_path, reference={**ref, "n_record_cells": 11})
    assert bad.summary["checks_failed"] == ["matches_step1_n_record_cells"]


def test_reference_not_compared_for_trial_runs(tmp_path):
    ref = {"n_rows": 999, "n_articles": 1, "n_record_cells": 1, "n_cells_within_spans": 1}
    r = eda(tmp_path, reference=ref, partial_rows=5)
    assert not ga.has_failed_checks(r) and status(r, "reference_summary") == ga.SKIPPED
    assert r.summary["scope"]["partial_scan_rows"] == 5


def test_unparseable_dates_fail_one_check_and_are_excluded(tmp_path):
    r = eda(tmp_path, rows=ROWS + [("01/02/2020", "c9", A, "0.1", "1"), ("", "c9", B, "0.1", "1")])
    assert r.summary["scope"]["n_rows_unparseable_date"] == 2 and r.summary["scope"]["n_rows_total"] == 16
    assert r.summary["checks_failed"] == ["no_unparseable_dates"]  # conservation checks still hold on the valid rows


def test_empty_file_raises(tmp_path):
    with pytest.raises(ValueError):
        eda(tmp_path, rows=[])


def test_load_reference_summary(tmp_path):
    full = {
        "scope": {"n_rows_total": 14, "n_articles_with_sales": 4, "partial_scan_rows": None},
        "grid_sparsity": {"n_article_days_with_record": 10, "n_cells_within_article_spans": 17},
    }
    p = tmp_path / "s.json"
    p.write_text(json.dumps(full), encoding="utf-8")
    ref, note = ga.load_reference_summary(p)
    assert ref == {"n_rows": 14, "n_articles": 4, "n_record_cells": 10, "n_cells_within_spans": 17} and note is None
    full["scope"]["partial_scan_rows"] = 5
    p.write_text(json.dumps(full), encoding="utf-8")
    assert ga.load_reference_summary(p)[0] is None
    p.write_text("not json", encoding="utf-8")
    assert ga.load_reference_summary(p)[0] is None
    assert ga.load_reference_summary(tmp_path / "missing.json")[0] is None
    assert ga.load_reference_summary(None)[0] is None


# ---------------------------------------------- randomized comparison with plain Python


def brute_force(rows, cfg):
    """Independent, deliberately naive implementation (loops and dicts, no Polars)."""
    cells = {}
    for t, _c, a, _p, _ch in rows:
        d = date.fromisoformat(t)
        cells[(a, d)] = cells.get((a, d), 0) + 1
    by_art = {}
    for (a, d), n in cells.items():
        by_art.setdefault(a, {})[d] = n
    data_first = min(d for _, d in cells)
    data_last = max(d for _, d in cells)
    gaps, longest = [], {}
    for a, days in by_art.items():
        ds = sorted(days)
        longest[a] = 0
        for x, y in zip(ds, ds[1:]):
            g = (y - x).days - 1
            if g > 0:
                gaps.append(g)
                longest[a] = max(longest[a], g)
    bins = ga.age_bins(cfg["age_daily_bins_until"], cfg["age_cap_days"])

    def bin_of(age):
        return next(lo for lo, hi in bins if lo <= age <= hi)

    curve = {lo: {"rec": 0, "ev": 0, "obs": 0, "span": 0} for lo, _ in bins}
    cutoff = data_first + timedelta(days=cfg["left_censor_margin_days"])
    for a, days in by_art.items():
        first, last = min(days), max(days)
        if first < cutoff:
            continue
        for age in range((data_last - first).days + 1):
            curve[bin_of(age)]["obs"] += 1
            if age <= (last - first).days:
                curve[bin_of(age)]["span"] += 1
        for d, n in days.items():
            b = curve[bin_of((d - first).days)]
            b["rec"] += 1
            b["ev"] += n
    return gaps, longest, curve


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_matches_brute_force_on_random_data(tmp_path, seed):
    rnd = random.Random(seed)
    cfg = {**CFG, "age_daily_bins_until": 5, "age_cap_days": 19, "left_censor_margin_days": 6}
    arts = [f"{i:010d}" for i in range(1, 16)]
    start = date(2020, 1, 1)
    rows = []
    for a in arts:
        first = rnd.randint(0, 40)
        for _ in range(rnd.randint(1, 25)):
            d = start + timedelta(days=min(59, first + int(rnd.expovariate(0.15))))
            rows.append((d.isoformat(), f"c{rnd.randint(0, 99)}", a, "0.1", "1"))
    r = eda(tmp_path, rows=rows, cfg=cfg)
    assert not ga.has_failed_checks(r)

    gaps, longest, curve = brute_force(rows, cfg)
    assert sorted(r.gap_histogram.select(pl.col("gap_days").repeat_by("n_gaps").explode())["gap_days"].to_list()) == sorted(gaps)
    assert {x["article_id"]: x["longest_gap_days"] for x in r.article_gap_stats.iter_rows(named=True)} == longest
    got = {x["age_bin_start"]: x for x in r.age_curve.iter_rows(named=True)}
    for lo, want in curve.items():
        assert (got[lo]["n_record_cells"], got[lo]["n_events"], got[lo]["n_cells_observable"], got[lo]["n_cells_within_span"]) == (want["rec"], want["ev"], want["obs"], want["span"]), (seed, lo)


# --------------------------------------------------------------------- settings


def test_settings_defaults_override_and_validation():
    assert ga.settings({}) == ga.DEFAULTS and ga.settings(None) == ga.DEFAULTS
    assert ga.settings({"eda": {"gaps_and_age": {"young_age_days": 14}}})["young_age_days"] == 14
    with pytest.raises(ValueError):
        ga.settings({"eda": {"gaps_and_age": {"young_age_days": 0}}})
    with pytest.raises(ValueError):
        ga.settings({"eda": {"gaps_and_age": {"age_daily_bins_until": 30, "age_cap_days": 20}}})


def test_repo_config_has_matching_gaps_and_age_section():
    from hm_forecast.config import DEFAULT_DATA_CONFIG, load_yaml

    section = load_yaml(DEFAULT_DATA_CONFIG)["eda"]["gaps_and_age"]
    assert set(section) <= set(ga.DEFAULTS)
    assert ga.settings(load_yaml(DEFAULT_DATA_CONFIG)) == ga.DEFAULTS  # repo config and code defaults agree


# ---------------------------------------------------------------------------- CLI


def _raw(tmp_path, rows=ROWS):
    raw = tmp_path / "raw"
    raw.mkdir()
    write_tx(raw / "transactions_train.csv", rows)
    return raw


def test_cli_end_to_end_writes_all_outputs(tmp_path):
    out = tmp_path / "out"
    assert ga.main(["--raw-dir", str(_raw(tmp_path)), "--output-dir", str(out), "--no-reference"]) == 0
    for name in ["summary.json", "gap_histogram.csv", "article_gap_stats.parquet", "age_curve.csv", "monthly_age_mix.csv"]:
        assert (out / name).is_file(), name
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["scope"]["n_rows_total"] == 14 and summary["checks_failed"] == []
    assert summary["benchmarks"].keys() == {"scan_article_day_table", "gaps", "age_curve", "monthly_mix"}


def test_cli_exit_1_when_step1_summary_disagrees(tmp_path):
    ref = {
        "scope": {"n_rows_total": 15, "n_articles_with_sales": 4, "partial_scan_rows": None},
        "grid_sparsity": {"n_article_days_with_record": 10, "n_cells_within_article_spans": 17},
    }
    ref_path = tmp_path / "ref.json"
    ref_path.write_text(json.dumps(ref), encoding="utf-8")
    args = ["--raw-dir", str(_raw(tmp_path)), "--output-dir", str(tmp_path / "out"), "--reference-summary", str(ref_path)]
    assert ga.main(args) == 1
    ref["scope"]["n_rows_total"] = 14
    ref_path.write_text(json.dumps(ref), encoding="utf-8")
    assert ga.main(args) == 0


def test_cli_exit_2_when_file_missing_or_empty_or_config_missing(tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    assert ga.main(["--raw-dir", str(empty), "--output-dir", str(tmp_path / "o")]) == 2
    raw = _raw(tmp_path)
    assert ga.main(["--raw-dir", str(raw), "--output-dir", str(tmp_path / "o"), "--config", str(tmp_path / "nope.yaml")]) == 2
    raw2 = tmp_path / "raw2"
    raw2.mkdir()
    write_tx(raw2 / "transactions_train.csv", [])
    assert ga.main(["--raw-dir", str(raw2), "--output-dir", str(tmp_path / "o")]) == 2


def test_cli_trial_run_uses_separate_default_folder(tmp_path, monkeypatch):
    full_dir, trial_dir = tmp_path / "full", tmp_path / "trial"
    monkeypatch.setattr(ga, "DEFAULT_OUTPUT_DIR", full_dir)
    monkeypatch.setattr(ga, "DEFAULT_OUTPUT_DIR_SAMPLE", trial_dir)
    assert ga.main(["--raw-dir", str(_raw(tmp_path)), "--n-rows", "4", "--no-reference"]) == 0
    assert (trial_dir / "summary.json").is_file() and not full_dir.exists()
    assert json.loads((trial_dir / "summary.json").read_text(encoding="utf-8"))["scope"]["n_rows_total"] == 4


def test_cli_rejects_non_positive_n_rows(tmp_path):
    with pytest.raises(SystemExit):
        ga.main(["--raw-dir", str(tmp_path), "--n-rows", "0"])
