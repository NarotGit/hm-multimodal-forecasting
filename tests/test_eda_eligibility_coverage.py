"""Tests for the eligibility-coverage EDA (Stage 3, Step 3). Synthetic data only.

Hand-checkable fixture. Data window 2020-01-01 .. 2020-01-20. Test settings: horizon 3 days,
origins every 5 days starting 4 days after the first date -> origins Jan 5, Jan 10, Jan 15.
Rules: history >= 0 or 4 days; recency "any" or "sold in the last 2 days".

    article  record days (events)
    A        Jan 1 (1), Jan 2 (1), Jan 4 (2), Jan 6 (1), Jan 12 (2), Jan 16 (1)
    B        Jan 3 (1), Jan 11 (3), Jan 12 (1)
    C        Jan 8 (1), Jan 13 (2), Jan 14 (1)
    D        Jan 18 (5)
    E        Jan 20 (1)                          (only there to end the data on Jan 20)

Origin Jan 5 (window Jan 6-8): known A (history 5 days, last sale 1 day ago), B (3 days, 2 days ago).
    window events: A 1 (Jan 6), C 1 (Jan 8, C has no history yet = unseen)  -> total 2, unseen 1
Origin Jan 10 (window Jan 11-13): known A (10, 4), B (8, 7), C (3, 2).
    window events: B 3+1 over 2 days, A 2 over 1 day, C 2 over 1 day -> total 8, unseen 0
Origin Jan 15 (window Jan 16-18): known A (15, 3), B (13, 3), C (8, 1).
    window events: A 1 (Jan 16), D 5 (Jan 18, unseen) -> total 6, unseen 5

(history days, days since last sale) are in brackets.
Per origin and rule: (eligible articles, events covered, eligible with a window event, record cells):
    rule             Jan 5        Jan 10       Jan 15
    h0, any          (2,1,1,1)    (3,8,3,4)    (3,1,1,1)
    h0, last 2d      (1,1,1,1)    (0,0,0,0)    (1,0,0,0)
    h4, any          (1,1,1,1)    (2,6,2,3)    (3,1,1,1)
    h4, last 2d      (1,1,1,1)    (0,0,0,0)    (1,0,0,0)
"""

import csv
import json
import random
from datetime import date, timedelta

import polars as pl
import pytest

from hm_forecast.data import profile_transactions as pt
from hm_forecast.eda import eligibility_coverage as ec
from hm_forecast.eda.gaps_and_age import article_day_scan, split_bad_dates

HEADER = ["t_dat", "customer_id", "article_id", "price", "sales_channel_id"]
A, B, C, D, E = "0000000101", "0000000102", "0000000103", "0000000104", "0000000105"
O5, O10, O15 = date(2020, 1, 5), date(2020, 1, 10), date(2020, 1, 15)


def rows_for(article, days_and_counts):
    return [(f"2020-01-{d:02d}", f"c{i}", article, "0.1", "1") for d, n in days_and_counts for i in range(n)]


ROWS = (
    rows_for(A, [(1, 1), (2, 1), (4, 2), (6, 1), (12, 2), (16, 1)])
    + rows_for(B, [(3, 1), (11, 3), (12, 1)])
    + rows_for(C, [(8, 1), (13, 2), (14, 1)])
    + rows_for(D, [(18, 5)])
    + rows_for(E, [(20, 1)])
)

CFG = {
    **ec.DEFAULTS,
    "horizon_days": 3,
    "origin_spacing_days": 5,
    "origin_warmup_days": 4,
    "min_history_days": [0, 4],
    "recency_days": [None, 2],
}
RULES = ec.rule_list(CFG)


def write_tx(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(HEADER)
        w.writerows(rows)
    return path


def eda(tmp_path, rows=ROWS, cfg=CFG, **kwargs):
    path = write_tx(tmp_path / "tx.csv", rows)
    return ec.build_eda(pt.scan_transactions(path), cfg, **kwargs)


def article_days(tmp_path, rows=ROWS):
    path = write_tx(tmp_path / "tx.csv", rows)
    return split_bad_dates(article_day_scan(pt.scan_transactions(path)))[0]


def status(result, name):
    return next(c["status"] for c in result.summary["checks"] if c["name"] == name)


# ------------------------------------------------------------------- origins


def test_origin_dates():
    assert ec.origin_dates(date(2020, 1, 1), date(2020, 1, 20), 3, 4, 5) == [O5, O10, O15]
    assert ec.origin_dates(date(2020, 1, 1), date(2020, 1, 8), 3, 4, 5) == [O5]  # Jan 5 + 3 = Jan 8 still fits
    assert ec.origin_dates(date(2020, 1, 1), date(2020, 1, 7), 3, 4, 5) == []  # window would pass the last date


def test_window_too_short_raises_clear_error(tmp_path):
    with pytest.raises(ValueError, match="data window too short"):
        eda(tmp_path, rows=rows_for(A, [(1, 1), (7, 1)]))


def test_rule_list_and_ids():
    assert RULES == [(0, None), (0, 2), (4, None), (4, 2)]
    assert [ec.rule_id(m, w) for m, w in RULES] == ["h0_rany", "h0_r2", "h4_rany", "h4_r2"]


# ------------------------------------------------------------- hand computed


def test_origins_table_hand_computed(tmp_path):
    o = {r["origin"]: r for r in eda(tmp_path).origins.iter_rows(named=True)}
    assert set(o) == {O5, O10, O15}
    got = {k: (v["n_known_articles"], v["future_events_total"], v["future_events_unseen_articles"]) for k, v in o.items()}
    assert got == {O5: (2, 2, 1), O10: (3, 8, 0), O15: (3, 6, 5)}
    assert o[O5]["share_future_events_unseen"] == pytest.approx(0.5)
    assert o[O15]["share_future_events_unseen"] == pytest.approx(5 / 6)


def test_per_origin_rule_counts_hand_computed(tmp_path):
    t = eda(tmp_path).per_origin_rule
    got = {
        (r["origin"], r["rule_id"]): (r["n_eligible"], r["future_events_covered"], r["n_eligible_with_future_event"])
        for r in t.iter_rows(named=True)
    }
    expected = {
        ("h0_rany", O5): (2, 1, 1), ("h0_rany", O10): (3, 8, 3), ("h0_rany", O15): (3, 1, 1),
        ("h0_r2", O5): (1, 1, 1), ("h0_r2", O10): (0, 0, 0), ("h0_r2", O15): (1, 0, 0),
        ("h4_rany", O5): (1, 1, 1), ("h4_rany", O10): (2, 6, 2), ("h4_rany", O15): (3, 1, 1),
        ("h4_r2", O5): (1, 1, 1), ("h4_r2", O10): (0, 0, 0), ("h4_r2", O15): (1, 0, 0),
    }
    assert got == {(o, r): v for (r, o), v in expected.items()}


def test_derived_shares_hand_computed(tmp_path):
    t = eda(tmp_path).per_origin_rule
    row = lambda rid, o: t.filter((pl.col("rule_id") == rid) & (pl.col("origin") == o)).row(0, named=True)  # noqa: E731
    r = row("h0_rany", O10)
    assert r["share_of_known_articles"] == pytest.approx(1.0) and r["share_future_events_covered"] == pytest.approx(1.0)
    assert r["share_eligible_article_days_with_record"] == pytest.approx(4 / (3 * 3))  # 4 record cells over 3 articles x 3 days
    assert r["mean_future_events_per_eligible"] == pytest.approx(8 / 3)
    r = row("h4_rany", O10)  # C (3 days of history) is excluded
    assert r["share_of_known_articles"] == pytest.approx(2 / 3) and r["share_future_events_covered"] == pytest.approx(6 / 8)
    assert r["share_of_known_events_covered"] == pytest.approx(6 / 8)
    r = row("h0_rany", O15)  # D's 5 events are unseen: cannot be covered by any rule
    assert r["share_future_events_covered"] == pytest.approx(1 / 6) and r["share_of_known_events_covered"] == pytest.approx(1.0)
    r = row("h0_r2", O10)  # nobody qualifies: shares are undefined, not zero
    assert r["n_eligible"] == 0 and r["share_eligible_with_future_event"] is None and r["mean_future_events_per_eligible"] is None
    assert r["share_eligible_article_days_with_record"] is None


def test_by_rule_aggregates_over_origins(tmp_path):
    by = {r["rule_id"]: r for r in eda(tmp_path).by_rule.iter_rows(named=True)}
    r = by["h0_rany"]
    assert r["n_origins"] == 3 and r["mean_n_eligible"] == pytest.approx((2 + 3 + 3) / 3)
    assert r["mean_share_future_events_covered"] == pytest.approx((0.5 + 1.0 + 1 / 6) / 3)
    assert r["min_share_future_events_covered"] == pytest.approx(1 / 6) and r["max_share_future_events_covered"] == pytest.approx(1.0)
    assert r["mean_share_eligible_with_future_event"] == pytest.approx((1 / 2 + 1.0 + 1 / 3) / 3)
    assert by["h4_rany"]["mean_share_future_events_covered"] == pytest.approx((0.5 + 0.75 + 1 / 6) / 3)
    # rules with no eligible article at some origin average only over origins where the share exists
    assert by["h0_r2"]["mean_share_eligible_with_future_event"] == pytest.approx((1.0 + 0.0) / 2)


def test_by_rule_order_puts_no_recency_condition_first(tmp_path):
    ids = eda(tmp_path).by_rule["rule_id"].to_list()
    assert ids == ["h0_rany", "h0_r2", "h4_rany", "h4_r2"]


def test_summary_origins_block(tmp_path):
    o = eda(tmp_path).summary["origins"]
    assert o["n_origins"] == 3 and o["first_origin"] == "2020-01-05" and o["last_origin"] == "2020-01-15"
    assert o["share_future_events_from_unseen_articles"]["mean"] == pytest.approx((0.5 + 0.0 + 5 / 6) / 3)
    assert o["share_future_events_from_unseen_articles"]["max"] == pytest.approx(5 / 6)


# ------------------------------------------------------------------ no leakage


def test_eligibility_ignores_everything_after_the_origin(tmp_path):
    """Removing every row after the origin must not change who is eligible (only the targets disappear)."""
    ad = article_days(tmp_path)
    for origin in (O5, O10, O15):
        full_origin, full_rows = ec.evaluate_origin(ad, origin, 3, RULES)
        cut = ad.filter(pl.col("date") <= origin)
        cut_origin, cut_rows = ec.evaluate_origin(cut, origin, 3, RULES)
        assert [r["n_eligible"] for r in full_rows] == [r["n_eligible"] for r in cut_rows], origin
        assert full_origin["n_known_articles"] == cut_origin["n_known_articles"]
        assert cut_origin["future_events_total"] == 0 and all(r["future_events_covered"] == 0 for r in cut_rows)


def test_eligibility_does_not_depend_on_future_volume(tmp_path):
    """Making the future 100x busier changes the targets, never the eligible set."""
    ad = article_days(tmp_path)
    boosted = ad.with_columns(pl.when(pl.col("date") > O10).then(pl.col("n_events") * 100).otherwise(pl.col("n_events")).alias("n_events"))
    _, base = ec.evaluate_origin(ad, O10, 3, RULES)
    _, big = ec.evaluate_origin(boosted, O10, 3, RULES)
    assert [r["n_eligible"] for r in base] == [r["n_eligible"] for r in big]
    assert [r["future_events_covered"] for r in big] != [r["future_events_covered"] for r in base]


# ----------------------------------------------------------------------- checks


def test_all_checks_pass_and_reference_skipped_without_summary(tmp_path):
    r = eda(tmp_path)
    assert not ec.has_failed_checks(r)
    for name in ["known_plus_unseen_events_equal_window_total", "rules_are_nested", "most_permissive_rule_contains_all_known_articles", "rows_total_equals_valid_plus_bad"]:
        assert status(r, name) == ec.PASS, name
    assert status(r, "reference_summary") == ec.SKIPPED


def test_nesting_check_detects_a_violation():
    good = pl.DataFrame(
        {
            "origin": [O5] * 2,
            "min_history_days": [0, 4],
            "recency_days": [None, None],
            "n_eligible": [5, 3],
            "future_events_covered": [10, 6],
            "n_eligible_with_future_event": [4, 2],
        },
        schema_overrides={"recency_days": pl.Int64},
    )
    assert ec.nesting_violations(good) == 0
    bad = good.with_columns(pl.Series("n_eligible", [3, 5]))  # the stricter rule (history >= 4) admits more articles
    assert ec.nesting_violations(bad) > 0


def test_permissive_rule_check_is_skipped_when_not_in_grid(tmp_path):
    r = eda(tmp_path, cfg={**CFG, "min_history_days": [4], "recency_days": [2]})
    assert status(r, "most_permissive_rule_contains_all_known_articles") == ec.SKIPPED and not ec.has_failed_checks(r)


def test_reference_summary_match_and_mismatch(tmp_path):
    n_cells = len({(r[2], r[0]) for r in ROWS})
    ref = {"n_rows": len(ROWS), "n_articles": 5, "n_record_cells": n_cells, "n_cells_within_spans": 0}
    ok = eda(tmp_path, reference=ref)
    assert not ec.has_failed_checks(ok) and status(ok, "matches_step1_n_record_cells") == ec.PASS
    bad = eda(tmp_path, reference={**ref, "n_articles": 6})
    assert bad.summary["checks_failed"] == ["matches_step1_n_articles"]


def test_reference_not_compared_for_trial_runs(tmp_path):
    ref = {"n_rows": 999, "n_articles": 1, "n_record_cells": 1, "n_cells_within_spans": 1}
    r = eda(tmp_path, reference=ref, partial_rows=5)
    assert not ec.has_failed_checks(r) and status(r, "reference_summary") == ec.SKIPPED


def test_unparseable_dates_fail_one_check_and_are_excluded(tmp_path):
    r = eda(tmp_path, rows=ROWS + [("01/02/2020", "c9", A, "0.1", "1"), ("", "c9", B, "0.1", "1")])
    assert r.summary["scope"]["n_rows_unparseable_date"] == 2 and r.summary["scope"]["n_rows_total"] == len(ROWS) + 2
    assert r.summary["checks_failed"] == ["no_unparseable_dates"]


def test_empty_file_raises(tmp_path):
    with pytest.raises(ValueError):
        eda(tmp_path, rows=[])


# ---------------------------------------------- randomized comparison with plain Python


def brute_force(rows, cfg):
    cells = {}
    for t, _c, a, _p, _ch in rows:
        d = date.fromisoformat(t)
        cells[(a, d)] = cells.get((a, d), 0) + 1
    data_first, data_last = min(d for _, d in cells), max(d for _, d in cells)
    horizon = cfg["horizon_days"]
    out = {}
    for origin in ec.origin_dates(data_first, data_last, horizon, cfg["origin_warmup_days"], cfg["origin_spacing_days"]):
        end = origin + timedelta(days=horizon)
        hist = {}
        for (a, d), _n in cells.items():
            if d <= origin:
                lo, hi = hist.get(a, (d, d))
                hist[a] = (min(lo, d), max(hi, d))
        fut_events, fut_days = {}, {}
        for (a, d), n in cells.items():
            if origin < d <= end:
                fut_events[a] = fut_events.get(a, 0) + n
                fut_days[a] = fut_days.get(a, 0) + 1
        for m, w in ec.rule_list(cfg):
            elig = [a for a, (first, last) in hist.items() if (origin - first).days + 1 >= m and (w is None or (origin - last).days < w)]
            out[(origin, m, w)] = (
                len(elig),
                sum(fut_events.get(a, 0) for a in elig),
                sum(1 for a in elig if fut_events.get(a, 0) > 0),
                sum(fut_days.get(a, 0) for a in elig),
            )
    return out


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_matches_brute_force_on_random_data(tmp_path, seed):
    rnd = random.Random(seed)
    cfg = {**CFG, "horizon_days": 4, "origin_spacing_days": 7, "origin_warmup_days": 10, "min_history_days": [0, 3, 10], "recency_days": [None, 3, 10]}
    start = date(2020, 1, 1)
    rows = []
    for i in range(1, 21):
        first = rnd.randint(0, 45)
        for _ in range(rnd.randint(1, 30)):
            d = start + timedelta(days=min(69, first + int(rnd.expovariate(0.12))))
            rows.append((d.isoformat(), f"c{rnd.randint(0, 99)}", f"{i:010d}", "0.1", "1"))
    r = eda(tmp_path, rows=rows, cfg=cfg)
    assert not ec.has_failed_checks(r)
    want = brute_force(rows, cfg)
    assert want, "the random data should produce at least one origin"
    got = {
        (x["origin"], x["min_history_days"], x["recency_days"]): (x["n_eligible"], x["future_events_covered"], x["n_eligible_with_future_event"], round(x["share_eligible_article_days_with_record"] * x["n_eligible"] * cfg["horizon_days"]) if x["n_eligible"] else 0)
        for x in r.per_origin_rule.iter_rows(named=True)
    }
    assert got == want


# --------------------------------------------------------------------- settings


def test_settings_defaults_override_and_validation():
    assert ec.settings({}) == ec.DEFAULTS and ec.settings(None) == ec.DEFAULTS
    assert ec.settings({"eda": {"eligibility_coverage": {"horizon_days": 14}}})["horizon_days"] == 14
    bad = [
        {"horizon_days": 0},
        {"min_history_days": []},
        {"min_history_days": [-1]},
        {"recency_days": [0]},
        {"origin_warmup_days": 10, "recency_days": [None, 30]},  # warm-up shorter than the longest look-back
    ]
    for section in bad:
        with pytest.raises(ValueError):
            ec.settings({"eda": {"eligibility_coverage": section}})


def test_repo_config_has_matching_section():
    from hm_forecast.config import DEFAULT_DATA_CONFIG, load_yaml

    cfg = load_yaml(DEFAULT_DATA_CONFIG)
    assert set(cfg["eda"]["eligibility_coverage"]) <= set(ec.DEFAULTS)
    assert ec.settings(cfg) == ec.DEFAULTS  # repo config and code defaults agree


# ----------------------------------------------------------------------- output


def test_format_summary_has_no_nan_and_lists_every_rule(tmp_path):
    text = ec.format_summary(eda(tmp_path))
    assert "nan" not in text.lower()
    for rid in ["history>= 0d, sold in last  any", "history>= 4d, sold in last   2d"]:
        assert rid in text


def test_outputs_written_and_json_is_valid(tmp_path):
    r = eda(tmp_path)
    ec.write_outputs(r, tmp_path / "out")
    for name in ["summary.json", "origins.csv", "coverage_by_origin_rule.csv", "coverage_by_rule.csv"]:
        assert (tmp_path / "out" / name).is_file(), name
    s = json.loads((tmp_path / "out" / "summary.json").read_text(encoding="utf-8"))
    assert len(s["rules"]) == 4 and s["checks_failed"] == []


# ---------------------------------------------------------------------------- CLI


def _raw(tmp_path, rows=ROWS):
    raw = tmp_path / "raw"
    raw.mkdir()
    write_tx(raw / "transactions_train.csv", rows)
    return raw


def test_cli_end_to_end(tmp_path):
    cfg_path = tmp_path / "data.yaml"
    cfg_path.write_text(
        "eda:\n  eligibility_coverage:\n    horizon_days: 3\n    origin_spacing_days: 5\n    origin_warmup_days: 4\n    min_history_days: [0, 4]\n    recency_days: [null, 2]\n",
        encoding="utf-8",
    )
    out = tmp_path / "out"
    assert ec.main(["--raw-dir", str(_raw(tmp_path)), "--output-dir", str(out), "--config", str(cfg_path), "--no-reference"]) == 0
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["scope"]["n_rows_total"] == len(ROWS) and summary["origins"]["n_origins"] == 3
    assert summary["benchmarks"].keys() == {"scan_article_day_table", "evaluate_origins"}


def test_cli_exit_1_when_step1_summary_disagrees(tmp_path):
    cfg_path = tmp_path / "data.yaml"
    cfg_path.write_text("eda:\n  eligibility_coverage:\n    horizon_days: 3\n    origin_spacing_days: 5\n    origin_warmup_days: 4\n    min_history_days: [0, 4]\n    recency_days: [null, 2]\n", encoding="utf-8")
    n_cells = len({(r[2], r[0]) for r in ROWS})
    ref = {"scope": {"n_rows_total": len(ROWS) + 1, "n_articles_with_sales": 5, "partial_scan_rows": None}, "grid_sparsity": {"n_article_days_with_record": n_cells, "n_cells_within_article_spans": 0}}
    ref_path = tmp_path / "ref.json"
    ref_path.write_text(json.dumps(ref), encoding="utf-8")
    args = ["--raw-dir", str(_raw(tmp_path)), "--output-dir", str(tmp_path / "out"), "--config", str(cfg_path), "--reference-summary", str(ref_path)]
    assert ec.main(args) == 1
    ref["scope"]["n_rows_total"] = len(ROWS)
    ref_path.write_text(json.dumps(ref), encoding="utf-8")
    assert ec.main(args) == 0


def test_cli_exit_2_when_file_missing_config_missing_or_window_too_short(tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    assert ec.main(["--raw-dir", str(empty), "--output-dir", str(tmp_path / "o")]) == 2
    raw = _raw(tmp_path)
    assert ec.main(["--raw-dir", str(raw), "--output-dir", str(tmp_path / "o"), "--config", str(tmp_path / "nope.yaml")]) == 2
    assert ec.main(["--raw-dir", str(raw), "--output-dir", str(tmp_path / "o"), "--no-reference"]) == 2  # default 56-day warm-up > 20 days of data


def test_cli_trial_run_uses_separate_default_folder(tmp_path, monkeypatch):
    cfg_path = tmp_path / "data.yaml"
    cfg_path.write_text("eda:\n  eligibility_coverage:\n    horizon_days: 3\n    origin_spacing_days: 5\n    origin_warmup_days: 4\n    min_history_days: [0]\n    recency_days: [null]\n", encoding="utf-8")
    full_dir, trial_dir = tmp_path / "full", tmp_path / "trial"
    monkeypatch.setattr(ec, "DEFAULT_OUTPUT_DIR", full_dir)
    monkeypatch.setattr(ec, "DEFAULT_OUTPUT_DIR_SAMPLE", trial_dir)
    assert ec.main(["--raw-dir", str(_raw(tmp_path)), "--n-rows", "30", "--config", str(cfg_path), "--no-reference"]) == 0
    assert (trial_dir / "summary.json").is_file() and not full_dir.exists()


def test_cli_rejects_non_positive_n_rows(tmp_path):
    with pytest.raises(SystemExit):
        ec.main(["--raw-dir", str(tmp_path), "--n-rows", "0"])
