"""Stage 3, Step 3: what would each candidate eligibility rule cost?

Steps 1 and 2 showed that most article-days have no record, that long silences hold
most of the missing days, and that many sales come from newly launched articles. Before
we *choose* which articles to forecast (the eligibility rule), we measure what each
candidate rule would include and what it would leave out. This step only **measures**.
It does not choose a rule, does not zero-fill anything and writes no training data.

The set-up (one "forecast origin")
----------------------------------
Pick a day ``t`` (the origin). Pretend we are standing at the end of day ``t``:

* **History** = all rows dated ``t`` or earlier. This is the only information a rule may use.
* **Target window** = the next ``horizon_days`` days, ``t + 1 .. t + horizon``.

A rule is a pair of conditions, both computed from history only:

* ``min_history_days`` (m): the article's first sale is at least ``m`` days back,
  i.e. ``t - first_sale + 1 >= m``. This is *observed* history inside the data; for an
  article that was on sale before the data starts it is only a lower bound.
* ``recency_days`` (w): the article sold at least once in the last ``w`` days,
  i.e. ``t - last_sale < w``. ``None`` means no recency condition.

For every origin and rule we report how many articles qualify, how much of the target
window's events they cover, how often an eligible article has any record in the window,
and what share of eligible article-days in the window have a record.

Two things no history-based rule can cover
------------------------------------------
* Events from articles with **no sale on or before the origin** ("unseen articles",
  i.e. launches inside the target window). They are reported separately for every origin.
* Days without a record are **not** claimed to be zero demand. The record share of
  eligible article-days only says how often the target would be non-empty.

Origins
-------
Every ``origin_spacing_days`` days, starting ``origin_warmup_days`` after the first date
(so that every rule's look-back fits inside the data) and ending when the target window
would pass the last date. With the default spacing of 28 days every origin falls on the
same weekday, so weekly patterns do not differ between origins.

Checks (exit code 1 if any fails)
---------------------------------
Events of known + unseen articles must add up to all events in the target window, rules
must be nested (a stricter rule never admits more articles or events), the most
permissive rule must contain every known article, and for a full-file run the totals must
match the Step 1 summary.

Outputs, written to ``artifacts/eda/eligibility_coverage/`` (git-ignored):
``summary.json``, ``origins.csv``, ``coverage_by_origin_rule.csv``, ``coverage_by_rule.csv``.

Usage:  python -m hm_forecast.eda.eligibility_coverage --n-rows 8000000   (trial run, about 170 days)
        python -m hm_forecast.eda.eligibility_coverage                    (full file)
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import polars as pl

from hm_forecast.config import DEFAULT_DATA_CONFIG, REPO_ROOT, load_yaml, resolve_raw_data_dir
from hm_forecast.data.profile_transactions import benchmark, scan_transactions
from hm_forecast.eda.gaps_and_age import article_day_scan, load_reference_summary, split_bad_dates

DEFAULT_OUTPUT_DIR = REPO_ROOT / "artifacts" / "eda" / "eligibility_coverage"
DEFAULT_OUTPUT_DIR_SAMPLE = REPO_ROOT / "artifacts" / "eda" / "eligibility_coverage_trial"
DEFAULT_REFERENCE_SUMMARY = REPO_ROOT / "artifacts" / "eda" / "article_daily" / "summary.json"

PASS, FAIL, SKIPPED = "pass", "fail", "skipped"
NO_LIMIT = 10**9  # stands in for "no recency condition" when comparing rules

DEFAULTS = {
    "horizon_days": 7,
    "origin_spacing_days": 28,
    "origin_warmup_days": 56,  # must be at least as large as every rule's look-back
    "min_history_days": [0, 7, 28],
    "recency_days": [None, 7, 14, 28, 56],  # None = no recency condition
}


def settings(config: dict | None) -> dict:
    """Defaults overridden by ``eda.eligibility_coverage`` in the data config, if present."""
    merged = dict(DEFAULTS)
    section = ((config or {}).get("eda") or {}).get("eligibility_coverage") or {}
    merged.update(section)
    for key in ("horizon_days", "origin_spacing_days", "origin_warmup_days"):
        if int(merged[key]) < 1:
            raise ValueError(f"{key} must be at least 1")
    if not merged["min_history_days"] or not merged["recency_days"]:
        raise ValueError("min_history_days and recency_days must each contain at least one value")
    if any(int(m) < 0 for m in merged["min_history_days"]):
        raise ValueError("min_history_days values must be 0 or more")
    if any(w is not None and int(w) < 1 for w in merged["recency_days"]):
        raise ValueError("recency_days values must be null (no condition) or at least 1")
    look_back = max([int(m) for m in merged["min_history_days"]] + [int(w) for w in merged["recency_days"] if w is not None])
    if int(merged["origin_warmup_days"]) < look_back:
        raise ValueError(f"origin_warmup_days ({merged['origin_warmup_days']}) must be at least the longest rule look-back ({look_back})")
    return merged


def rule_list(cfg: dict) -> list[tuple[int, int | None]]:
    """All (min_history_days, recency_days) combinations, in a fixed order."""
    return [(int(m), None if w is None else int(w)) for m in cfg["min_history_days"] for w in cfg["recency_days"]]


def rule_id(min_history: int, recency: int | None) -> str:
    return f"h{min_history}_r{'any' if recency is None else recency}"


def origin_dates(data_first: date, data_last: date, horizon: int, warmup: int, spacing: int) -> list[date]:
    """Origins whose look-back and whole target window lie inside the data."""
    out = []
    t = data_first + timedelta(days=warmup)
    while t + timedelta(days=horizon) <= data_last:
        out.append(t)
        t += timedelta(days=spacing)
    return out


# ------------------------------------------------------------------- one origin


def evaluate_origin(ad: pl.DataFrame, origin: date, horizon: int, rules: list[tuple[int, int | None]]) -> tuple[dict, list[dict]]:
    """Evaluate every rule at one origin. Eligibility uses rows dated ``origin`` or earlier only."""
    end = origin + timedelta(days=horizon)
    feats = (
        ad.filter(pl.col("date") <= origin)
        .group_by("article_id")
        .agg(pl.col("date").min().alias("first_date"), pl.col("date").max().alias("last_date"))
    )
    target = ad.filter((pl.col("date") > origin) & (pl.col("date") <= end))
    fut = target.group_by("article_id").agg(pl.col("n_events").sum().alias("future_events"), pl.len().cast(pl.Int64).alias("future_days"))
    total_future = int(target["n_events"].sum()) if target.height else 0
    unseen = fut.join(feats.select("article_id"), on="article_id", how="anti")
    unseen_events = int(unseen["future_events"].sum()) if unseen.height else 0

    joined = (
        feats.join(fut, on="article_id", how="left")
        .with_columns(pl.col("future_events", "future_days").fill_null(0))
        .with_columns(
            ((pl.lit(origin) - pl.col("first_date")).dt.total_days() + 1).alias("history_days"),
            (pl.lit(origin) - pl.col("last_date")).dt.total_days().alias("days_since_last"),
        )
    )
    exprs = []
    for i, (m, w) in enumerate(rules):
        cond = pl.col("history_days") >= m
        if w is not None:
            cond = cond & (pl.col("days_since_last") < w)
        exprs += [
            cond.cast(pl.Int64).sum().alias(f"n_{i}"),
            pl.when(cond).then(pl.col("future_events")).otherwise(0).sum().alias(f"ev_{i}"),
            (cond & (pl.col("future_events") > 0)).cast(pl.Int64).sum().alias(f"hit_{i}"),
            pl.when(cond).then(pl.col("future_days")).otherwise(0).sum().alias(f"cells_{i}"),
        ]
    got = joined.select(exprs).row(0, named=True)
    n_known = joined.height
    known_events = int(joined["future_events"].sum()) if n_known else 0

    origin_row = {
        "origin": origin,
        "target_end": end,
        "n_known_articles": n_known,
        "future_events_total": total_future,
        "future_events_known_articles": known_events,
        "future_events_unseen_articles": unseen_events,
        "share_future_events_unseen": unseen_events / total_future if total_future else None,
    }
    rows = []
    for i, (m, w) in enumerate(rules):
        n, ev, hit, cells = int(got[f"n_{i}"]), int(got[f"ev_{i}"]), int(got[f"hit_{i}"]), int(got[f"cells_{i}"])
        rows.append(
            {
                "origin": origin,
                "rule_id": rule_id(m, w),
                "min_history_days": m,
                "recency_days": w,
                "n_known_articles": n_known,
                "n_eligible": n,
                "share_of_known_articles": n / n_known if n_known else None,
                "future_events_total": total_future,
                "future_events_covered": ev,
                "share_future_events_covered": ev / total_future if total_future else None,
                "share_of_known_events_covered": ev / known_events if known_events else None,
                "n_eligible_with_future_event": hit,
                "share_eligible_with_future_event": hit / n if n else None,
                "share_eligible_article_days_with_record": cells / (n * horizon) if n else None,
                "mean_future_events_per_eligible": ev / n if n else None,
            }
        )
    return origin_row, rows


# ----------------------------------------------------------------- aggregation


def by_rule_table(per_origin_rule: pl.DataFrame) -> pl.DataFrame:
    """Mean / min / max over origins for every rule."""
    return (
        per_origin_rule.group_by("rule_id", "min_history_days", "recency_days")
        .agg(
            pl.len().cast(pl.Int64).alias("n_origins"),
            pl.col("n_eligible").mean().alias("mean_n_eligible"),
            pl.col("share_of_known_articles").mean().alias("mean_share_of_known_articles"),
            pl.col("share_future_events_covered").mean().alias("mean_share_future_events_covered"),
            pl.col("share_future_events_covered").min().alias("min_share_future_events_covered"),
            pl.col("share_future_events_covered").max().alias("max_share_future_events_covered"),
            pl.col("share_of_known_events_covered").mean().alias("mean_share_of_known_events_covered"),
            pl.col("share_eligible_with_future_event").mean().alias("mean_share_eligible_with_future_event"),
            pl.col("share_eligible_article_days_with_record").mean().alias("mean_share_eligible_article_days_with_record"),
            pl.col("mean_future_events_per_eligible").mean().alias("mean_future_events_per_eligible"),
        )
        .sort("min_history_days", "recency_days")  # nulls (no recency condition) come first
    )


def origins_summary(origins: pl.DataFrame) -> dict:
    s = origins["share_future_events_unseen"].drop_nulls()
    return {
        "n_origins": origins.height,
        "first_origin": str(origins["origin"].min()),
        "last_origin": str(origins["origin"].max()),
        "n_known_articles": {"min": int(origins["n_known_articles"].min()), "mean": float(origins["n_known_articles"].mean()), "max": int(origins["n_known_articles"].max())},
        "future_events_per_window": {"min": int(origins["future_events_total"].min()), "mean": float(origins["future_events_total"].mean()), "max": int(origins["future_events_total"].max())},
        "share_future_events_from_unseen_articles": {"min": float(s.min()), "mean": float(s.mean()), "max": float(s.max())} if s.len() else None,
    }


# ------------------------------------------------------------------------ checks


def _check(name: str, ok: bool | None, detail: str) -> dict:
    return {"name": name, "status": SKIPPED if ok is None else (PASS if ok else FAIL), "detail": detail}


def nesting_violations(per_origin_rule: pl.DataFrame) -> int:
    """Count pairs where a stricter rule admits more articles or events than a looser one."""
    key = lambda w: NO_LIMIT if w is None else w  # noqa: E731
    bad = 0
    for _origin, grp in per_origin_rule.group_by("origin"):
        rows = grp.select("min_history_days", "recency_days", "n_eligible", "future_events_covered", "n_eligible_with_future_event").rows()
        for m1, w1, n1, e1, h1 in rows:
            for m2, w2, n2, e2, h2 in rows:
                if m1 >= m2 and key(w1) <= key(w2) and (n1 > n2 or e1 > e2 or h1 > h2):
                    bad += 1
    return bad


def run_checks(
    n_rows_total: int,
    n_rows_bad_date: int,
    n_valid_events: int,
    n_valid_cells: int,
    n_articles: int,
    origins: pl.DataFrame,
    per_origin_rule: pl.DataFrame,
    reference: dict | None,
    reference_note: str | None,
    partial: bool,
) -> list[dict]:
    split_bad = int(((origins["future_events_known_articles"] + origins["future_events_unseen_articles"]) != origins["future_events_total"]).sum())
    permissive = per_origin_rule.filter((pl.col("min_history_days") == 0) & pl.col("recency_days").is_null())
    if permissive.is_empty():
        permissive_check = _check("most_permissive_rule_contains_all_known_articles", None, "rule (0 days, no recency condition) is not in the grid")
    else:
        miss = int((permissive["n_eligible"] != permissive["n_known_articles"]).sum())
        permissive_check = _check("most_permissive_rule_contains_all_known_articles", miss == 0, f"{miss} origins where the rule differs from the known-article count")
    nest = nesting_violations(per_origin_rule)
    checks = [
        _check("no_unparseable_dates", n_rows_bad_date == 0, f"{n_rows_bad_date} rows with a missing or unparseable t_dat"),
        _check("known_plus_unseen_events_equal_window_total", split_bad == 0, f"{split_bad} origins where known + unseen events differ from the window total"),
        _check("rules_are_nested", nest == 0, f"{nest} violations (a stricter rule admitting more than a looser one)"),
        permissive_check,
        _check("rows_total_equals_valid_plus_bad", n_rows_total == n_valid_events + n_rows_bad_date, f"all rows {n_rows_total:,}; valid {n_valid_events:,}; bad date {n_rows_bad_date:,}"),
    ]
    if partial:
        checks.append(_check("reference_summary", None, "trial run (--n-rows): totals not compared with the Step 1 full-file summary"))
    elif reference is None:
        checks.append(_check("reference_summary", None, reference_note or "no Step 1 summary found"))
    else:
        for name, ours, theirs in [
            ("n_rows", n_rows_total, reference["n_rows"]),
            ("n_articles", n_articles, reference["n_articles"]),
            ("n_record_cells", n_valid_cells, reference["n_record_cells"]),
        ]:
            checks.append(_check(f"matches_step1_{name}", ours == theirs, f"this step {ours:,}; Step 1 {theirs:,}"))
    return checks


# ------------------------------------------------------------------------ the run


@dataclass
class EligibilityCoverageEda:
    summary: dict
    origins: pl.DataFrame
    per_origin_rule: pl.DataFrame
    by_rule: pl.DataFrame


def build_eda(
    lf: pl.LazyFrame,
    cfg: dict,
    reference: dict | None = None,
    reference_note: str | None = None,
    partial_rows: int | None = None,
    benchmarks: dict | None = None,
) -> EligibilityCoverageEda:
    bench = benchmarks if benchmarks is not None else {}
    with benchmark(bench, "scan_article_day_table"):
        raw = article_day_scan(lf)
    ad, n_bad = split_bad_dates(raw)
    n_total = int(raw["n_events"].sum()) if raw.height else 0
    if ad.is_empty():
        raise ValueError("no rows with a valid t_dat: nothing to analyse")
    data_first, data_last = ad["date"].min(), ad["date"].max()

    horizon = int(cfg["horizon_days"])
    origins_list = origin_dates(data_first, data_last, horizon, int(cfg["origin_warmup_days"]), int(cfg["origin_spacing_days"]))
    if not origins_list:
        n_days = (data_last - data_first).days + 1
        raise ValueError(
            f"data window too short: {n_days} days of data, but at least {int(cfg['origin_warmup_days']) + horizon + 1} days are needed "
            f"for one origin (origin_warmup_days {cfg['origin_warmup_days']} + horizon_days {horizon} + 1). For a trial run use a larger --n-rows."
        )
    rules = rule_list(cfg)

    origin_rows, rule_rows = [], []
    with benchmark(bench, "evaluate_origins"):
        for t in origins_list:
            o, r = evaluate_origin(ad, t, horizon, rules)
            origin_rows.append(o)
            rule_rows.extend(r)
    origins = pl.DataFrame(origin_rows)
    per_origin_rule = pl.DataFrame(rule_rows, schema_overrides={"recency_days": pl.Int64}, infer_schema_length=None)
    by_rule = by_rule_table(per_origin_rule)

    n_articles = ad["article_id"].n_unique()
    checks = run_checks(n_total, n_bad, int(ad["n_events"].sum()), ad.height, n_articles, origins, per_origin_rule, reference, reference_note, partial_rows is not None)
    summary = {
        "scope": {
            "n_rows_total": n_total,
            "n_rows_unparseable_date": n_bad,
            "n_articles_with_sales": n_articles,
            "n_article_days_with_record": ad.height,
            "first_date": str(data_first),
            "last_date": str(data_last),
            "partial_scan_rows": partial_rows,
        },
        "settings": {k: cfg[k] for k in DEFAULTS},
        "origins": origins_summary(origins),
        "rules": by_rule.to_dicts(),
        "checks": checks,
        "checks_failed": [c["name"] for c in checks if c["status"] == FAIL],
        "benchmarks": bench,
    }
    return EligibilityCoverageEda(summary, origins, per_origin_rule, by_rule)


def has_failed_checks(result: EligibilityCoverageEda) -> bool:
    return bool(result.summary["checks_failed"])


def write_outputs(result: EligibilityCoverageEda, out_dir: Path, source: Path | None = None) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "origins": out_dir / "origins.csv",
        "per_origin_rule": out_dir / "coverage_by_origin_rule.csv",
        "by_rule": out_dir / "coverage_by_rule.csv",
        "summary": out_dir / "summary.json",
    }
    result.origins.write_csv(paths["origins"])
    result.per_origin_rule.write_csv(paths["per_origin_rule"])
    result.by_rule.write_csv(paths["by_rule"])
    payload = {"generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "source_file": None if source is None else str(source), **result.summary}
    paths["summary"].write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    return list(paths.values())


def _pct(v: float | None) -> str:
    return "n/a" if v is None or v != v else f"{v:.1%}"


def format_summary(result: EligibilityCoverageEda) -> str:
    s = result.summary
    sc, o, st = s["scope"], s["origins"], s["settings"]
    u = o["share_future_events_from_unseen_articles"]
    lines = [
        f"Rows: {sc['n_rows_total']:,}   Articles: {sc['n_articles_with_sales']:,}   Dates: {sc['first_date']} to {sc['last_date']}",
        f"Origins: {o['n_origins']} from {o['first_origin']} to {o['last_origin']} (every {st['origin_spacing_days']} days); target window = next {st['horizon_days']} days",
        f"Known articles at an origin: min {o['n_known_articles']['min']:,}, mean {o['n_known_articles']['mean']:,.0f}, max {o['n_known_articles']['max']:,}; events per window: mean {o['future_events_per_window']['mean']:,.0f}",
        "Events in the window from articles with NO sale up to the origin (no rule can cover these): "
        + ("n/a" if u is None else f"mean {_pct(u['mean'])}, min {_pct(u['min'])}, max {_pct(u['max'])}"),
        "Rules (history only; averages over origins). Coverage = share of ALL events in the window:",
    ]
    for r in s["rules"]:
        w = "any" if r["recency_days"] is None else f"{r['recency_days']}d"
        lines.append(
            f"  history>={r['min_history_days']:>2}d, sold in last {w:>4}: eligible {r['mean_n_eligible']:>9,.0f} ({_pct(r['mean_share_of_known_articles'])} of known) | "
            f"coverage {_pct(r['mean_share_future_events_covered'])} (min {_pct(r['min_share_future_events_covered'])}, max {_pct(r['max_share_future_events_covered'])}) | "
            f"eligible with a sale in window {_pct(r['mean_share_eligible_with_future_event'])} | article-days with a record {_pct(r['mean_share_eligible_article_days_with_record'])}"
        )
    lines.append("Benchmarks: " + ", ".join(f"{k}: {v['seconds']}s peak {v['peak_memory_mb']} MB" for k, v in s["benchmarks"].items()))
    lines.append("Checks:")
    lines += [f"  {c['status'].upper():7} {c['name']}: {c['detail']}" for c in s["checks"]]
    lines.append("Result: " + ("CHECK FAILURES" if s["checks_failed"] else "all checks passed"))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Eligibility-rule coverage at forecast origins (Stage 3, Step 3).")
    parser.add_argument("--raw-dir", type=Path, help="Override raw_data_dir from configs/local.yaml.")
    parser.add_argument("--config", type=Path, default=DEFAULT_DATA_CONFIG)
    parser.add_argument("--output-dir", type=Path, default=None, help="Output folder (default depends on --n-rows).")
    parser.add_argument("--n-rows", type=int, default=None, help="Trial run: scan only the first N rows (about 8,000,000 gives 4 origins).")
    parser.add_argument("--reference-summary", type=Path, default=DEFAULT_REFERENCE_SUMMARY, help="Step 1 summary.json to compare totals with.")
    parser.add_argument("--no-reference", action="store_true", help="Skip the comparison with the Step 1 summary.")
    args = parser.parse_args(argv)
    if args.n_rows is not None and args.n_rows <= 0:
        parser.error("--n-rows must be a positive integer")
    out_dir = args.output_dir or (DEFAULT_OUTPUT_DIR_SAMPLE if args.n_rows else DEFAULT_OUTPUT_DIR)

    try:
        raw_dir = args.raw_dir if args.raw_dir else resolve_raw_data_dir()
        tx_path = raw_dir / "transactions_train.csv"
        if not tx_path.is_file():
            raise FileNotFoundError(f"{tx_path.name} not found in {raw_dir}")
        cfg = settings(load_yaml(args.config))
        reference, note = load_reference_summary(None if args.no_reference else args.reference_summary)
        result = build_eda(scan_transactions(tx_path, args.n_rows), cfg, reference, note, partial_rows=args.n_rows)
    except (FileNotFoundError, ValueError, KeyError, OSError, pl.exceptions.PolarsError) as exc:
        print(f"Could not run the eligibility-coverage EDA: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2

    print(f"Source: {tx_path}")
    print(format_summary(result))
    written = write_outputs(result, out_dir, tx_path)
    print("Written: " + ", ".join(str(p) for p in written))
    return 1 if has_failed_checks(result) else 0


if __name__ == "__main__":
    sys.exit(main())
