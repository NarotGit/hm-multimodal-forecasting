"""Stage 3, Step 2: gaps between sales and the effect of article age.

Step 1 showed that most article-days have no record. This step asks *what kind* of
missing days they are, because that decides how we may treat them later. It only
**measures**. It does not filter articles, does not zero-fill, and does not choose
any threshold.

Three questions
---------------
1. **Gaps.** Inside an article's own span (first to last sale), how long are the runs
   of days without a record? A gap of 1-3 days looks like ordinary quiet days. A gap
   of 60 days looks like the article was unavailable or out of season. (The data has
   no inventory information, so we never *claim* either; we only measure lengths.)
2. **Age.** How does the share of days with a record change with the number of days
   since the article's first sale? Only articles whose launch is *observed* are used
   (see "left censoring" below), otherwise "age" would be meaningless.
3. **New versus established.** In each month, how many events come from articles
   that are new (first sold less than ``young_age_days`` ago), established, or of
   unknown age?

Left censoring (why some articles have "unknown age")
-----------------------------------------------------
The data starts on a fixed day. An article first seen in the first
``left_censor_margin_days`` days may have been on sale for years before; we cannot
know its real age. Those articles are labelled ``unknown_age`` and are left out of
the age curve. Articles first seen later are treated as launched inside the data.
This is a measurement convention, not a modelling decision.

Terminology (same as Step 1)
----------------------------
* "record cell": an (article, date) pair with at least one row.
* "gap" (a "no-record run"): consecutive dates strictly between two record dates of
  the same article. A gap of length 3 means 3 days without a record between two
  days that have one. Days before the first sale or after the last sale are not gaps.
* "observable cell": an (article, age) pair that lies between the article's first
  sale and the last date of the data. It includes days *after* the article's last
  sale, so the observable record share also drops when articles are withdrawn.
* "within-span cell": the same, but only up to the article's own last sale.

Two built-in biases to keep in mind when reading the age curve: age 0 is the first
sale, so it is a record by definition (its share is always 100%); and the last sale
day of every article is also a record by definition, which pushes the within-span
share up while the observable share is pushed down by articles that stopped selling.

Checks (exit code 1 if any fails)
---------------------------------
Gap days must add up to (span days - active days) summed over articles; the age
curve must conserve cells, records and events; the monthly table must conserve
events. For a full-file run the totals are also compared with the Step 1 summary
when that file exists.

Outputs, written to ``artifacts/eda/gaps_and_age/`` (git-ignored):
``summary.json``, ``gap_histogram.csv``, ``article_gap_stats.parquet``,
``age_curve.csv``, ``monthly_age_mix.csv``.

Usage:  python -m hm_forecast.eda.gaps_and_age --n-rows 2000000   (trial run)
        python -m hm_forecast.eda.gaps_and_age                    (full file)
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
from hm_forecast.data.profile_transactions import DATE_FORMAT, benchmark, scan_transactions
from hm_forecast.eda.article_daily import describe

DEFAULT_OUTPUT_DIR = REPO_ROOT / "artifacts" / "eda" / "gaps_and_age"
DEFAULT_OUTPUT_DIR_SAMPLE = REPO_ROOT / "artifacts" / "eda" / "gaps_and_age_trial"
DEFAULT_REFERENCE_SUMMARY = REPO_ROOT / "artifacts" / "eda" / "article_daily" / "summary.json"

PASS, FAIL, SKIPPED = "pass", "fail", "skipped"
BIG = 10**9  # upper end of the last (open-ended) age bin
GROUP_NEW, GROUP_ESTABLISHED, GROUP_UNKNOWN = "new", "established", "unknown_age"

DEFAULTS = {
    "gap_hist_cap_days": 60,  # gap lengths above this are pooled in one bucket of the histogram
    "gap_quantiles": [0.50, 0.75, 0.90, 0.95, 0.99],
    "gap_threshold_days": [7, 14, 28, 56, 90],
    "age_daily_bins_until": 28,  # ages 0 .. 27 get one bin each
    "age_cap_days": 364,  # ages from here on are pooled; in between, one bin per week
    "left_censor_margin_days": 28,  # first sale within this many days of the data start = unknown age
    "young_age_days": 28,  # "new" = fewer days than this since the first sale
    "age_points_reported": [0, 1, 2, 7, 14, 27, 28],
}


def settings(config: dict | None) -> dict:
    """Defaults overridden by ``eda.gaps_and_age`` in the data config, if present."""
    merged = dict(DEFAULTS)
    section = ((config or {}).get("eda") or {}).get("gaps_and_age") or {}
    merged.update(section)
    for key in ("gap_hist_cap_days", "age_daily_bins_until", "age_cap_days", "left_censor_margin_days", "young_age_days"):
        if int(merged[key]) < 1:
            raise ValueError(f"{key} must be at least 1")
    if int(merged["age_daily_bins_until"]) >= int(merged["age_cap_days"]):
        raise ValueError("age_daily_bins_until must be smaller than age_cap_days")
    return merged


# --------------------------------------------------------------------------- scan


def article_day_scan(lf: pl.LazyFrame) -> pl.DataFrame:
    """One streaming scan: one row per (article, date) with its event count.

    Rows whose date cannot be parsed end up in a group with a null date, so they are
    counted rather than silently lost. The result has about 7.4 M rows for the full
    file (a few hundred MB), which is why this step works eagerly after the scan.
    """
    return (
        lf.select(
            pl.col("article_id"),
            pl.col("t_dat").str.to_date(DATE_FORMAT, strict=False).alias("date"),
        )
        .group_by("article_id", "date")
        .agg(pl.len().cast(pl.Int64).alias("n_events"))
        .collect(engine="streaming")
    )


def split_bad_dates(raw: pl.DataFrame) -> tuple[pl.DataFrame, int]:
    """Separate rows with an unparseable date. Returns (valid article-days, number of bad rows)."""
    bad = raw.filter(pl.col("date").is_null())
    n_bad = int(bad["n_events"].sum()) if bad.height else 0
    return raw.drop_nulls("date"), n_bad


def article_table(ad: pl.DataFrame) -> pl.DataFrame:
    """One row per article: events, active days, first/last sale date, span length."""
    return (
        ad.group_by("article_id")
        .agg(
            pl.col("n_events").sum().alias("n_events"),
            pl.len().cast(pl.Int64).alias("n_active_days"),
            pl.col("date").min().alias("first_date"),
            pl.col("date").max().alias("last_date"),
        )
        .with_columns(((pl.col("last_date") - pl.col("first_date")).dt.total_days() + 1).alias("span_days"))
        .sort("article_id")
    )


# -------------------------------------------------------------------------- gaps


def gap_table(ad: pl.DataFrame) -> pl.DataFrame:
    """One row per gap: (article_id, gap_days) with gap_days >= 1.

    Sort by article and date; the difference between consecutive record dates of the
    same article minus one is the number of days without a record in between.
    """
    return (
        ad.sort("article_id", "date")
        .select(
            pl.col("article_id"),
            (pl.col("date").diff().over("article_id").dt.total_days() - 1).alias("gap_days"),
        )
        .filter(pl.col("gap_days") > 0)  # the first row of each article is null and drops out here
    )


def article_gap_stats(articles: pl.DataFrame, gaps: pl.DataFrame) -> pl.DataFrame:
    """Per article: number of gaps, longest gap and total gap days (0 if the article has no gap)."""
    g = gaps.group_by("article_id").agg(
        pl.len().cast(pl.Int64).alias("n_gap_runs"),
        pl.col("gap_days").max().alias("longest_gap_days"),
        pl.col("gap_days").sum().alias("total_gap_days"),
    )
    return (
        articles.select("article_id", "n_active_days", "span_days")
        .join(g, on="article_id", how="left")
        .with_columns(pl.col("n_gap_runs", "longest_gap_days", "total_gap_days").fill_null(0))
        .sort("article_id")
    )


def gap_histogram(gaps: pl.DataFrame) -> pl.DataFrame:
    """How many gaps have each length, and how many no-record days they contain in total."""
    return (
        gaps.group_by("gap_days")
        .agg(pl.len().cast(pl.Int64).alias("n_gaps"))
        .with_columns((pl.col("gap_days") * pl.col("n_gaps")).alias("n_gap_days"))
        .sort("gap_days")
    )


def gap_summary(gaps: pl.DataFrame, hist: pl.DataFrame, stats: pl.DataFrame, cfg: dict) -> dict:
    """Distribution of gap lengths and how much of the no-record time is in long gaps."""
    cap = int(cfg["gap_hist_cap_days"])
    n_runs = gaps.height
    total_gap_days = int(gaps["gap_days"].sum()) if n_runs else 0
    multi = stats.filter(pl.col("n_active_days") >= 2)  # an article with one active day cannot have a gap
    rows = []
    for k in [int(v) for v in cfg["gap_threshold_days"]]:
        long = gaps.filter(pl.col("gap_days") >= k)
        art = int((stats["longest_gap_days"] >= k).sum())
        rows.append(
            {
                "k": k,
                "n_gaps_ge_k": long.height,
                "share_of_gaps": long.height / n_runs if n_runs else None,
                "share_of_gap_days_in_gaps_ge_k": int(long["gap_days"].sum()) / total_gap_days if total_gap_days else None,
                "n_articles_with_a_gap_ge_k": art,
                "share_of_articles_with_2plus_active_days": art / multi.height if multi.height else None,
            }
        )
    exact = hist.filter(pl.col("gap_days") <= cap)
    return {
        "note": "a gap is a run of consecutive days without a record strictly between two record days of one article; it is not shown to be zero demand",
        "n_gaps": n_runs,
        "n_gap_days_total": total_gap_days,
        "n_articles": stats.height,
        "n_articles_with_2plus_active_days": multi.height,
        "n_articles_with_at_least_one_gap": int((stats["n_gap_runs"] > 0).sum()),
        "gap_length_days": describe(gaps["gap_days"], [float(q) for q in cfg["gap_quantiles"]]),
        "articles_longest_gap_days": describe(stats.filter(pl.col("n_gap_runs") > 0)["longest_gap_days"], [float(q) for q in cfg["gap_quantiles"]]),
        "thresholds": rows,
        "histogram_cap": cap,
        "histogram_exact": {str(k): int(v) for k, v in zip(exact["gap_days"], exact["n_gaps"])},
        "histogram_pooled_above_cap": int(hist.filter(pl.col("gap_days") > cap)["n_gaps"].sum()),
    }


# --------------------------------------------------------------------------- age


def age_bins(daily_until: int, cap: int) -> list[tuple[int, int]]:
    """Inclusive (low, high) age bins: one per day, then one per week, then one open-ended bin."""
    bins = [(a, a) for a in range(daily_until)]
    lo = daily_until
    while lo < cap:
        bins.append((lo, min(lo + 6, cap - 1)))
        lo += 7
    bins.append((cap, BIG))
    return bins


def age_bin_expr(age: pl.Expr, daily_until: int, cap: int) -> pl.Expr:
    """Lower end of the age bin that each age falls in (matches ``age_bins``)."""
    return (
        pl.when(age < daily_until)
        .then(age)
        .when(age < cap)
        .then(daily_until + (age - daily_until) // 7 * 7)
        .otherwise(pl.lit(cap, dtype=pl.Int64))
    )


def observed_launch_articles(articles: pl.DataFrame, data_first: date, margin_days: int) -> pl.DataFrame:
    """Articles whose first sale is late enough that the first sale is plausibly the launch."""
    return articles.filter(pl.col("first_date") >= data_first + timedelta(days=margin_days))


def age_curve(ad: pl.DataFrame, new: pl.DataFrame, data_last: date, cfg: dict) -> pl.DataFrame:
    """Record share by article age, for articles with an observed launch only."""
    daily_until, cap = int(cfg["age_daily_bins_until"]), int(cfg["age_cap_days"])
    bins = age_bins(daily_until, cap)
    max_obs_age = (pl.lit(data_last) - pl.col("first_date")).dt.total_days()
    max_span_age = (pl.col("last_date") - pl.col("first_date")).dt.total_days()

    exprs = []
    for lo, hi in bins:
        for name, max_age in (("obs", max_obs_age), ("span", max_span_age)):
            exprs.append((pl.min_horizontal(max_age, pl.lit(hi, dtype=pl.Int64)) - lo + 1).clip(lower_bound=0).sum().alias(f"{name}_{lo}"))
    cells = new.select(exprs).row(0, named=True)

    base = pl.DataFrame(
        {
            "age_bin_start": [lo for lo, _ in bins],
            "age_bin_end": [None if hi == BIG else hi for _, hi in bins],
            "n_cells_observable": [int(cells[f"obs_{lo}"]) for lo, _ in bins],
            "n_cells_within_span": [int(cells[f"span_{lo}"]) for lo, _ in bins],
        },
        schema_overrides={"age_bin_end": pl.Int64},
    )
    recs = (
        ad.join(new.select("article_id", "first_date"), on="article_id", how="inner")
        .with_columns((pl.col("date") - pl.col("first_date")).dt.total_days().alias("age"))
        .with_columns(age_bin_expr(pl.col("age"), daily_until, cap).alias("age_bin_start"))
        .group_by("age_bin_start")
        .agg(pl.len().cast(pl.Int64).alias("n_record_cells"), pl.col("n_events").sum().alias("n_events"))
    )
    return (
        base.join(recs, on="age_bin_start", how="left")
        .with_columns(pl.col("n_record_cells", "n_events").fill_null(0))
        .with_columns(
            (pl.col("n_record_cells") / pl.col("n_cells_observable")).alias("record_share_observable"),
            (pl.col("n_record_cells") / pl.col("n_cells_within_span")).alias("record_share_within_span"),
            (pl.col("n_events") / pl.col("n_record_cells")).alias("mean_events_per_record_cell"),
        )
        .sort("age_bin_start")
    )


def age_summary(curve: pl.DataFrame, n_new: int, n_unknown: int, cfg: dict) -> dict:
    wanted = {int(v) for v in cfg["age_points_reported"]}
    points = curve.filter(pl.col("age_bin_start").is_in(sorted(wanted)))
    return {
        "note": (
            "two built-in biases: (1) age 0 is the first sale, so it is a record by definition and its share is always 100%; "
            "(2) observable cells include days after an article's last sale, so record_share_observable also falls when articles are withdrawn, "
            "while within-span shares are pushed up because the last sale day is a record by definition. Read ages 1 and up, and compare the two shares"
        ),
        "left_censor_margin_days": int(cfg["left_censor_margin_days"]),
        "n_articles_observed_launch": n_new,
        "n_articles_unknown_age": n_unknown,
        "points": [
            {
                "age_bin_start": r["age_bin_start"],
                "age_bin_end": r["age_bin_end"],
                "n_cells_observable": r["n_cells_observable"],
                "record_share_observable": r["record_share_observable"],
                "record_share_within_span": r["record_share_within_span"],
                "mean_events_per_record_cell": r["mean_events_per_record_cell"],
            }
            for r in points.iter_rows(named=True)
        ],
    }


# ----------------------------------------------------------------------- monthly


def monthly_age_mix(ad: pl.DataFrame, articles: pl.DataFrame, data_first: date, cfg: dict) -> pl.DataFrame:
    """Per month and age group (new / established / unknown_age): record cells, events, share of the month's events."""
    cutoff = data_first + timedelta(days=int(cfg["left_censor_margin_days"]))
    age = (pl.col("date") - pl.col("first_date")).dt.total_days()
    group = (
        pl.when(pl.col("first_date") < cutoff)
        .then(pl.lit(GROUP_UNKNOWN))
        .when(age < int(cfg["young_age_days"]))
        .then(pl.lit(GROUP_NEW))
        .otherwise(pl.lit(GROUP_ESTABLISHED))
    )
    return (
        ad.join(articles.select("article_id", "first_date"), on="article_id", how="inner")
        .group_by(pl.col("date").dt.truncate("1mo").alias("month"), group.alias("age_group"))
        .agg(pl.len().cast(pl.Int64).alias("n_record_cells"), pl.col("n_events").sum().alias("n_events"))
        .with_columns(pl.col("n_events").sum().over("month").alias("month_events"))
        .with_columns((pl.col("n_events") / pl.col("month_events")).alias("share_of_month_events"))
        .sort("month", "age_group")
    )


def mix_summary(mix: pl.DataFrame) -> dict:
    def shares(sub: pl.DataFrame) -> dict:
        total = int(sub["n_events"].sum())
        return {g: (int(sub.filter(pl.col("age_group") == g)["n_events"].sum()) / total if total else None) for g in (GROUP_NEW, GROUP_ESTABLISHED, GROUP_UNKNOWN)}

    months = mix["month"].unique().sort()
    return {
        "overall_share_of_events": shares(mix),
        "first_month": {"month": str(months[0]), **shares(mix.filter(pl.col("month") == months[0]))},
        "last_month": {"month": str(months[-1]), **shares(mix.filter(pl.col("month") == months[-1]))},
        "note": "months at the start of the data contain only unknown_age and (late in the month) new articles; per-month detail is in monthly_age_mix.csv",
    }


# ------------------------------------------------------------------------ checks


def _check(name: str, ok: bool | None, detail: str) -> dict:
    return {"name": name, "status": SKIPPED if ok is None else (PASS if ok else FAIL), "detail": detail}


def load_reference_summary(path: Path | None) -> tuple[dict | None, str | None]:
    """Totals from the Step 1 summary of a full-file run, or ``(None, reason)`` if unusable."""
    if path is None:
        return None, "reference comparison disabled (--no-reference)"
    if not Path(path).is_file():
        return None, f"no Step 1 summary at {path}"
    try:
        s = json.loads(Path(path).read_text(encoding="utf-8"))
        if s["scope"].get("partial_scan_rows") is not None:
            return None, f"{path} is a trial-run summary, not a full-file summary"
        return {
            "n_rows": int(s["scope"]["n_rows_total"]),
            "n_articles": int(s["scope"]["n_articles_with_sales"]),
            "n_record_cells": int(s["grid_sparsity"]["n_article_days_with_record"]),
            "n_cells_within_spans": int(s["grid_sparsity"]["n_cells_within_article_spans"]),
        }, None
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return None, f"could not read {path}: {type(exc).__name__}: {exc}"


def run_checks(
    n_rows_total: int,
    n_rows_bad_date: int,
    ad: pl.DataFrame,
    articles: pl.DataFrame,
    gaps: pl.DataFrame,
    gap_stats: pl.DataFrame,
    new: pl.DataFrame,
    curve: pl.DataFrame,
    mix: pl.DataFrame,
    data_last: date,
    reference: dict | None,
    reference_note: str | None,
    partial: bool,
) -> list[dict]:
    """Conservation checks (what goes in must come out) plus an optional comparison with Step 1."""
    gap_days = int(gaps["gap_days"].sum()) if gaps.height else 0
    gap_days_expected = int((articles["span_days"] - articles["n_active_days"]).sum())
    span_expected = int(new["span_days"].sum()) if new.height else 0
    obs_expected = int(((pl.Series([data_last] * new.height, dtype=pl.Date) - new["first_date"]).dt.total_days() + 1).sum()) if new.height else 0
    rec_expected = int(new["n_active_days"].sum()) if new.height else 0
    ev_expected = int(new["n_events"].sum()) if new.height else 0
    total_events = int(ad["n_events"].sum())
    checks = [
        _check("no_unparseable_dates", n_rows_bad_date == 0, f"{n_rows_bad_date} rows with a missing or unparseable t_dat"),
        _check("gap_days_equal_span_minus_active_days", gap_days == gap_days_expected, f"gaps {gap_days:,}; span minus active days {gap_days_expected:,}"),
        _check("one_gap_stats_row_per_article", gap_stats.height == articles.height, f"{gap_stats.height:,} rows; {articles.height:,} articles"),
        _check("age_curve_conserves_within_span_cells", int(curve["n_cells_within_span"].sum()) == span_expected, f"curve {int(curve['n_cells_within_span'].sum()):,}; expected {span_expected:,}"),
        _check("age_curve_conserves_observable_cells", int(curve["n_cells_observable"].sum()) == obs_expected, f"curve {int(curve['n_cells_observable'].sum()):,}; expected {obs_expected:,}"),
        _check("age_curve_conserves_record_cells", int(curve["n_record_cells"].sum()) == rec_expected, f"curve {int(curve['n_record_cells'].sum()):,}; expected {rec_expected:,}"),
        _check("age_curve_conserves_events", int(curve["n_events"].sum()) == ev_expected, f"curve {int(curve['n_events'].sum()):,}; expected {ev_expected:,}"),
        _check("monthly_mix_conserves_events", int(mix["n_events"].sum()) == total_events, f"monthly {int(mix['n_events'].sum()):,}; article-days {total_events:,}"),
        _check("rows_total_equals_valid_plus_bad", n_rows_total == total_events + n_rows_bad_date, f"all rows {n_rows_total:,}; valid {total_events:,}; bad date {n_rows_bad_date:,}"),
    ]
    if partial:
        checks.append(_check("reference_summary", None, "trial run (--n-rows): totals not compared with the Step 1 full-file summary"))
    elif reference is None:
        checks.append(_check("reference_summary", None, reference_note or "no Step 1 summary found"))
    else:
        pairs = {
            "n_rows": (n_rows_total, reference["n_rows"]),
            "n_articles": (articles.height, reference["n_articles"]),
            "n_record_cells": (ad.height, reference["n_record_cells"]),
            "n_cells_within_spans": (int(articles["span_days"].sum()), reference["n_cells_within_spans"]),
        }
        for name, (ours, theirs) in pairs.items():
            checks.append(_check(f"matches_step1_{name}", ours == theirs, f"this step {ours:,}; Step 1 {theirs:,}"))
    return checks


# ------------------------------------------------------------------------ the run


@dataclass
class GapsAndAgeEda:
    summary: dict
    gap_histogram: pl.DataFrame
    article_gap_stats: pl.DataFrame
    age_curve: pl.DataFrame
    monthly_age_mix: pl.DataFrame


def build_eda(
    lf: pl.LazyFrame,
    cfg: dict,
    reference: dict | None = None,
    reference_note: str | None = None,
    partial_rows: int | None = None,
    benchmarks: dict | None = None,
) -> GapsAndAgeEda:
    """Scan once, derive the tables and the summary, and run the checks."""
    bench = benchmarks if benchmarks is not None else {}
    with benchmark(bench, "scan_article_day_table"):
        raw = article_day_scan(lf)
    ad, n_bad = split_bad_dates(raw)
    n_total = int(raw["n_events"].sum()) if raw.height else 0
    if ad.is_empty():
        raise ValueError("no rows with a valid t_dat: nothing to analyse")
    data_first, data_last = ad["date"].min(), ad["date"].max()

    articles = article_table(ad)
    with benchmark(bench, "gaps"):
        gaps = gap_table(ad)
        gap_stats = article_gap_stats(articles, gaps)
        hist = gap_histogram(gaps)
    new = observed_launch_articles(articles, data_first, int(cfg["left_censor_margin_days"]))
    with benchmark(bench, "age_curve"):
        curve = age_curve(ad, new, data_last, cfg)
    with benchmark(bench, "monthly_mix"):
        mix = monthly_age_mix(ad, articles, data_first, cfg)

    checks = run_checks(n_total, n_bad, ad, articles, gaps, gap_stats, new, curve, mix, data_last, reference, reference_note, partial_rows is not None)
    summary = {
        "scope": {
            "n_rows_total": n_total,
            "n_rows_unparseable_date": n_bad,
            "n_articles_with_sales": articles.height,
            "n_article_days_with_record": ad.height,
            "first_date": str(data_first),
            "last_date": str(data_last),
            "partial_scan_rows": partial_rows,
        },
        "gaps": gap_summary(gaps, hist, gap_stats, cfg),
        "age": age_summary(curve, new.height, articles.height - new.height, cfg),
        "age_mix": mix_summary(mix),
        "checks": checks,
        "checks_failed": [c["name"] for c in checks if c["status"] == FAIL],
        "benchmarks": bench,
    }
    return GapsAndAgeEda(summary, hist, gap_stats, curve, mix)


def has_failed_checks(result: GapsAndAgeEda) -> bool:
    return bool(result.summary["checks_failed"])


def write_outputs(result: GapsAndAgeEda, out_dir: Path, source: Path | None = None) -> list[Path]:
    """Write the summary and the tables. Returns the paths written."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "gap_histogram": out_dir / "gap_histogram.csv",
        "gap_stats": out_dir / "article_gap_stats.parquet",
        "age_curve": out_dir / "age_curve.csv",
        "mix": out_dir / "monthly_age_mix.csv",
        "summary": out_dir / "summary.json",
    }
    result.gap_histogram.write_csv(paths["gap_histogram"])
    result.article_gap_stats.write_parquet(paths["gap_stats"])  # Parquet keeps the zero-padded article_id as text
    result.age_curve.write_csv(paths["age_curve"])
    result.monthly_age_mix.write_csv(paths["mix"])
    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source_file": None if source is None else str(source),
        **result.summary,
    }
    paths["summary"].write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    return list(paths.values())


def _pct(v: float | None) -> str:
    return "n/a" if v is None or v != v else f"{v:.1%}"  # v != v is true only for NaN (an empty age bin)


def _num(v: float | None) -> str:
    return "n/a" if v is None or v != v else f"{v:.2f}"


def format_summary(result: GapsAndAgeEda) -> str:
    s = result.summary
    sc, g, a, m = s["scope"], s["gaps"], s["age"], s["age_mix"]
    gl = g["gap_length_days"]
    lines = [
        f"Rows: {sc['n_rows_total']:,}   Articles: {sc['n_articles_with_sales']:,}   Article-days with a record: {sc['n_article_days_with_record']:,}   "
        f"Dates: {sc['first_date']} to {sc['last_date']}",
        f"Gaps (no-record runs inside article spans): {g['n_gaps']:,} gaps holding {g['n_gap_days_total']:,} days; "
        f"{g['n_articles_with_at_least_one_gap']:,} of {g['n_articles_with_2plus_active_days']:,} articles with 2+ active days have at least one",
    ]
    if gl.get("n"):
        lines.append(f"Gap length in days: median {gl['p50']:,.0f}, p75 {gl['p75']:,.0f}, p90 {gl['p90']:,.0f}, p99 {gl['p99']:,.0f}, max {gl['max']:,}")
    for t in g["thresholds"]:
        lines.append(
            f"  gaps of >= {t['k']:>2} days: {t['n_gaps_ge_k']:,} gaps ({_pct(t['share_of_gaps'])} of gaps) "
            f"hold {_pct(t['share_of_gap_days_in_gaps_ge_k'])} of all gap days; {t['n_articles_with_a_gap_ge_k']:,} articles have one"
        )
    lines.append(f"Age curve ({a['n_articles_observed_launch']:,} articles with observed launch, {a['n_articles_unknown_age']:,} with unknown age):")
    for p in a["points"]:
        end = "+" if p["age_bin_end"] is None else ("" if p["age_bin_end"] == p["age_bin_start"] else f"-{p['age_bin_end']}")
        lines.append(
            f"  age {p['age_bin_start']}{end:<4} record share: {_pct(p['record_share_observable'])} of observable cells, "
            f"{_pct(p['record_share_within_span'])} of within-span cells; mean events per record cell {_num(p['mean_events_per_record_cell'])}"
        )
    o, f, l = m["overall_share_of_events"], m["first_month"], m["last_month"]
    lines += [
        f"Events from new / established / unknown-age articles: overall {_pct(o['new'])} / {_pct(o['established'])} / {_pct(o['unknown_age'])}",
        f"  first month {f['month']}: {_pct(f['new'])} / {_pct(f['established'])} / {_pct(f['unknown_age'])}   last month {l['month']}: {_pct(l['new'])} / {_pct(l['established'])} / {_pct(l['unknown_age'])}",
        "Benchmarks: " + ", ".join(f"{k}: {v['seconds']}s peak {v['peak_memory_mb']} MB" for k, v in s["benchmarks"].items()),
        "Checks:",
    ]
    lines += [f"  {c['status'].upper():7} {c['name']}: {c['detail']}" for c in s["checks"]]
    lines.append("Result: " + ("CHECK FAILURES" if s["checks_failed"] else "all checks passed"))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Gaps between sales and article-age effects (Stage 3, Step 2).")
    parser.add_argument("--raw-dir", type=Path, help="Override raw_data_dir from configs/local.yaml.")
    parser.add_argument("--config", type=Path, default=DEFAULT_DATA_CONFIG)
    parser.add_argument("--output-dir", type=Path, default=None, help="Output folder (default depends on --n-rows).")
    parser.add_argument("--n-rows", type=int, default=None, help="Trial run: scan only the first N rows.")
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
        print(f"Could not run the gaps-and-age EDA: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2

    print(f"Source: {tx_path}")
    print(format_summary(result))
    written = write_outputs(result, out_dir, tx_path)
    print("Written: " + ", ".join(str(p) for p in written))
    return 1 if has_failed_checks(result) else 0


if __name__ == "__main__":
    sys.exit(main())
