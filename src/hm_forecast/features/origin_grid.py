"""Stage 5, Step 1: the article-day history grid for ONE forecast origin.

Given a forecast origin ``t`` (the last day whose sales the model may see), this builds
the table that every later feature is computed from. Decisions D-008 and D-009:

* Eligible articles (D-008): at least one recorded sale in ``t-27 .. t`` (the window is
  ``lookback_days`` long, taken from the ``splits`` section of ``configs/data.yaml``).
  There is no minimum history, so a brand-new article is eligible after its first sale.
* One row per eligible article and window day (D-009):
    - day before the article's first recorded sale  -> ``n_events`` is null (masked, unknown);
    - day on/after its first sale with no record     -> ``n_events`` is 0 (recorded zero);
    - day with a record                              -> the event count.
  Nothing is filled beyond the data. A zero means "no recorded event", never "no demand".
* ``days_since_last_sale`` and ``unknown_age`` (first sale within the first 28 days of the
  data, so the true article age is unknown) are returned per article.

Leakage: the ONLY place that decides what the grid may see is the ``date <= origin`` filter in
``build_origin_grid``. Counts after the origin never influence any output (tested by changing
future rows and checking nothing moves). ``load_origin_counts`` goes through ``splits``, so the
locked final test period cannot be read without ``allow_test=True``.

This step builds the HISTORY side only. Targets (the next 7 days), lag features, rolling
statistics and calendar features are later steps. Nothing is written to disk: a grid is cheap
to rebuild, and persisting one per origin would be hundreds of millions of rows.
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path

import polars as pl
import yaml

from hm_forecast.data import canonical, splits

# D-009: an article whose first sale falls in the first 28 days of the data may have started
# selling earlier, so its age is unknown.
UNKNOWN_AGE_DAYS = 28

COUNT_COLUMNS = ["article_id", "date", "n_events"]
GRID_COLUMNS = ["article_id", "date", "lag_days", "n_events"]
ARTICLE_COLUMNS = ["article_id", "first_sale_date", "last_sale_date", "days_since_last_sale", "unknown_age"]
GRID_SCHEMA = {"article_id": pl.String, "date": pl.Date, "lag_days": pl.Int32, "n_events": pl.Int32}
ARTICLE_SCHEMA = {
    "article_id": pl.String,
    "first_sale_date": pl.Date,
    "last_sale_date": pl.Date,
    "days_since_last_sale": pl.Int32,
    "unknown_age": pl.Boolean,
}


class OriginGridError(Exception):
    """The origin or the counts cannot produce a valid grid."""


@dataclass(frozen=True)
class OriginGrid:
    """Result for one origin. ``grid`` is long (one row per article and day), sorted by article, date."""

    origin: date
    window_start: date
    data_start: date
    lookback_days: int
    n_articles_seen: int  # articles with at least one sale up to the origin (eligible or not)
    articles: pl.DataFrame  # one row per eligible article
    grid: pl.DataFrame  # article_id, date, lag_days (0 = origin day), n_events (null = masked)


def window_start_of(origin: date, lookback_days: int) -> date:
    return origin - timedelta(days=lookback_days - 1)


def data_start_of(cfg: dict) -> date:
    """First date of the data: the first training origin is the data start plus ``lookback_days - 1``."""
    first_origin = cfg["train_first_origin"]
    if not isinstance(first_origin, date) or isinstance(first_origin, datetime):
        raise OriginGridError(f"train_first_origin must be a date, got {first_origin!r}")
    return first_origin - timedelta(days=cfg["lookback_days"] - 1)


def build_origin_grid(
    counts: pl.DataFrame,
    origin: date,
    lookback_days: int,
    data_start: date,
    unknown_age_days: int = UNKNOWN_AGE_DAYS,
) -> OriginGrid:
    """Build the D-008 / D-009 grid for ``origin`` from record-cell counts (no zero rows)."""
    if not isinstance(origin, date) or isinstance(origin, datetime):
        raise OriginGridError(f"origin must be a datetime.date, got {origin!r}")
    if not isinstance(lookback_days, int) or lookback_days < 1:
        raise OriginGridError(f"lookback_days must be a positive integer, got {lookback_days!r}")
    missing = [c for c in COUNT_COLUMNS if c not in counts.columns]
    if missing:
        raise OriginGridError(f"counts is missing columns {missing}; expected {COUNT_COLUMNS}")

    window_start = window_start_of(origin, lookback_days)
    if window_start < data_start:
        raise OriginGridError(
            f"origin {origin} needs history from {window_start}, but the data starts on {data_start}; "
            f"the first usable origin is {data_start + timedelta(days=lookback_days - 1)}"
        )

    # The single leakage gate: nothing after the origin is looked at below this line.
    history = counts.select(COUNT_COLUMNS).filter(pl.col("date") <= origin)
    if history.height:
        if sum(history.null_count().row(0)) > 0:
            raise OriginGridError("counts contains nulls in article_id, date or n_events")
        if int(history["n_events"].min()) < 1:
            raise OriginGridError(
                "counts contains rows with n_events < 1; the canonical file holds record cells only "
                "(zeros are created here, by D-009)"
            )

    per_article = history.group_by("article_id").agg(
        first_sale_date=pl.col("date").min(),
        last_sale_date=pl.col("date").max(),
    )
    articles = (
        per_article.filter(pl.col("last_sale_date") >= window_start)  # D-008
        .with_columns(
            days_since_last_sale=(pl.lit(origin) - pl.col("last_sale_date")).dt.total_days().cast(pl.Int32),
            unknown_age=pl.col("first_sale_date") < data_start + timedelta(days=unknown_age_days),
        )
        .select(ARTICLE_COLUMNS)
        .sort("article_id")
    )

    dates = pl.DataFrame({"date": pl.date_range(window_start, origin, interval="1d", eager=True)})
    skeleton = articles.select("article_id", "first_sale_date").join(dates, how="cross")
    window_counts = history.filter(pl.col("date") >= window_start)
    grid = (
        skeleton.join(window_counts, on=["article_id", "date"], how="left")
        .with_columns(
            n_events=pl.when(pl.col("date") < pl.col("first_sale_date"))
            .then(pl.lit(None, dtype=pl.Int32))  # D-009: before the first sale = masked
            .otherwise(pl.col("n_events").fill_null(0))  # after it: no record = 0 recorded events
            .cast(pl.Int32),
            lag_days=(pl.lit(origin) - pl.col("date")).dt.total_days().cast(pl.Int32),
        )
        .select(GRID_COLUMNS)
        .sort("article_id", "date")
    )

    return OriginGrid(
        origin=origin,
        window_start=window_start,
        data_start=data_start,
        lookback_days=lookback_days,
        n_articles_seen=per_article.height,
        articles=articles,
        grid=grid,
    )


def load_origin_counts(
    counts_manifest_path: Path, cfg: dict, origin: date, allow_test: bool = False
) -> tuple[str, pl.DataFrame]:
    """Verified counts for the split that owns ``origin``. Returns (split name, counts).

    The counts can run past the origin (up to the split's last target date); ``build_origin_grid``
    removes everything after the origin. Origins in a gap between splits, or off the origin grid,
    are refused. The locked test split raises ``SplitLockedError`` unless ``allow_test`` is True.
    """
    split = splits.assign_origin(cfg, origin)
    if split is None:
        raise OriginGridError(
            f"{origin} is not a forecast origin of any split (it lies in a gap between splits "
            f"or off the origin grid); see splits.origins(cfg, split)"
        )
    counts = splits.read_split_counts(counts_manifest_path, cfg, split, allow_test=allow_test)
    return split, counts


def run_checks(result: OriginGrid, counts: pl.DataFrame) -> list[dict]:
    """Check a built grid against its rules and, independently, against the raw counts.

    Each check is ``{"name", "ok", "detail"}``. ``counts`` is the same table the grid was built from.
    """
    checks: list[dict] = []

    def add(name: str, ok: bool, detail: str) -> None:
        checks.append({"name": name, "ok": bool(ok), "detail": detail})

    g, a = result.grid, result.articles
    origin, window_start, length = result.origin, result.window_start, result.lookback_days
    n_art = a.height

    add(
        "schema",
        list(g.columns) == GRID_COLUMNS
        and dict(g.schema) == GRID_SCHEMA
        and list(a.columns) == ARTICLE_COLUMNS
        and dict(a.schema) == ARTICLE_SCHEMA,
        f"grid {dict(g.schema)}; articles {dict(a.schema)}",
    )
    add("articles_unique", a["article_id"].n_unique() == n_art, f"{n_art:,} eligible articles")

    if g.height:
        dmin, dmax, ndates = g["date"].min(), g["date"].max(), g["date"].n_unique()
        add(
            "window_dates",
            dmin == window_start and dmax == origin and ndates == length,
            f"{dmin}..{dmax}, {ndates} distinct dates (expected {window_start}..{origin}, {length})",
        )
    else:
        add("window_dates", True, "no eligible articles, grid is empty")

    per_article_rows = g.group_by("article_id").len()
    same_articles = (
        a.select("article_id").join(per_article_rows.select("article_id"), on="article_id", how="anti").height == 0
        and per_article_rows.select("article_id").join(a.select("article_id"), on="article_id", how="anti").height == 0
    )
    add(
        "rows_per_article",
        g.height == n_art * length and same_articles and bool((per_article_rows["len"] == length).all()),
        f"{g.height:,} rows for {n_art:,} articles x {length} days",
    )
    add(
        "key_unique",
        g.select("article_id", "date").unique().height == g.height,
        "one row per (article_id, date)",
    )
    bad_lag = g.filter((pl.lit(origin) - pl.col("date")).dt.total_days() != pl.col("lag_days")).height
    add("lag_consistent", bad_lag == 0, f"{bad_lag:,} rows where lag_days != origin - date")

    unmasked = g["n_events"].drop_nulls()
    add(
        "counts_valid",
        unmasked.len() == 0 or int(unmasked.min()) >= 0,
        f"smallest unmasked count {int(unmasked.min()) if unmasked.len() else 'n/a'}",
    )

    joined = g.join(a.select("article_id", "first_sale_date"), on="article_id", how="left")
    mask_mismatch = joined.filter(pl.col("n_events").is_null() != (pl.col("date") < pl.col("first_sale_date"))).height
    add("masking_rule", mask_mismatch == 0, f"{mask_mismatch:,} cells masked wrongly (null iff before first sale)")

    in_window = counts.filter((pl.col("date") >= window_start) & (pl.col("date") <= origin))
    expected_ids = in_window.select("article_id").unique()
    missing = expected_ids.join(a.select("article_id"), on="article_id", how="anti").height
    extra = a.select("article_id").join(expected_ids, on="article_id", how="anti").height
    add(
        "eligible_set_complete",
        missing == 0 and extra == 0,
        f"{missing:,} sold-in-window articles missing, {extra:,} grid articles without a sale in the window",
    )

    last_in_grid = (
        g.filter(pl.col("n_events") > 0).group_by("article_id").agg(grid_last=pl.col("date").max())
    )
    recency = a.join(last_in_grid, on="article_id", how="left")
    bad_recency = recency.filter(
        pl.col("grid_last").is_null()
        | (pl.col("grid_last") != pl.col("last_sale_date"))
        | (pl.col("days_since_last_sale") != (pl.lit(origin) - pl.col("last_sale_date")).dt.total_days())
        | (pl.col("days_since_last_sale") < 0)
        | (pl.col("days_since_last_sale") > length - 1)
    ).height
    add(
        "eligibility_and_recency",
        bad_recency == 0,
        f"{bad_recency:,} articles whose last sale / days_since_last_sale disagrees with the grid",
    )

    grid_total = int(g["n_events"].sum() or 0)
    counts_total = int(in_window.join(a.select("article_id"), on="article_id", how="semi")["n_events"].sum() or 0)
    add(
        "conservation",
        grid_total == counts_total,
        f"grid {grid_total:,} events vs counts {counts_total:,} for the same articles and days",
    )

    add(
        "history_only",
        a.height == 0 or (a["first_sale_date"].max() <= origin and a["last_sale_date"].max() <= origin),
        f"latest first/last sale dates are not after the origin {origin}",
    )

    if counts.height:
        cmin = counts["date"].min()
        add(
            "data_start_matches_counts",
            cmin == result.data_start,
            f"first date in counts {cmin}, data start from the split config {result.data_start}",
        )
    return checks


def format_report(result: OriginGrid, split: str, checks: list[dict], seconds: float) -> str:
    a, g = result.articles, result.grid
    n_art, rows = a.height, g.height
    masked = int(g["n_events"].null_count())
    unmasked = rows - masked
    empty = int((g["n_events"] == 0).sum() or 0)
    events = int(g["n_events"].sum() or 0)

    def pct(x: float, y: float) -> str:
        return f"{100 * x / y:.1f}%" if y else "n/a"

    lines = [
        "",
        "===== origin grid =====",
        f"origin            : {result.origin} (split: {split})",
        f"window            : {result.window_start} .. {result.origin} ({result.lookback_days} days)",
        f"eligible articles : {n_art:,} of {result.n_articles_seen:,} seen up to the origin "
        f"({pct(n_art, result.n_articles_seen)})",
        f"grid rows         : {rows:,}  ({masked:,} masked = {pct(masked, rows)}, {unmasked:,} observed)",
        f"events in window  : {events:,}",
        f"empty days        : {pct(empty, unmasked)} of observed cells are 0 recorded events",
    ]
    if n_art:
        dsl = a["days_since_last_sale"]
        lines += [
            f"sold on origin day: {pct(int((dsl == 0).sum()), n_art)} of eligible articles",
            f"days since sale   : median {dsl.median():.0f}, p90 {dsl.quantile(0.9, 'nearest'):.0f}, max {dsl.max()}",
            f"unknown age       : {int(a['unknown_age'].sum()):,} articles ({pct(int(a['unknown_age'].sum()), n_art)}) "
            f"first sold in the first {UNKNOWN_AGE_DAYS} days of the data",
        ]
    lines.append(f"build + checks    : {seconds:.1f} s")
    lines.append("")
    lines.append("checks:")
    for c in checks:
        lines.append(f"  [{'OK' if c['ok'] else 'FAIL'}] {c['name']}: {c['detail']}")
    lines.append("")
    lines.append("RESULT: " + ("all checks passed" if all(c["ok"] for c in checks) else "SOME CHECKS FAILED"))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build and check the D-008/D-009 article-day history grid for one forecast origin. "
        "Prints a report and writes nothing. Exit 0 = all checks passed, 1 = a check failed, 2 = could not run."
    )
    parser.add_argument("--config", type=Path, default=splits.DEFAULT_DATA_CONFIG)
    parser.add_argument(
        "--origin",
        type=date.fromisoformat,
        help="Forecast origin (YYYY-MM-DD), must be a train or validation origin. Default: the last training origin.",
    )
    args = parser.parse_args(argv)

    try:
        config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
        cfg = splits.settings(config)
        _, manifest_path = canonical.output_paths(canonical.settings(config))
        origin = args.origin or splits.origins(cfg, "train")[-1]

        start = time.perf_counter()
        split, counts = load_origin_counts(manifest_path, cfg, origin)  # never allow_test from the CLI
        result = build_origin_grid(counts, origin, cfg["lookback_days"], data_start_of(cfg))
        checks = run_checks(result, counts)
        seconds = time.perf_counter() - start
    except (OriginGridError, splits.SplitLockedError, canonical.CanonicalError, OSError, ValueError) as exc:
        print(f"Could not build the grid: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2

    print(format_report(result, split, checks, seconds))
    return 0 if all(c["ok"] for c in checks) else 1


if __name__ == "__main__":
    sys.exit(main())
