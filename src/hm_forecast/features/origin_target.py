"""Stage 5, Step 2: the 7-day TARGET table for ONE forecast origin.

Pairs with ``origin_grid`` (Step 1). For origin ``t`` the history grid holds what the model may
see (days ``t-27..t``); this table holds what it must predict: for every article that is
eligible at ``t`` (D-008) and every horizon step ``1..horizon_days``, the recorded purchase-event
count on date ``t + step`` (D-010).

Rules (D-008, D-009, D-010):
* The article set is exactly the eligible set of the Step 1 grid, so history and target always
  describe the same articles.
* An eligible article has its first sale on or before ``t``, so no target day is "before the first
  sale": a day without a record is 0 recorded events (never "no demand"), nothing is masked.
* Articles that have no sale in ``t-27..t`` are not forecast, even if they sell during the
  target window. Those events are counted and reported, not hidden (``events_outside_eligible``).
* Counts must reach the end of the target window. If they stop earlier, building fails: otherwise
  a truncated file would quietly turn real sales into zeros.

Leakage: this table is the ONLY place that reads dates after the origin, and it reads only
``t+1 .. t+horizon_days``. Dates beyond that never influence it. It is a label table: it must
never be used to build features (the history grid never sees these dates).
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import polars as pl
import yaml

from hm_forecast.data import canonical, splits
from hm_forecast.features.origin_grid import (
    COUNT_COLUMNS,
    OriginGrid,
    OriginGridError,
    build_origin_grid,
    data_start_of,
    load_origin_counts,
)
from hm_forecast.features.origin_grid import run_checks as run_grid_checks

TARGET_COLUMNS = ["article_id", "date", "horizon_step", "n_events"]
TARGET_SCHEMA = {"article_id": pl.String, "date": pl.Date, "horizon_step": pl.Int32, "n_events": pl.Int32}


@dataclass(frozen=True)
class OriginTarget:
    """Result for one origin. ``target`` is long (article x horizon step), sorted by article, date."""

    origin: date
    horizon_days: int
    target_start: date
    target_end: date
    target: pl.DataFrame  # article_id, date, horizon_step (1 = day after origin), n_events (0 = no record)
    events_outside_eligible: int  # events in the target window from articles that are not eligible at the origin
    events_in_window: int  # all events in the target window (eligible or not)


def build_origin_target(counts: pl.DataFrame, grid: OriginGrid, horizon_days: int) -> OriginTarget:
    """Build the target for the eligible articles of ``grid`` from record-cell counts (no zero rows)."""
    if not isinstance(horizon_days, int) or isinstance(horizon_days, bool) or horizon_days < 1:
        raise OriginGridError(f"horizon_days must be a positive integer, got {horizon_days!r}")
    missing = [c for c in COUNT_COLUMNS if c not in counts.columns]
    if missing:
        raise OriginGridError(f"counts is missing columns {missing}; expected {COUNT_COLUMNS}")

    origin = grid.origin
    target_start = origin + timedelta(days=1)
    target_end = origin + timedelta(days=horizon_days)

    last_date = counts["date"].max() if counts.height else None
    if last_date is None or last_date < target_end:
        raise OriginGridError(
            f"counts end on {last_date}, before the end of the target window {target_end}; "
            "building the target would turn missing data into zeros"
        )

    # The only reads of post-origin dates in the project's feature code: exactly t+1 .. t+horizon.
    window = counts.select(COUNT_COLUMNS).filter(
        (pl.col("date") >= target_start) & (pl.col("date") <= target_end)
    )
    if window.height:
        if sum(window.null_count().row(0)) > 0:
            raise OriginGridError("counts contains nulls in article_id, date or n_events")
        if int(window["n_events"].min()) < 1:
            raise OriginGridError(
                "counts contains rows with n_events < 1; the canonical file holds record cells only"
            )

    eligible = grid.articles.select("article_id")
    dates = pl.DataFrame({"date": pl.date_range(target_start, target_end, interval="1d", eager=True)})
    target = (
        eligible.join(dates, how="cross")
        .join(window, on=["article_id", "date"], how="left")
        .with_columns(
            n_events=pl.col("n_events").fill_null(0).cast(pl.Int32),  # D-009: no record after first sale = 0
            horizon_step=(pl.col("date") - pl.lit(origin)).dt.total_days().cast(pl.Int32),
        )
        .select(TARGET_COLUMNS)
        .sort("article_id", "date")
    )

    events_in_window = int(window["n_events"].sum() or 0)
    outside = int(window.join(eligible, on="article_id", how="anti")["n_events"].sum() or 0)
    return OriginTarget(
        origin=origin,
        horizon_days=horizon_days,
        target_start=target_start,
        target_end=target_end,
        target=target,
        events_outside_eligible=outside,
        events_in_window=events_in_window,
    )


def run_checks(grid: OriginGrid, result: OriginTarget, counts: pl.DataFrame) -> list[dict]:
    """Check the target against its rules and, independently, against the raw counts and the grid."""
    checks: list[dict] = []

    def add(name: str, ok: bool, detail: str) -> None:
        checks.append({"name": name, "ok": bool(ok), "detail": detail})

    t, h, origin = result.target, result.horizon_days, result.origin
    ids = grid.articles.select("article_id")
    n_art = ids.height

    add(
        "target_schema",
        list(t.columns) == TARGET_COLUMNS and dict(t.schema) == TARGET_SCHEMA,
        f"{dict(t.schema)}",
    )
    add("target_key_unique", t.select("article_id", "date").unique().height == t.height, "one row per (article_id, date)")

    per_article = t.group_by("article_id").len()
    same_articles = (
        ids.join(per_article.select("article_id"), on="article_id", how="anti").height == 0
        and per_article.select("article_id").join(ids, on="article_id", how="anti").height == 0
    )
    add(
        "target_rows_per_article",
        t.height == n_art * h and same_articles and bool((per_article["len"] == h).all()),
        f"{t.height:,} rows for {n_art:,} grid articles x {h} steps; same article set as the grid: {same_articles}",
    )

    if t.height:
        dmin, dmax = t["date"].min(), t["date"].max()
        add(
            "target_dates",
            dmin == result.target_start and dmax == result.target_end and t["date"].n_unique() == h,
            f"{dmin}..{dmax} (expected {result.target_start}..{result.target_end})",
        )
    else:
        add("target_dates", True, "no eligible articles, target is empty")

    bad_step = t.filter((pl.col("date") - pl.lit(origin)).dt.total_days() != pl.col("horizon_step")).height
    add("horizon_step_consistent", bad_step == 0, f"{bad_step:,} rows where horizon_step != date - origin")

    nulls = int(t["n_events"].null_count())
    smallest = int(t["n_events"].min()) if t.height and not nulls else None
    add("target_values_valid", nulls == 0 and (smallest is None or smallest >= 0), f"{nulls} nulls, smallest {smallest}")

    add(
        "no_overlap_with_history",
        (not t.height or t["date"].min() > grid.origin)
        and (not grid.grid.height or grid.grid["date"].max() == grid.origin),
        f"target starts after the origin {origin}; history grid ends on the origin",
    )

    in_window = counts.filter((pl.col("date") >= result.target_start) & (pl.col("date") <= result.target_end))
    eligible_events = int(in_window.join(ids, on="article_id", how="semi")["n_events"].sum() or 0)
    add(
        "target_conservation",
        int(t["n_events"].sum() or 0) == eligible_events,
        f"target {int(t['n_events'].sum() or 0):,} events vs counts {eligible_events:,} for the same articles and days",
    )
    total = int(in_window["n_events"].sum() or 0)
    add(
        "event_accounting",
        result.events_in_window == total and eligible_events + result.events_outside_eligible == total,
        f"{eligible_events:,} eligible + {result.events_outside_eligible:,} outside = {total:,} events in the window",
    )
    return checks


def format_report(
    grid: OriginGrid, result: OriginTarget, split: str, checks: list[dict], seconds: float
) -> str:
    t = result.target
    n_art = grid.articles.height
    events = int(t["n_events"].sum() or 0)

    def pct(x: float, y: float) -> str:
        return f"{100 * x / y:.1f}%" if y else "n/a"

    zero_cells = int((t["n_events"] == 0).sum() or 0)
    lines = [
        "",
        "===== origin target =====",
        f"origin            : {result.origin} (split: {split})",
        f"history window    : {grid.window_start} .. {result.origin}",
        f"target window     : {result.target_start} .. {result.target_end} ({result.horizon_days} steps)",
        f"eligible articles : {n_art:,}",
        f"target rows       : {t.height:,}",
        f"events (eligible) : {events:,}",
        f"zero targets      : {pct(zero_cells, t.height)} of article-days have 0 recorded events",
    ]
    if n_art:
        week = t.group_by("article_id").agg(week_events=pl.col("n_events").sum())["week_events"]
        lines.append(
            f"all-zero articles : {pct(int((week == 0).sum()), n_art)} of eligible articles have no event in the whole window"
        )
        per_step = t.group_by("horizon_step").agg(pl.col("n_events").sum()).sort("horizon_step")
        lines.append("events per step   : " + ", ".join(f"{int(r[1]):,}" for r in per_step.iter_rows()))
    lines += [
        f"outside eligible  : {result.events_outside_eligible:,} of {result.events_in_window:,} events "
        f"({pct(result.events_outside_eligible, result.events_in_window)}) come from articles with no sale in the "
        "history window (not forecast under D-008)",
        f"build + checks    : {seconds:.1f} s",
        "",
        "checks:",
    ]
    for c in checks:
        lines.append(f"  [{'OK' if c['ok'] else 'FAIL'}] {c['name']}: {c['detail']}")
    lines.append("")
    lines.append("RESULT: " + ("all checks passed" if all(c["ok"] for c in checks) else "SOME CHECKS FAILED"))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build and check the history grid (Step 1) and the 7-day target (Step 2) for one forecast "
        "origin. Prints a report and writes nothing. Exit 0 = all checks passed, 1 = a check failed, "
        "2 = could not run."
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
        grid = build_origin_grid(counts, origin, cfg["lookback_days"], data_start_of(cfg))
        result = build_origin_target(counts, grid, cfg["horizon_days"])
        checks = run_grid_checks(grid, counts) + run_checks(grid, result, counts)
        seconds = time.perf_counter() - start
    except (OriginGridError, splits.SplitLockedError, canonical.CanonicalError, OSError, ValueError) as exc:
        print(f"Could not build the target: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2

    print(format_report(grid, result, split, checks, seconds))
    return 0 if all(c["ok"] for c in checks) else 1


if __name__ == "__main__":
    sys.exit(main())
