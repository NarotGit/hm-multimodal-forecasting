"""Stage 5, Step 3: model INPUT features for ONE forecast origin.

Built from the Step 1 history grid (``origin_grid``), which only contains days ``<= origin``.

History features: one row per eligible article (D-008), from the last ``lookback_days`` days:

* for each window ``w`` in (7, 14, 28): ``sum_w`` (events), ``observed_days_w`` (days on/after the
  first sale), ``mean_w`` (events per observed day) and ``zero_share_w`` (share of observed days with
  0 recorded events). Days before the first sale are masked (D-009): they are not counted as
  zeros, so a new article is not made to look quiet. ``observed_days_w`` tells the model how much of
  the window was really observed;
* ``sum_change_7``: events in the last 7 days minus events in the 7 days before them (lags 7..13).
  For an article that started selling inside that earlier week, the earlier week is only partly
  observed, so the change then also reflects the start of sales;
* ``days_since_last_sale``, ``days_since_first_sale`` and ``unknown_age`` (first sale in the first 28
  days of the data, so ``days_since_first_sale`` is then only a lower bound of the real age).

Calendar features: one row per target day ``origin+1 .. origin+horizon_days`` (the same for every
article): ISO weekday (1 = Monday), day of month, month, ISO week number and
``days_since_data_start`` (a time index; whether to feed it to a model is a modelling decision,
because values in the test period are outside the range seen in training).

Not here: the 7-day target (Step 2), the raw 28-day sequence (it stays in the Step 1 grid for
sequence models), holidays, product metadata, text embeddings, and joining or saving anything.

Leakage: the features are a function of the history grid and of calendar dates only. ``run_checks``
also rebuilds everything from counts with every row after the origin removed and requires the
identical result.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import polars as pl
import yaml

from hm_forecast.data import canonical, splits
from hm_forecast.features.origin_grid import (
    UNKNOWN_AGE_DAYS,
    OriginGrid,
    OriginGridError,
    build_origin_grid,
    data_start_of,
    load_origin_counts,
)
from hm_forecast.features.origin_grid import run_checks as run_grid_checks

WINDOWS = (7, 14, 28)

CALENDAR_SCHEMA = {
    "date": pl.Date,
    "horizon_step": pl.Int32,
    "weekday": pl.Int32,
    "day_of_month": pl.Int32,
    "month": pl.Int32,
    "iso_week": pl.Int32,
    "days_since_data_start": pl.Int32,
}
CALENDAR_COLUMNS = list(CALENDAR_SCHEMA)

FLOAT_TOLERANCE = 1e-9


class OriginFeaturesError(OriginGridError):
    """The grid or the settings cannot produce valid features."""


def history_schema(windows: tuple[int, ...]) -> dict:
    schema: dict = {"article_id": pl.String}
    for w in windows:
        schema[f"sum_{w}"] = pl.Int64
        schema[f"mean_{w}"] = pl.Float64
        schema[f"zero_share_{w}"] = pl.Float64
        schema[f"observed_days_{w}"] = pl.Int32
    schema[f"sum_change_{windows[0]}"] = pl.Int64
    schema["days_since_last_sale"] = pl.Int32
    schema["days_since_first_sale"] = pl.Int32
    schema["unknown_age"] = pl.Boolean
    return schema


def history_columns(windows: tuple[int, ...]) -> list[str]:
    return list(history_schema(windows))


@dataclass(frozen=True)
class OriginFeatures:
    """Result for one origin. ``history``: one row per eligible article. ``calendar``: one row per target day."""

    origin: date
    horizon_days: int
    windows: tuple[int, ...]
    history: pl.DataFrame
    calendar: pl.DataFrame

    @property
    def feature_names(self) -> list[str]:
        return [c for c in self.history.columns if c != "article_id"]


def _check_windows(windows, lookback_days: int) -> tuple[int, ...]:
    try:
        ws = tuple(windows)
    except TypeError:
        raise OriginFeaturesError(f"windows must be a sequence of integers, got {windows!r}") from None
    if not ws or any((not isinstance(w, int)) or isinstance(w, bool) or w < 1 for w in ws):
        raise OriginFeaturesError(f"windows must be positive integers, got {windows!r}")
    if any(b <= a for a, b in zip(ws, ws[1:])):
        raise OriginFeaturesError(f"windows must be strictly increasing, got {ws}")
    if ws[-1] > lookback_days:
        raise OriginFeaturesError(f"longest window {ws[-1]} is longer than the history grid ({lookback_days} days)")
    if 2 * ws[0] > lookback_days:
        raise OriginFeaturesError(
            f"the change feature needs two windows of {ws[0]} days, more than the history grid ({lookback_days} days)"
        )
    return ws


def build_origin_features(grid: OriginGrid, horizon_days: int, windows=WINDOWS) -> OriginFeatures:
    """History and calendar features for the origin of ``grid``."""
    if not isinstance(horizon_days, int) or isinstance(horizon_days, bool) or horizon_days < 1:
        raise OriginFeaturesError(f"horizon_days must be a positive integer, got {horizon_days!r}")
    ws = _check_windows(windows, grid.lookback_days)
    g, a, origin = grid.grid, grid.articles, grid.origin
    if g.height != a.height * grid.lookback_days:
        raise OriginFeaturesError(
            f"history grid is incomplete: {g.height:,} rows for {a.height:,} articles x {grid.lookback_days} days"
        )
    w0 = ws[0]

    aggs = []
    for w in ws:
        in_w = pl.col("lag_days") < w
        seen = in_w & pl.col("n_events").is_not_null()  # D-009: masked days are not observed
        zero = in_w & pl.col("n_events").eq(0).fill_null(False)
        aggs += [
            pl.col("n_events").filter(in_w).sum().cast(pl.Int64).alias(f"sum_{w}"),
            seen.sum().cast(pl.Int32).alias(f"observed_days_{w}"),
            zero.sum().cast(pl.Int32).alias(f"_zero_days_{w}"),
        ]
    prev = (pl.col("lag_days") >= w0) & (pl.col("lag_days") < 2 * w0)
    aggs.append(pl.col("n_events").filter(prev).sum().cast(pl.Int64).alias("_prev_sum"))
    per_article = g.group_by("article_id").agg(aggs)

    base = a.select("article_id", "first_sale_date", "days_since_last_sale", "unknown_age").join(
        per_article, on="article_id", how="left"
    )
    exprs = [pl.col("article_id")]
    for w in ws:
        obs = pl.col(f"observed_days_{w}")
        exprs += [
            pl.col(f"sum_{w}"),
            pl.when(obs > 0).then(pl.col(f"sum_{w}") / obs).otherwise(None).alias(f"mean_{w}"),
            pl.when(obs > 0).then(pl.col(f"_zero_days_{w}") / obs).otherwise(None).alias(f"zero_share_{w}"),
            obs,
        ]
    exprs += [
        (pl.col(f"sum_{w0}") - pl.col("_prev_sum")).alias(f"sum_change_{w0}"),
        pl.col("days_since_last_sale"),
        (pl.lit(origin) - pl.col("first_sale_date")).dt.total_days().alias("days_since_first_sale"),
        pl.col("unknown_age"),
    ]
    schema = history_schema(ws)
    history = (
        base.select(exprs)
        .select([pl.col(c).cast(t) for c, t in schema.items()])
        .sort("article_id")
    )

    dates = pl.date_range(origin + timedelta(days=1), origin + timedelta(days=horizon_days), interval="1d", eager=True)
    calendar = (
        pl.DataFrame({"date": dates})
        .with_columns(
            horizon_step=(pl.col("date") - pl.lit(origin)).dt.total_days(),
            weekday=pl.col("date").dt.weekday(),
            day_of_month=pl.col("date").dt.day(),
            month=pl.col("date").dt.month(),
            iso_week=pl.col("date").dt.week(),
            days_since_data_start=(pl.col("date") - pl.lit(grid.data_start)).dt.total_days(),
        )
        .select([pl.col(c).cast(t) for c, t in CALENDAR_SCHEMA.items()])
    )
    return OriginFeatures(origin=origin, horizon_days=horizon_days, windows=ws, history=history, calendar=calendar)


def _expected_history(counts: pl.DataFrame, grid: OriginGrid, windows: tuple[int, ...]) -> pl.DataFrame:
    """The same features recomputed straight from the raw counts, without the history grid."""
    origin, w0 = grid.origin, windows[0]
    hist = counts.select("article_id", "date", "n_events").filter(pl.col("date") <= origin)
    ids = grid.articles.select("article_id")
    firsts = hist.group_by("article_id").agg(first=pl.col("date").min(), last=pl.col("date").max())
    out = ids.join(firsts, on="article_id", how="left")

    def window_sums(lo: date, hi: date, tag: str) -> pl.DataFrame:
        rows = hist.filter((pl.col("date") >= lo) & (pl.col("date") <= hi))
        return rows.group_by("article_id").agg(
            pl.col("n_events").sum().alias(f"_s_{tag}"), pl.len().alias(f"_rec_{tag}")
        )

    for w in windows:
        lo = origin - timedelta(days=w - 1)
        out = out.join(window_sums(lo, origin, str(w)), on="article_id", how="left")
        start = pl.max_horizontal(pl.lit(lo), pl.col("first"))
        out = out.with_columns(
            pl.col(f"_s_{w}").fill_null(0).alias(f"sum_{w}"),
            ((pl.lit(origin) - start).dt.total_days() + 1).alias(f"observed_days_{w}"),
        ).with_columns(
            (pl.col(f"sum_{w}") / pl.col(f"observed_days_{w}")).alias(f"mean_{w}"),
            ((pl.col(f"observed_days_{w}") - pl.col(f"_rec_{w}").fill_null(0)) / pl.col(f"observed_days_{w}")).alias(
                f"zero_share_{w}"
            ),
        )
    prev = window_sums(origin - timedelta(days=2 * w0 - 1), origin - timedelta(days=w0), "prev")
    out = out.join(prev, on="article_id", how="left").with_columns(
        (pl.col(f"sum_{w0}") - pl.col("_s_prev").fill_null(0)).alias(f"sum_change_{w0}"),
        (pl.lit(origin) - pl.col("last")).dt.total_days().alias("days_since_last_sale"),
        (pl.lit(origin) - pl.col("first")).dt.total_days().alias("days_since_first_sale"),
        (pl.col("first") < pl.lit(grid.data_start + timedelta(days=UNKNOWN_AGE_DAYS))).alias("unknown_age"),
    )
    return out.select(history_columns(windows)).sort("article_id")


def _bad_cells(got: pl.DataFrame, expected: pl.DataFrame, columns: list[str]) -> dict[str, int]:
    joined = got.join(expected, on="article_id", how="inner", suffix="__exp")
    bad = {}
    for c in columns:
        a, b = pl.col(c), pl.col(f"{c}__exp")
        if got.schema[c] in (pl.Float32, pl.Float64):
            differs = ((a - b).abs() > FLOAT_TOLERANCE) | (a.is_null() != b.is_null())
        else:
            differs = (a != b) | (a.is_null() != b.is_null())
        n = joined.filter(differs.fill_null(True)).height
        if n:
            bad[c] = n
    return bad


def run_checks(grid: OriginGrid, result: OriginFeatures, counts: pl.DataFrame) -> list[dict]:
    """Check the features against their rules and, independently, against the raw counts.

    Each check is ``{"name", "ok", "detail"}``. ``counts`` is the table the grid was built from.
    """
    checks: list[dict] = []

    def add(name: str, ok: bool, detail: str) -> None:
        checks.append({"name": name, "ok": bool(ok), "detail": detail})

    h, cal, ws, origin = result.history, result.calendar, result.windows, result.origin
    schema = history_schema(ws)
    add(
        "features_schema",
        list(h.columns) == list(schema) and dict(h.schema) == schema,
        f"{len(h.columns) - 1} history features: {', '.join(c for c in h.columns if c != 'article_id')}",
    )
    add(
        "features_articles_match_grid",
        h["article_id"].to_list() == grid.articles["article_id"].to_list(),
        f"{h.height:,} feature rows vs {grid.articles.height:,} eligible articles (same ids, same order)",
    )

    float_cols = [c for c, t in h.schema.items() if t in (pl.Float32, pl.Float64)]
    nulls = sum(int(h[c].null_count()) for c in h.columns)
    nonfinite = sum(int((~h[c].is_finite()).sum() or 0) for c in float_cols if h[c].null_count() == 0)
    add("features_no_nulls", nulls == 0 and nonfinite == 0, f"{nulls} nulls, {nonfinite} NaN/inf values")

    lookback = grid.lookback_days
    bad_range = 0
    if h.height and nulls == 0:
        conds = []
        for w in ws:
            conds += [
                pl.col(f"sum_{w}") < 0,
                pl.col(f"mean_{w}") < 0,
                (pl.col(f"zero_share_{w}") < 0) | (pl.col(f"zero_share_{w}") > 1),
                (pl.col(f"observed_days_{w}") < 1) | (pl.col(f"observed_days_{w}") > w),
            ]
        conds += [
            (pl.col("days_since_last_sale") < 0) | (pl.col("days_since_last_sale") > lookback - 1),
            pl.col("days_since_first_sale") < pl.col("days_since_last_sale"),
        ]
        bad_range = h.filter(pl.any_horizontal(conds)).height
    add("features_value_ranges", bad_range == 0, f"{bad_range:,} articles with a value outside its allowed range")

    bad_nested = 0
    if h.height and nulls == 0:
        conds = []
        for a, b in zip(ws, ws[1:]):
            conds += [pl.col(f"sum_{a}") > pl.col(f"sum_{b}"), pl.col(f"observed_days_{a}") > pl.col(f"observed_days_{b}")]
        bad_nested = h.filter(pl.any_horizontal(conds)).height if conds else 0
    add("features_windows_nested", bad_nested == 0, f"{bad_nested:,} articles where a shorter window exceeds a longer one")

    expected = _expected_history(counts, grid, ws)
    bad = _bad_cells(h, expected, [c for c in h.columns if c != "article_id"]) if h.height else {}
    same_rows = h.height == expected.height
    add(
        "features_match_recomputation",
        same_rows and not bad,
        "every feature equals an independent recomputation from the raw counts"
        if same_rows and not bad
        else f"rows {h.height:,} vs {expected.height:,}; cells that differ per feature: {bad}",
    )

    trunc = counts.filter(pl.col("date") <= origin)
    rebuilt = build_origin_features(
        build_origin_grid(trunc, origin, grid.lookback_days, grid.data_start), result.horizon_days, ws
    )
    add(
        "features_no_future_dependence",
        rebuilt.history.equals(h) and rebuilt.calendar.equals(cal),
        f"identical when all {counts.filter(pl.col('date') > origin).height:,} count rows after the origin are removed",
    )

    add(
        "calendar_schema",
        list(cal.columns) == CALENDAR_COLUMNS and dict(cal.schema) == CALENDAR_SCHEMA,
        f"{dict(cal.schema)}",
    )
    expected_cal = []
    for step in range(1, result.horizon_days + 1):
        d = origin + timedelta(days=step)
        expected_cal.append((d, step, d.isoweekday(), d.day, d.month, d.isocalendar()[1], (d - grid.data_start).days))
    add(
        "calendar_values",
        cal.rows() == expected_cal,
        f"{cal.height} rows for {origin + timedelta(days=1)}..{origin + timedelta(days=result.horizon_days)}, "
        "equal to plain-Python calendar arithmetic",
    )
    return checks


def format_report(
    grid: OriginGrid, result: OriginFeatures, split: str, checks: list[dict], seconds: float
) -> str:
    h, cal = result.history, result.calendar
    n_art = h.height
    lines = [
        "",
        "===== origin features =====",
        f"origin            : {result.origin} (split: {split})",
        f"history window    : {grid.window_start} .. {result.origin} ({grid.lookback_days} days)",
        f"eligible articles : {n_art:,}",
        f"windows           : {', '.join(str(w) for w in result.windows)} days; horizon {result.horizon_days} steps",
        f"history features  : {len(result.feature_names)} per article",
    ]
    if n_art:
        lines += ["", f"  {'feature':<24}{'mean':>12}{'median':>12}{'p90':>12}{'max':>12}"]
        for c in result.feature_names:
            if c == "unknown_age":
                continue
            s = h[c]
            lines.append(
                f"  {c:<24}{s.mean():>12.3f}{s.median():>12.3f}{s.quantile(0.9, 'nearest'):>12.3f}{s.max():>12.3f}"
            )
        lines.append(f"  unknown_age = true  : {int(h['unknown_age'].sum()):,} articles ({100 * h['unknown_age'].mean():.1f}%)")
        w0 = result.windows[0]
        quiet = int((h[f"sum_{w0}"] == 0).sum())
        lines.append(f"  no event in the last {w0} days: {quiet:,} articles ({100 * quiet / n_art:.1f}%)")
    lines += ["", "calendar features (same for every article):"]
    for r in cal.iter_rows(named=True):
        lines.append(
            f"  step {r['horizon_step']}  {r['date']}  weekday {r['weekday']}  day {r['day_of_month']:>2}  "
            f"month {r['month']:>2}  iso week {r['iso_week']:>2}  data day {r['days_since_data_start']}"
        )
    lines += ["", f"build + checks    : {seconds:.1f} s", "", "checks:"]
    for c in checks:
        lines.append(f"  [{'OK' if c['ok'] else 'FAIL'}] {c['name']}: {c['detail']}")
    lines.append("")
    lines.append("RESULT: " + ("all checks passed" if all(c["ok"] for c in checks) else "SOME CHECKS FAILED"))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build and check the history grid (Step 1) and the model input features (Step 3) for one "
        "forecast origin. Prints a report and writes nothing. Exit 0 = all checks passed, 1 = a check failed, "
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
        result = build_origin_features(grid, cfg["horizon_days"])
        checks = run_grid_checks(grid, counts) + run_checks(grid, result, counts)
        seconds = time.perf_counter() - start
    except (OriginGridError, splits.SplitLockedError, canonical.CanonicalError, OSError, ValueError) as exc:
        print(f"Could not build the features: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2

    print(format_report(grid, result, split, checks, seconds))
    return 0 if all(c["ok"] for c in checks) else 1


if __name__ == "__main__":
    sys.exit(main())
