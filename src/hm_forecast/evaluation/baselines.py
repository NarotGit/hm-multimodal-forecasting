"""Stage 6, Step 1: simple distribution baselines, scored on the origin grid with the shared metrics.

Every baseline turns an article's own recent history (the D-009 grid: NaN = before first sale, masked)
into 19 quantiles for each of the next 7 days. Nothing else is used, so the numbers below are what any
model has to beat.

* ``zero``          always 0. The trivial floor: most article-days have no sale.
* ``empirical_7``   the empirical distribution of the article's last 7 observed daily counts.
* ``empirical_28``  the same over the last 28 days.
* ``weekday_28``    for horizon day s, the counts of the same weekday in the last 4 weeks (at most 4 values);
                    if none of them is observed, the ``empirical_28`` quantile is used.

Empirical quantile = inverted CDF: the value at sorted rank ``ceil(level * n) `` (1-based). Integer
percent arithmetic is used so there is no floating point rounding at rank boundaries.

The runner loops over the origins of one split (train or validation; the locked test split is refused
at the loader), builds the history grid and the target with the Stage 5 builders, scores the eligible
articles, and finishes with accounting checks (row counts against the exact planner, closed forms for
the zero forecast, no crossing, calibration monotone).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl
import yaml

from hm_forecast.data import canonical, splits
from hm_forecast.evaluation import metrics as mt
from hm_forecast.features import origin_dataset as ds
from hm_forecast.features import origin_grid as og
from hm_forecast.features import origin_target as ot

CLI_SPLITS = ("train", "validation")  # the locked test split is not reachable from the command line
BASELINES = ("zero", "empirical_7", "empirical_28", "weekday_28")
DEFAULT_OUTPUT_DIR = Path("artifacts") / "baselines"


class BaselineError(Exception):
    """A baseline input is malformed or the evaluation could not be run."""


def _percents(levels: tuple[float, ...]) -> np.ndarray:
    pct = np.array([round(v * 100) for v in levels], dtype=np.int64)
    if np.any(np.abs(pct / 100.0 - np.asarray(levels)) > 1e-9):
        raise BaselineError("levels must be whole percents (0.05, 0.10, ...) for exact ranks")
    return pct


def history_matrix(grid: og.OriginGrid) -> tuple[np.ndarray, list[str]]:
    """(articles, lookback) float matrix, oldest day first (column j is lag ``lookback-1-j``), NaN = masked."""
    n, length = grid.articles.height, grid.lookback_days
    if grid.grid.height != n * length:
        raise BaselineError(f"grid has {grid.grid.height} rows, expected {n} x {length}")
    ids = grid.articles["article_id"].to_list()
    if grid.grid["article_id"].gather_every(length).to_list() != ids:
        raise BaselineError("grid and articles are not in the same article order")
    values = grid.grid["n_events"].cast(pl.Float64).to_numpy().reshape(n, length)
    return values, ids


def rank_quantiles(values: np.ndarray, percents: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Inverted-CDF quantiles of the non-NaN entries of each row. Returns (quantiles (n, K), n_observed (n,)).

    Rows with no observed value get 0 (the caller decides what to do with them).
    """
    n, m = values.shape
    observed = ~np.isnan(values)
    n_obs = observed.sum(axis=1)
    ordered = np.sort(np.where(observed, values, np.inf), axis=1)
    rank = (percents[None, :] * n_obs[:, None] + 99) // 100  # ceil(p * n / 100), 1-based
    idx = np.clip(rank - 1, 0, max(m - 1, 0))
    out = np.take_along_axis(ordered, idx, axis=1) if m else np.zeros((n, percents.size))
    out = np.where(n_obs[:, None] > 0, out, 0.0)
    return out, n_obs


def forecast_zero(hist: np.ndarray, horizon: int, levels: tuple[float, ...]) -> np.ndarray:
    return np.zeros((hist.shape[0], horizon, len(levels)))


def _forecast_empirical(hist: np.ndarray, horizon: int, levels: tuple[float, ...], days: int) -> np.ndarray:
    if days > hist.shape[1]:
        raise BaselineError(f"window of {days} days is longer than the {hist.shape[1]}-day history")
    quant, _ = rank_quantiles(hist[:, hist.shape[1] - days :], _percents(levels))
    return np.repeat(quant[:, None, :], horizon, axis=1)


def forecast_empirical_7(hist, horizon, levels):
    return _forecast_empirical(hist, horizon, levels, 7)


def forecast_empirical_28(hist, horizon, levels):
    return _forecast_empirical(hist, horizon, levels, 28)


def forecast_weekday_28(hist: np.ndarray, horizon: int, levels: tuple[float, ...]) -> np.ndarray:
    """Same-weekday history (lags 7k-s, k=1..4) for horizon step s; falls back to empirical_28."""
    length = hist.shape[1]
    if length < 28 or horizon > 7:
        raise BaselineError("weekday_28 needs a 28-day history and a horizon of at most 7")
    pct = _percents(levels)
    fallback, _ = rank_quantiles(hist, pct)
    out = np.empty((hist.shape[0], horizon, len(levels)))
    for step in range(1, horizon + 1):
        cols = [length - 1 - (7 * k - step) for k in range(1, 5)]  # lag 7k-s -> column length-1-lag
        quant, n_obs = rank_quantiles(hist[:, cols], pct)
        out[:, step - 1, :] = np.where(n_obs[:, None] > 0, quant, fallback)
    return out


FORECASTERS = {
    "zero": forecast_zero,
    "empirical_7": forecast_empirical_7,
    "empirical_28": forecast_empirical_28,
    "weekday_28": forecast_weekday_28,
}


def target_matrix(target: ot.OriginTarget, ids: list[str]) -> np.ndarray:
    h = target.horizon_days
    if target.target.height != len(ids) * h:
        raise BaselineError("target does not have one row per eligible article and horizon step")
    if target.target["article_id"].gather_every(h).to_list() != ids:
        raise BaselineError("target and history grid are not in the same article order")
    return target.target["n_events"].to_numpy().reshape(len(ids), h).astype(np.int64)


# ---------------------------------------------------------------------------------------------
# the run over the origins of one split
# ---------------------------------------------------------------------------------------------


def run_baselines(
    counts: pl.DataFrame,
    cfg: dict,
    origins: list[date],
    names: tuple[str, ...] = BASELINES,
    levels: tuple[float, ...] = mt.QUANTILE_LEVELS,
    progress=None,
) -> dict:
    horizon = cfg["horizon_days"]
    accs = {name: mt.MetricAccumulator(horizon, levels) for name in names}
    rows_eligible = events_eligible = events_outside = events_window = 0
    per_origin = {}
    started = time.perf_counter()
    for i, origin in enumerate(origins, 1):
        grid = og.build_origin_grid(counts, origin, cfg["lookback_days"], og.data_start_of(cfg))
        target = ot.build_origin_target(counts, grid, horizon)
        hist, ids = history_matrix(grid)
        y = target_matrix(target, ids)
        for name in names:
            accs[name].update(y, FORECASTERS[name](hist, horizon, levels))
        rows_eligible += len(ids)
        events_eligible += int(y.sum())
        events_outside += target.events_outside_eligible
        events_window += target.events_in_window
        per_origin[origin] = len(ids)
        if progress:
            progress(i, len(origins), origin, len(ids), (time.perf_counter() - started) / i)
    return {
        "origins": origins,
        "per_origin_eligible": per_origin,
        "rows_eligible": rows_eligible,
        "events_eligible": events_eligible,
        "events_outside_eligible": events_outside,
        "events_in_window": events_window,
        "accumulators": accs,
        "results": {name: acc.result() for name, acc in accs.items()},
        "seconds": time.perf_counter() - started,
    }


def run_checks(run: dict, counts: pl.DataFrame, cfg: dict) -> list[dict]:
    checks: list[dict] = []

    def add(name: str, ok: bool, detail: str) -> None:
        checks.append({"name": name, "ok": bool(ok), "detail": detail})

    horizon, origins, res = cfg["horizon_days"], run["origins"], run["results"]
    planner = ds.eligible_per_origin(counts, origins, cfg["lookback_days"])
    bad = [o for o in origins if planner[o] != run["per_origin_eligible"][o]]
    add("eligible_matches_planner", not bad,
        f"{len(bad)} of {len(origins)} origins where the grid and the exact planner disagree on the eligible articles")
    expected_rows = sum(planner.values()) * horizon
    add("row_count", all(r["n_rows"] == expected_rows for r in res.values()),
        f"{expected_rows:,} scored article-days expected (planner x {horizon}); "
        f"scored {sorted({r['n_rows'] for r in res.values()})}")
    add("events_match_target", all(abs(a.y_sum - run["events_eligible"]) < 1e-6 for a in run["accumulators"].values()),
        f"every baseline scored the same {run['events_eligible']:,} events")
    add("events_accounted", run["events_eligible"] + run["events_outside_eligible"] == run["events_in_window"],
        f"{run['events_eligible']:,} eligible + {run['events_outside_eligible']:,} outside = {run['events_in_window']:,} in the windows")
    add("no_crossing", all(r["crossing_rate"] == 0 for r in res.values()),
        "crossing rate " + ", ".join(f"{n}={r['crossing_rate']:.3g}" for n, r in res.items()))
    add("calibration_monotone", all(all(b >= a - 1e-12 for a, b in zip(r["below_rate"], r["below_rate"][1:])) for r in res.values()),
        "share of targets at or below each quantile rises with the level for every baseline")
    add("bounds", all(0 <= r["coverage_80"] <= r["coverage_90"] <= 1 for r in res.values()),
        "coverage of the 80% interval is not above that of the 90% interval, both inside [0, 1]")
    if "zero" in res:
        z = res["zero"]
        levels = z["levels"]
        want_pin = sum(levels) / len(levels) * z["mean_y"]
        add("zero_closed_form_pinball", abs(z["mean_pinball"] - want_pin) < 1e-9 * max(1.0, want_pin),
            f"mean pinball {z['mean_pinball']:.6f} = mean(level) x mean(y) = {want_pin:.6f}")
        want_wql = 2 * sum(levels) / len(levels)
        add("zero_closed_form_wql", z["wql"] is not None and abs(z["wql"] - want_wql) < 1e-9,
            f"wQL {z['wql']} = 2 x mean(level) = {want_wql:.6f}")
        add("zero_closed_form_mae", abs(z["mae_p50"] - z["mean_y"]) < 1e-9 * max(1.0, z["mean_y"]),
            f"MAE of the zero median {z['mae_p50']:.6f} = mean(y) = {z['mean_y']:.6f}")
    return checks


# ---------------------------------------------------------------------------------------------
# report
# ---------------------------------------------------------------------------------------------


def _f(v, digits=4) -> str:
    return "n/a" if v is None else f"{v:.{digits}f}"


def format_report(run: dict, split: str, checks: list[dict], cfg: dict) -> str:
    res = run["results"]
    origins = run["origins"]
    horizon = cfg["horizon_days"]
    best = min(res, key=lambda n: res[n]["mean_pinball"])
    lines = [f"===== baselines on the {split} split =====",
             f"origins          : {len(origins)} ({origins[0]} .. {origins[-1]})",
             f"scored           : {run['rows_eligible']:,} eligible article-origins x {horizon} days "
             f"= {run['rows_eligible'] * horizon:,} article-days",
             f"target events    : {run['events_eligible']:,} in the eligible set; "
             f"{run['events_outside_eligible']:,} ({100 * run['events_outside_eligible'] / max(1, run['events_in_window']):.1f}%) "
             "came from articles that were not eligible and are not scored",
             f"zero share       : {100 * next(iter(res.values()))['zero_share']:.1f}% of the scored article-days have no recorded event",
             f"run time         : {run['seconds']:.0f} s", "",
             "metrics (lower is better, except coverage which should be near its nominal value):"]
    head = f"  {'baseline':<14}{'mean pinball':>13}{'wQL':>9}{'MAE p50':>9}{'cov 80%':>9}{'cov 90%':>9}"
    lines += [head]
    for name, r in res.items():
        mark = "  <- best" if name == best else ""
        lines.append(f"  {name:<14}{r['mean_pinball']:>13.4f}{_f(r['wql']):>9}{r['mae_p50']:>9.4f}"
                     f"{r['coverage_80']:>9.3f}{r['coverage_90']:>9.3f}{mark}")
    lines += ["", "mean pinball by horizon step (1 = day after the origin):",
              "  " + f"{'baseline':<14}" + "".join(f"{'d' + str(s):>8}" for s in range(1, horizon + 1))]
    for name, r in res.items():
        lines.append("  " + f"{name:<14}" + "".join(f"{v:>8.4f}" for v in r["pinball_by_step"]))
    lines += ["", f"calibration of the best baseline ({best}): share of targets <= quantile (ideal = level)"]
    r = res[best]
    for lv, v in zip(r["levels"], r["below_rate"]):
        lines.append(f"  q{round(lv * 100):02d}  {v:.3f}  (ideal {lv:.2f})")
    lines += ["", "checks:"]
    lines += [f"  [{'OK' if c['ok'] else 'FAIL'}] {c['name']}: {c['detail']}" for c in checks]
    lines += ["", "RESULT: all checks passed" if all(c["ok"] for c in checks) else "RESULT: CHECKS FAILED"]
    return "\n".join(lines)


def save_json(run: dict, split: str, cfg: dict, checks: list[dict], output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"baselines_{split}.json"
    payload = {
        "split": split,
        "split_definition_sha256": splits.definition_sha256(cfg),
        "origins": [str(run["origins"][0]), str(run["origins"][-1]), len(run["origins"])],
        "rows_eligible": run["rows_eligible"],
        "events_eligible": run["events_eligible"],
        "events_outside_eligible": run["events_outside_eligible"],
        "results": run["results"],
        "checks_passed": all(c["ok"] for c in checks),
    }
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(path)
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Score the simple baselines on the train or validation split. The locked test split cannot be "
        "requested here. Exit 0 = all checks passed, 1 = a check failed, 2 = could not run."
    )
    parser.add_argument("--config", type=Path, default=splits.DEFAULT_DATA_CONFIG)
    parser.add_argument("--split", choices=CLI_SPLITS, required=True)
    parser.add_argument("--every", type=int, default=1, help="Use every N-th origin (default 1 = all).")
    parser.add_argument("--save", action="store_true", help="Write the results to artifacts/baselines/baselines_<split>.json.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args(argv)
    try:
        config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
        cfg = splits.settings(config)
        _, counts_manifest_path = canonical.output_paths(canonical.settings(config))
        origins = ds.select_origins(cfg, args.split, args.every)
        counts = splits.read_split_counts(counts_manifest_path, cfg, args.split)  # never allow_test from the CLI

        def progress(i, n, origin, rows, mean_s):
            if i == 1 or i == n or i % max(1, n // 10) == 0:
                print(f"  [{i:>4}/{n}] {origin}  {rows:>7,} articles  {mean_s:.1f} s per origin so far", flush=True)

        run = run_baselines(counts, cfg, origins, progress=progress)
        checks = run_checks(run, counts, cfg)
        print()
        print(format_report(run, args.split, checks, cfg))
        if args.save:
            print(f"\nsaved: {save_json(run, args.split, cfg, checks, args.output_dir)}")
        return 0 if all(c["ok"] for c in checks) else 1
    except (BaselineError, mt.MetricsError, ds.DatasetError, og.OriginGridError, splits.SplitLockedError,
            canonical.CanonicalError, OSError, ValueError) as exc:
        print(f"could not run: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
