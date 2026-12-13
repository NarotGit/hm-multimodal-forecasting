"""Stage 4, Step 3: chronological splits (D-011) as code, with a guard on the test period.

Vocabulary
----------
* **Forecast origin** ``t``: the pretend "today". History is dates ``<= t``.
* **Target window** of an origin: dates ``t+1 .. t+horizon``.
* A split is defined by the dates it *predicts* (target dates). An origin belongs to a split
  only if its **whole** target window lies inside that split's target range, so a training
  target never falls in the validation or test period. Origins whose window would straddle a
  boundary belong to no split (D-011 lists them as the gaps between the ranges).
* Inputs may look back across a boundary (the past only).

What this module provides
-------------------------
1. ``settings`` / ``split_ranges`` / ``origins`` / ``assign_origin``: the split definitions,
   read from the ``splits`` section of ``configs/data.yaml``. Nothing else in the project
   should hard-code these dates.
2. ``filter_visible`` / ``read_split_counts``: the counts a run for a given split may see
   (dates up to that split's last target date). **The final test period is locked**: asking for it
   without ``allow_test=True`` raises ``SplitLockedError``. Training and validation runs never even
   load test-period rows. This makes non-negotiable rule 2 (test untouched until the final
   evaluation) hard to break by accident. It is a safety rail, not a security boundary.
3. A readiness report (CLI): checks the definitions against the verified counts file and writes
   ``splits.manifest.json`` with per-split structure and, for training and validation only,
   descriptive volume figures. For the test period only dates and origins are reported (no demand
   statistics), so nothing here can influence a modelling choice.

Usage:  python -m hm_forecast.data.splits [--verify-only]
Exit codes: 0 = ok, 1 = check or verification failure, 2 = configuration or I/O problem.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import polars as pl

from hm_forecast.config import DEFAULT_DATA_CONFIG, load_yaml
from hm_forecast.data import canonical as cn
from hm_forecast.data import validate as gate

SCHEMA_VERSION = 1
SPLITS = ("train", "validation", "test")
LOCKED_SPLIT = "test"
MANIFEST_FILE = "splits.manifest.json"
REQUIRED_KEYS = (
    "horizon_days", "lookback_days", "origin_step_days",
    "train_first_origin", "validation_target_start", "test_target_start", "target_end",
)
DATE_KEYS = ("train_first_origin", "validation_target_start", "test_target_start", "target_end")
INT_KEYS = ("horizon_days", "lookback_days", "origin_step_days")


class SplitLockedError(Exception):
    """The final test period was requested without explicit permission."""


def _as_date(value, key: str) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    try:
        return date.fromisoformat(str(value))
    except ValueError as exc:
        raise ValueError(f"splits.{key} is not a date (use YYYY-MM-DD): {value!r}") from exc


def settings(config: dict | None) -> dict:
    """Parsed and validated ``splits`` section (no defaults: the dates are a decision, D-011)."""
    section = (config or {}).get("splits")
    if not isinstance(section, dict):
        raise ValueError("the data config has no 'splits' section")
    missing = [k for k in REQUIRED_KEYS if k not in section]
    if missing:
        raise ValueError(f"splits section is missing: {missing}")
    cfg = {k: _as_date(section[k], k) for k in DATE_KEYS}
    for k in INT_KEYS:
        if isinstance(section[k], bool) or not isinstance(section[k], int) or section[k] < 1:
            raise ValueError(f"splits.{k} must be a whole number of at least 1")
        cfg[k] = section[k]
    h = cfg["horizon_days"]
    one = timedelta(days=1)
    first = {"train": cfg["train_first_origin"], "validation": cfg["validation_target_start"] - one, "test": cfg["test_target_start"] - one}
    last_target = {"train": cfg["validation_target_start"] - one, "validation": cfg["test_target_start"] - one, "test": cfg["target_end"]}
    for name in SPLITS:
        if first[name] > last_target[name] - timedelta(days=h):
            raise ValueError(f"split '{name}' has no forecast origin: its target range is shorter than the horizon")
    return cfg


def split_ranges(cfg: dict) -> dict:
    """Per split: target range, origin range and the number of origins."""
    h, step, one = cfg["horizon_days"], cfg["origin_step_days"], timedelta(days=1)
    first_origin = {"train": cfg["train_first_origin"], "validation": cfg["validation_target_start"] - one, "test": cfg["test_target_start"] - one}
    target_end = {"train": cfg["validation_target_start"] - one, "validation": cfg["test_target_start"] - one, "test": cfg["target_end"]}
    out = {}
    for name in SPLITS:
        last_origin = target_end[name] - timedelta(days=h)
        n = (last_origin - first_origin[name]).days // step + 1
        out[name] = {
            "first_origin": first_origin[name],
            "last_origin": first_origin[name] + timedelta(days=(n - 1) * step),
            "n_origins": n,
            "target_start": first_origin[name] + one,
            "target_end": target_end[name],
        }
    return out


def origins(cfg: dict, split: str) -> list[date]:
    r = split_ranges(cfg)[split]
    return [r["first_origin"] + timedelta(days=i * cfg["origin_step_days"]) for i in range(r["n_origins"])]


def target_window(cfg: dict, origin: date) -> tuple[date, date]:
    return origin + timedelta(days=1), origin + timedelta(days=cfg["horizon_days"])


def assign_origin(cfg: dict, origin: date) -> str | None:
    """The split an origin belongs to, or None (it is in a gap, or off the origin grid)."""
    for name, r in split_ranges(cfg).items():
        if r["first_origin"] <= origin <= r["last_origin"] and (origin - r["first_origin"]).days % cfg["origin_step_days"] == 0:
            return name
    return None


def unassigned_origins(cfg: dict) -> list[date]:
    """Daily origins between the first training origin and the last test origin that belong to no split."""
    r = split_ranges(cfg)
    day, end, found = cfg["train_first_origin"], r["test"]["last_origin"], []
    while day <= end:
        if assign_origin(cfg, day) is None:
            found.append(day)
        day += timedelta(days=1)
    return found


# ------------------------------------------------------------------ guarded access
def filter_visible(counts: pl.DataFrame, cfg: dict, split: str, allow_test: bool = False) -> pl.DataFrame:
    """Counts a run for ``split`` may see: dates up to the split's last target date."""
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}; expected one of {SPLITS}")
    if split == LOCKED_SPLIT and not allow_test:
        raise SplitLockedError("the final test period is locked until the final evaluation (D-011); pass allow_test=True only there")
    return counts.filter(pl.col("date") <= split_ranges(cfg)[split]["target_end"])


def read_split_counts(counts_manifest_path: Path, cfg: dict, split: str, allow_test: bool = False) -> pl.DataFrame:
    """Verified counts for a split. The lock is checked before any data is read."""
    if split == LOCKED_SPLIT and not allow_test:
        raise SplitLockedError("the final test period is locked until the final evaluation (D-011); pass allow_test=True only there")
    return filter_visible(cn.read_verified(counts_manifest_path), cfg, split, allow_test)


# ------------------------------------------------------------------------ report
def definition_dict(cfg: dict) -> dict:
    return {k: (v.isoformat() if isinstance(v, date) else v) for k, v in cfg.items()}


def definition_sha256(cfg: dict) -> str:
    return hashlib.sha256(json.dumps(definition_dict(cfg), sort_keys=True).encode("utf-8")).hexdigest()


def run_checks(cfg: dict, counts: pl.DataFrame) -> list[dict]:
    """Checks of the split definitions against each other and against the data."""
    checks = []

    def add(name: str, ok: bool, detail: str) -> None:
        checks.append({"name": name, "ok": bool(ok), "detail": detail})

    ranges = split_ranges(cfg)
    one = timedelta(days=1)
    dmin, dmax = counts["date"].min(), counts["date"].max()
    add("data_range_matches_definition",
        dmin + timedelta(days=cfg["lookback_days"] - 1) == cfg["train_first_origin"] and dmax == cfg["target_end"],
        f"data {dmin} to {dmax}; first origin needs {cfg['lookback_days']} days of history -> {dmin + timedelta(days=cfg['lookback_days'] - 1)} "
        f"(config {cfg['train_first_origin']}); target_end config {cfg['target_end']}")
    n_dates = counts["date"].n_unique()
    add("every_calendar_date_has_records", n_dates == (dmax - dmin).days + 1, f"{n_dates} distinct dates in a span of {(dmax - dmin).days + 1} days")
    add("target_ranges_ordered_and_disjoint",
        ranges["train"]["target_end"] + one == ranges["validation"]["target_start"]
        and ranges["validation"]["target_end"] + one == ranges["test"]["target_start"],
        "train targets end the day before validation starts; validation ends the day before test starts")
    straddle = [(name, o) for name in SPLITS for o in origins(cfg, name)
                if not (ranges[name]["target_start"] <= target_window(cfg, o)[0] and target_window(cfg, o)[1] <= ranges[name]["target_end"])]
    add("no_target_window_crosses_a_boundary", not straddle, f"{len(straddle)} origins whose window leaves their split")
    wrong = [o for name in SPLITS for o in origins(cfg, name) if assign_origin(cfg, o) != name]
    add("origins_map_back_to_their_split", not wrong, f"{len(wrong)} origins assigned to another split")
    for name in ("train", "validation"):
        visible_max = filter_visible(counts, cfg, name)["date"].max()
        add(f"{name}_run_sees_no_later_dates", visible_max <= ranges[name]["target_end"], f"latest visible date {visible_max}")
    try:
        filter_visible(counts, cfg, LOCKED_SPLIT)
        add("test_split_is_locked", False, "the test split was returned without allow_test=True")
    except SplitLockedError:
        add("test_split_is_locked", True, "refused without allow_test=True")
    return checks


def split_stats(cfg: dict, counts: pl.DataFrame) -> dict:
    """Structure for every split; volume figures only for train and validation (test stays unexamined)."""
    out = {}
    for name, r in split_ranges(cfg).items():
        entry = {
            "origins": r["n_origins"],
            "first_origin": r["first_origin"].isoformat(),
            "last_origin": r["last_origin"].isoformat(),
            "target_start": r["target_start"].isoformat(),
            "target_end": r["target_end"].isoformat(),
            "target_days": (r["target_end"] - r["target_start"]).days + 1,
        }
        if name == LOCKED_SPLIT:
            entry["volume_figures"] = "withheld: the test period stays unexamined until the final evaluation (D-011)"
        else:
            window = counts.filter(pl.col("date").is_between(r["target_start"], r["target_end"]))
            events = int(window["n_events"].cast(pl.Int64).sum())
            entry.update(
                events=events, article_days=window.height, active_articles=int(window["article_id"].n_unique()),
                events_per_day=round(events / entry["target_days"], 1),
            )
        out[name] = entry
    return out


def build(config: dict, config_path: Path, cfg: dict, ccfg: dict, output_dir: Path | None) -> dict:
    counts_parquet, counts_manifest_path = cn.output_paths(ccfg, output_dir)
    out_path = (Path(output_dir) if output_dir else cn._resolve(ccfg["output_dir"])) / MANIFEST_FILE
    out_path.unlink(missing_ok=True)  # a stale report must never describe new definitions
    if not counts_manifest_path.is_file():
        raise cn.CanonicalError(f"counts manifest not found: {counts_manifest_path}. Run hm_forecast.data.canonical first")
    counts = cn.read_verified(counts_manifest_path)
    counts_manifest = json.loads(counts_manifest_path.read_text(encoding="utf-8"))
    if counts_manifest.get("trial"):
        raise cn.CanonicalError("the counts file is from a trial run; build the full counts first")
    print(f"counts: {counts.height:,} article-days, {counts['date'].min()} to {counts['date'].max()}")

    checks = run_checks(cfg, counts)
    for c in checks:
        print(f"  {'OK  ' if c['ok'] else 'FAIL'} {c['name']}: {c['detail']}")
    if not all(c["ok"] for c in checks):
        raise cn.CanonicalError("split checks failed; nothing was written")

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "code_revision": gate.code_revision(),
        "inputs": {"counts_file": counts_parquet.name, "counts_sha256": counts_manifest["output"]["sha256"]},
        "definition": definition_dict(cfg),
        "definition_sha256": definition_sha256(cfg),
        "splits": split_stats(cfg, counts),
        "unassigned_origins": [d.isoformat() for d in unassigned_origins(cfg)],
        "checks": checks,
        "note": "Test-period volume figures are deliberately not computed (D-011).",
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cn.write_json_atomic(out_path, manifest)
    return manifest


def verify_output(manifest_path: Path, cfg: dict, counts_manifest_path: Path) -> list[dict]:
    checks = []

    def add(name: str, ok: bool, detail: str) -> None:
        checks.append({"name": name, "ok": bool(ok), "detail": detail})

    if not manifest_path.is_file():
        add("manifest_exists", False, f"missing: {manifest_path}")
        return checks
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    add("definition_unchanged", manifest["definition_sha256"] == definition_sha256(cfg),
        "split dates in the config vs the dates recorded when the report was written")
    if counts_manifest_path.is_file():
        current = json.loads(counts_manifest_path.read_text(encoding="utf-8"))["output"]["sha256"]
        add("built_from_current_counts", manifest["inputs"]["counts_sha256"] == current, "counts hash at report time vs now")
    else:
        add("built_from_current_counts", False, f"counts manifest missing: {counts_manifest_path}")
    add("all_recorded_checks_passed", all(c["ok"] for c in manifest["checks"]), f"{len(manifest['checks'])} checks recorded")
    return checks


def format_report(manifest: dict) -> str:
    lines = ["", "===== splits readiness ====="]
    for name in SPLITS:
        s = manifest["splits"][name]
        head = f"{name:11} origins {s['first_origin']} to {s['last_origin']} ({s['origins']}); targets {s['target_start']} to {s['target_end']} ({s['target_days']} days)"
        lines.append(head)
        if "events" in s:
            lines.append(f"{'':11} {s['events']:,} events, {s['article_days']:,} article-days, {s['active_articles']:,} active articles, {s['events_per_day']:,} events/day")
        else:
            lines.append(f"{'':11} volume figures withheld (test stays unexamined)")
    un = manifest["unassigned_origins"]
    lines.append(f"origins in no split (their window would cross a boundary): {len(un)}" + (f" ({un[0]} to {un[-1]})" if un else ""))
    lines.append("RESULT: SPLITS READY")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check the D-011 split definitions against the verified counts and write splits.manifest.json.")
    parser.add_argument("--config", type=Path, default=DEFAULT_DATA_CONFIG)
    parser.add_argument("--output-dir", type=Path, help="Override canonical.output_dir.")
    parser.add_argument("--verify-only", action="store_true", help="Only re-check an existing report against the current config and counts.")
    args = parser.parse_args(argv)

    try:
        config = load_yaml(args.config)
        ccfg = cn.settings(config)
        cfg = settings(config)
    except (FileNotFoundError, ValueError, KeyError) as exc:
        print(f"Configuration problem: {exc}", file=sys.stderr)
        return 2

    try:
        if args.verify_only:
            out_dir = Path(args.output_dir) if args.output_dir else cn._resolve(ccfg["output_dir"])
            _, counts_manifest_path = cn.output_paths(ccfg, args.output_dir)
            checks = verify_output(out_dir / MANIFEST_FILE, cfg, counts_manifest_path)
            for c in checks:
                print(f"  {'OK  ' if c['ok'] else 'FAIL'} {c['name']}: {c['detail']}")
            ok = all(c["ok"] for c in checks)
            print("RESULT: VERIFIED" if ok else "RESULT: VERIFICATION FAILED")
            return 0 if ok else 1
        manifest = build(config, args.config, cfg, ccfg, args.output_dir)
    except cn.CanonicalError as exc:
        print(f"\nRESULT: NOT WRITTEN - {exc}", file=sys.stderr)
        return 1
    except OSError as exc:
        print(f"I/O problem: {exc}", file=sys.stderr)
        return 2

    print(format_report(manifest))
    return 0


if __name__ == "__main__":
    sys.exit(main())
