"""Stage 5, Step 4: assemble the per-origin tables into a dataset on disk (with a dry-run planner).

Steps 1 to 3 build, for ONE forecast origin ``t``, the history grid, the 7-day target and the input
features. This step loops that over many origins of one split and stores the result.

One Parquet file per origin (``origin_YYYY-MM-DD.parquet``), one row per article that is eligible at
that origin (D-008), with these columns:

    origin, article_id, <16 history features>, target_1 .. target_7

``target_k`` is the recorded event count on ``origin + k`` (D-010; 0 = no recorded event, D-009). The
calendar features depend only on the origin date, so they are stored once in ``calendar.parquet``
(origin, date, horizon_step, weekday, ...), not repeated per article. ``manifest.json`` is written
LAST: it lists every file with its row count and SHA-256, and records the split definition, the
settings and the identity of the counts file it was built from. A run that stops early leaves no
manifest, so it can never be mistaken for a finished dataset.

Dry run (the default from the command line) writes nothing permanent. It computes the exact number
of rows for every origin from the counts alone, builds a handful of sample origins in a temporary
folder, and from them estimates disk space, memory and time for the whole split and for thinned-out
origin sets (every 2nd, 7th, 14th origin ...), so the choice of origins is made on real numbers.

Leakage and the lock:
* Every origin is built by the Step 1 to 3 functions, which only see ``date <= origin`` for features
  and ``origin+1 .. origin+7`` for targets. Full independent checks (Steps 1 to 3, 31 checks) run on
  a sample of origins; a failing check stops the run before any manifest exists.
* The final test split is locked: the command line only accepts ``train`` and ``validation``,
  ``build_dataset`` refuses ``test`` unless ``allow_test=True``, and the counts come through
  ``splits.read_split_counts``, which checks the lock before reading anything.
* The number of rows of every built origin must equal the independently computed eligible-article
  count; any difference stops the run.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import sys
import tempfile
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import polars as pl
import yaml

from hm_forecast.data import canonical, splits
from hm_forecast.features import origin_features as of
from hm_forecast.features import origin_grid as og
from hm_forecast.features import origin_target as ot

SCHEMA_VERSION = 1
MANIFEST_FILE = "manifest.json"
CALENDAR_FILE = "calendar.parquet"
ORIGIN_FILE_GLOB = "origin_*.parquet"
CLI_SPLITS = ("train", "validation")  # the locked test split is not reachable from the command line
OPTION_EVERY = (1, 2, 7, 14)  # origin thinning shown in the dry-run table


class DatasetError(Exception):
    """The dataset could not be planned, built or verified; nothing was published."""


# ---------------------------------------------------------------------------------------------
# schemas and small helpers
# ---------------------------------------------------------------------------------------------


def dataset_schema(windows: tuple[int, ...], horizon_days: int) -> dict:
    schema: dict = {"origin": pl.Date}
    schema.update(of.history_schema(tuple(windows)))
    for step in range(1, horizon_days + 1):
        schema[f"target_{step}"] = pl.Int32
    return schema


def calendar_schema() -> dict:
    return {"origin": pl.Date, **of.CALENDAR_SCHEMA}


def origin_file_name(origin: date) -> str:
    return f"origin_{origin.isoformat()}.parquet"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path, chunk: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        while block := f.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def default_output_dir(config: dict, split: str) -> Path:
    return canonical._resolve(canonical.settings(config)["output_dir"]) / "origin_dataset" / split


def select_origins(cfg: dict, split: str, every: int = 1) -> list[date]:
    """The split's forecast origins, thinned to every ``every``-th one starting from the first."""
    if split not in splits.SPLITS:
        raise DatasetError(f"unknown split {split!r}; expected one of {splits.SPLITS}")
    if not isinstance(every, int) or isinstance(every, bool) or every < 1:
        raise DatasetError(f"every must be a positive integer, got {every!r}")
    return splits.origins(cfg, split)[::every]


def sample_origins(origins: list[date], k: int) -> list[date]:
    """``k`` origins spread evenly over the list, always including the first and the last (k >= 2)."""
    n = len(origins)
    if n == 0 or k < 1:
        return []
    if k >= n:
        return list(origins)
    if k == 1:
        return [origins[0]]
    idx = sorted({round(i * (n - 1) / (k - 1)) for i in range(k)})
    return [origins[i] for i in idx]


# ---------------------------------------------------------------------------------------------
# exact row counts without building anything
# ---------------------------------------------------------------------------------------------


def eligible_per_origin(counts: pl.DataFrame, origins: list[date], lookback_days: int) -> dict[date, int]:
    """Number of eligible articles (D-008: a sale in ``t-lookback+1 .. t``) at each origin.

    Computed from the sale dates alone: a sale on day ``s`` makes its article eligible for origins
    ``s .. s+lookback-1``. Neighbouring intervals of one article are merged, so each article is
    counted once per origin. Independent of the history grid, which makes it a second opinion on the
    number of rows that every built origin must have.
    """
    if not origins:
        return {}
    wanted = sorted({o.toordinal() for o in origins})
    if counts.height == 0:
        return {date.fromordinal(t): 0 for t in wanted}

    gap = (pl.col("date") - pl.col("date").shift(1).over("article_id")).dt.total_days()
    sales = (
        counts.select("article_id", "date")
        .sort("article_id", "date")
        .with_columns(new=(gap.is_null() | (gap > lookback_days)).cast(pl.Int32))
        .with_columns(grp=pl.col("new").cum_sum().over("article_id"))
    )
    intervals = sales.group_by("article_id", "grp").agg(
        start=pl.col("date").min(), last=pl.col("date").max()
    )
    delta: dict[int, int] = {}
    for start, last in zip(intervals["start"].to_list(), intervals["last"].to_list()):
        delta[start.toordinal()] = delta.get(start.toordinal(), 0) + 1
        end_exclusive = last.toordinal() + lookback_days
        delta[end_exclusive] = delta.get(end_exclusive, 0) - 1
    events = sorted(delta.items())

    result: dict[date, int] = {}
    running, i = 0, 0
    for t in wanted:
        while i < len(events) and events[i][0] <= t:
            running += events[i][1]
            i += 1
        result[date.fromordinal(t)] = running
    return result


# ---------------------------------------------------------------------------------------------
# one origin: assemble and write
# ---------------------------------------------------------------------------------------------


def combine(feats: of.OriginFeatures, target: ot.OriginTarget) -> pl.DataFrame:
    """One row per eligible article: origin, article_id, features, target_1 .. target_h."""
    if feats.origin != target.origin or feats.horizon_days != target.horizon_days:
        raise DatasetError(
            f"features (origin {feats.origin}, horizon {feats.horizon_days}) and target "
            f"(origin {target.origin}, horizon {target.horizon_days}) do not belong together"
        )
    h = target.horizon_days
    wide = target.target.group_by("article_id").agg(
        [pl.col("n_events").filter(pl.col("horizon_step") == s).first().alias(f"target_{s}") for s in range(1, h + 1)]
    )
    out = feats.history.join(wide, on="article_id", how="inner")
    if out.height != feats.history.height or wide.height != feats.history.height:
        raise DatasetError(
            f"features ({feats.history.height:,} articles) and target ({wide.height:,} articles) "
            f"do not cover the same articles"
        )
    schema = dataset_schema(feats.windows, h)
    return (
        out.with_columns(pl.lit(feats.origin).alias("origin"))
        .select([pl.col(c).cast(t) for c, t in schema.items()])
        .sort("article_id")
    )


def _parts(counts: pl.DataFrame, cfg: dict, origin: date, windows: tuple[int, ...]):
    grid = og.build_origin_grid(counts, origin, cfg["lookback_days"], og.data_start_of(cfg))
    feats = of.build_origin_features(grid, cfg["horizon_days"], windows)
    target = ot.build_origin_target(counts, grid, cfg["horizon_days"])
    return grid, feats, target


def _all_checks(grid, feats, target, counts) -> list[dict]:
    return og.run_checks(grid, counts) + ot.run_checks(grid, target, counts) + of.run_checks(grid, feats, counts)


def _parquet_bytes(frame: pl.DataFrame) -> bytes:
    buffer = io.BytesIO()
    frame.write_parquet(buffer, compression="zstd")
    return buffer.getvalue()


def write_parquet_verified(frame: pl.DataFrame, path: Path) -> dict:
    """Write via a temporary file, re-read the bytes and require an identical frame, then rename."""
    path = Path(path)
    data = _parquet_bytes(frame)
    if not pl.read_parquet(io.BytesIO(data)).equals(frame):
        raise DatasetError(f"{path.name}: the frame read back from the written bytes differs from the original")
    tmp = path.with_name(path.name + ".tmp")
    try:
        tmp.write_bytes(data)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()
    return {"rows": frame.height, "bytes": len(data), "sha256": sha256_bytes(data)}


def _target_events(frame: pl.DataFrame, horizon_days: int) -> int:
    return sum(int(frame[f"target_{s}"].sum() or 0) for s in range(1, horizon_days + 1))


# ---------------------------------------------------------------------------------------------
# building the dataset
# ---------------------------------------------------------------------------------------------


def _write_json_atomic(path: Path, payload: dict) -> None:
    tmp = path.with_name(path.name + ".tmp")
    try:
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def _dataset_files(out: Path) -> list[Path]:
    return sorted(out.glob(ORIGIN_FILE_GLOB)) + [p for p in (out / CALENDAR_FILE, out / MANIFEST_FILE) if p.exists()]


def build_dataset(
    counts: pl.DataFrame,
    cfg: dict,
    split: str,
    origins: list[date],
    output_dir: Path,
    counts_manifest_path: Path,
    every: int = 1,
    check_origins=(),
    windows: tuple[int, ...] = of.WINDOWS,
    overwrite: bool = False,
    allow_test: bool = False,
    progress=None,
) -> dict:
    """Build, verify while writing, and publish the dataset of ``origins``. Returns the manifest."""
    if split not in splits.SPLITS:
        raise DatasetError(f"unknown split {split!r}; expected one of {splits.SPLITS}")
    if split == splits.LOCKED_SPLIT and not allow_test:
        raise splits.SplitLockedError(
            "the final test period is locked until the final evaluation (D-011); pass allow_test=True only there"
        )
    if not origins:
        raise DatasetError("no origins to build")
    for o in origins:
        if splits.assign_origin(cfg, o) != split:
            raise DatasetError(f"{o} is not a forecast origin of the {split} split")
    windows = tuple(windows)
    horizon = cfg["horizon_days"]

    out = Path(output_dir)
    existing = _dataset_files(out) if out.exists() else []
    if existing and not overwrite:
        raise DatasetError(
            f"{out} already contains dataset files ({len(existing)} of them); pass overwrite=True / --overwrite "
            "to replace them"
        )
    out.mkdir(parents=True, exist_ok=True)
    for p in existing:  # only our own files; the manifest goes first so an interrupted run is never "complete"
        p.unlink()
    for p in out.glob("*.tmp"):
        if p.name.startswith(("origin_", CALENDAR_FILE, MANIFEST_FILE)):
            p.unlink()

    expected_rows = eligible_per_origin(counts, origins, cfg["lookback_days"])
    check_set = set(check_origins)
    entries, calendars = [], []
    n_checks = 0
    started = time.perf_counter()
    for i, origin in enumerate(origins, 1):
        t0 = time.perf_counter()
        grid, feats, target = _parts(counts, cfg, origin, windows)
        frame = combine(feats, target)
        if frame.height != expected_rows[origin]:
            raise DatasetError(
                f"origin {origin}: built {frame.height:,} rows but the independent eligible-article count is "
                f"{expected_rows[origin]:,}"
            )
        if origin in check_set:
            checks = _all_checks(grid, feats, target, counts)
            n_checks = len(checks)
            bad = [c["name"] for c in checks if not c["ok"]]
            if bad:
                raise DatasetError(f"origin {origin}: checks failed: {', '.join(bad)}")
        info = write_parquet_verified(frame, out / origin_file_name(origin))
        entries.append(
            {
                "origin": origin.isoformat(),
                "file": origin_file_name(origin),
                "rows": info["rows"],
                "bytes": info["bytes"],
                "sha256": info["sha256"],
                "target_events": _target_events(frame, horizon),
            }
        )
        calendars.append(feats.calendar.with_columns(pl.lit(origin).alias("origin")).select(list(calendar_schema())))
        if progress:
            progress(i, len(origins), origin, frame.height, (time.perf_counter() - started) / i)

    calendar = pl.concat(calendars)
    cal_info = write_parquet_verified(calendar, out / CALENDAR_FILE)
    schema = dataset_schema(windows, horizon)
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "split": split,
        "every": every,
        "origins": [o.isoformat() for o in origins],
        "horizon_days": horizon,
        "lookback_days": cfg["lookback_days"],
        "windows": list(windows),
        "split_definition_sha256": splits.definition_sha256(cfg),
        "source_counts_manifest": Path(counts_manifest_path).name,
        "source_counts_manifest_sha256": sha256_file(Path(counts_manifest_path)),
        "columns": list(schema),
        "feature_names": [c for c in schema if c not in ("origin", "article_id") and not c.startswith("target_")],
        "target_names": [f"target_{s}" for s in range(1, horizon + 1)],
        "files": entries,
        "calendar": {"file": CALENDAR_FILE, **cal_info},
        "totals": {
            "origins": len(entries),
            "rows": sum(e["rows"] for e in entries),
            "bytes": sum(e["bytes"] for e in entries) + cal_info["bytes"],
            "target_events": sum(e["target_events"] for e in entries),
        },
        "sample_checks": {"origins": sorted(o.isoformat() for o in check_set), "checks_each": n_checks, "all_ok": True},
        "build_seconds": round(time.perf_counter() - started, 1),
    }
    _write_json_atomic(out / MANIFEST_FILE, manifest)  # last: its existence means "complete"
    return manifest


# ---------------------------------------------------------------------------------------------
# verifying and reading
# ---------------------------------------------------------------------------------------------

REQUIRED_MANIFEST_KEYS = (
    "schema_version", "split", "every", "origins", "horizon_days", "lookback_days", "windows",
    "split_definition_sha256", "source_counts_manifest_sha256", "files", "calendar", "totals",
)


def verify_output(manifest_path: Path, cfg: dict, counts_manifest_path: Path) -> list[dict]:
    """Re-check a written dataset against its manifest, the current split config and the current counts."""
    checks: list[dict] = []

    def add(name: str, ok: bool, detail: str) -> None:
        checks.append({"name": name, "ok": bool(ok), "detail": detail})

    manifest_path = Path(manifest_path)
    folder = manifest_path.parent
    try:
        m = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        add("manifest_readable", False, f"{manifest_path}: {type(exc).__name__}: {exc}")
        return checks
    missing = [k for k in REQUIRED_MANIFEST_KEYS if k not in m]
    add(
        "manifest_readable",
        not missing and m.get("schema_version") == SCHEMA_VERSION,
        f"schema_version {m.get('schema_version')}, missing keys {missing}",
    )
    if missing:
        return checks

    windows = tuple(m["windows"])
    horizon = m["horizon_days"]
    add(
        "split_definition_matches",
        m["split_definition_sha256"] == splits.definition_sha256(cfg)
        and m["horizon_days"] == cfg["horizon_days"]
        and m["lookback_days"] == cfg["lookback_days"],
        "the split dates and settings in the config are the ones the dataset was built with",
    )
    try:
        counts_sha = sha256_file(Path(counts_manifest_path))
    except OSError as exc:
        counts_sha = f"unreadable ({type(exc).__name__})"
    add(
        "source_counts_match",
        m["source_counts_manifest_sha256"] == counts_sha,
        "the counts manifest is the one the dataset was built from",
    )
    try:
        expected_origins = [o.isoformat() for o in select_origins(cfg, m["split"], m["every"])]
    except DatasetError as exc:
        expected_origins = []
        add("origins_match_config", False, str(exc))
    else:
        add(
            "origins_match_config",
            m["origins"] == expected_origins,
            f"{len(m['origins'])} origins vs {len(expected_origins)} expected for split {m['split']}, every {m['every']}",
        )
    add(
        "files_listed_for_all_origins",
        [f["origin"] for f in m["files"]] == m["origins"],
        f"{len(m['files'])} file entries for {len(m['origins'])} origins",
    )

    schema = dataset_schema(windows, horizon)
    problems = {"missing": 0, "sha256": 0, "rows": 0, "schema": 0, "content": 0, "events": 0}
    total_rows = total_bytes = total_events = 0
    for entry in m["files"]:
        path = folder / entry["file"]
        try:
            data = path.read_bytes()
        except OSError:
            problems["missing"] += 1
            continue
        total_bytes += len(data)
        if sha256_bytes(data) != entry["sha256"] or len(data) != entry["bytes"]:
            problems["sha256"] += 1
            continue
        try:
            frame = pl.read_parquet(io.BytesIO(data))
        except Exception:  # noqa: BLE001 - any unreadable Parquet is a verification failure
            problems["schema"] += 1
            continue
        if dict(frame.schema) != schema:
            problems["schema"] += 1
            continue
        total_rows += frame.height
        if frame.height != entry["rows"]:
            problems["rows"] += 1
        origin = date.fromisoformat(entry["origin"])
        feature_cols = [c for c in schema if c not in ("origin",)]
        float_cols = [c for c, t in schema.items() if t == pl.Float64]
        bad_content = (
            frame["origin"].n_unique() > 1
            or (frame.height > 0 and frame["origin"][0] != origin)
            or frame["article_id"].n_unique() != frame.height
            or sum(int(frame[c].null_count()) for c in feature_cols) > 0
            or any(int((~frame[c].is_finite()).sum() or 0) > 0 for c in float_cols)
            or any((frame[f"target_{s}"] < 0).any() for s in range(1, horizon + 1))
        )
        if bad_content:
            problems["content"] += 1
        events = _target_events(frame, horizon)
        total_events += events
        if events != entry["target_events"]:
            problems["events"] += 1
    add("files_present", problems["missing"] == 0, f"{problems['missing']} listed files missing")
    add("files_sha256", problems["sha256"] == 0, f"{problems['sha256']} files whose size or SHA-256 differs from the manifest")
    add("files_schema", problems["schema"] == 0, f"{problems['schema']} files unreadable or with a different schema")
    add("files_rows", problems["rows"] == 0, f"{problems['rows']} files whose row count differs from the manifest")
    add(
        "files_content",
        problems["content"] == 0,
        f"{problems['content']} files with a wrong origin column, duplicate articles, nulls, NaN or negative targets",
    )
    add("files_target_events", problems["events"] == 0, f"{problems['events']} files whose target event total differs from the manifest")

    cal = m["calendar"]
    cal_ok, cal_detail = False, "calendar file missing or unreadable"
    try:
        data = (folder / cal["file"]).read_bytes()
        total_bytes += len(data)
        frame = pl.read_parquet(io.BytesIO(data))
        origins = [date.fromisoformat(o) for o in m["origins"]]
        data_start = og.data_start_of(cfg)
        expected = []
        for o in origins:
            for step in range(1, horizon + 1):
                d = o + timedelta(days=step)
                expected.append((o, d, step, d.isoweekday(), d.day, d.month, d.isocalendar()[1], (d - data_start).days))
        cal_ok = (
            sha256_bytes(data) == cal["sha256"]
            and frame.height == cal["rows"]
            and dict(frame.schema) == calendar_schema()
            and frame.rows() == expected
        )
        cal_detail = f"{frame.height:,} rows; SHA-256, schema and values equal plain-Python calendar arithmetic"
    except (OSError, ValueError, KeyError, TypeError):
        pass
    add("calendar_file", cal_ok, cal_detail)

    totals = m["totals"]
    add(
        "totals_match",
        total_rows == totals["rows"]
        and total_events == totals["target_events"]
        and len(m["files"]) == totals["origins"]
        and total_bytes == totals["bytes"],
        f"{total_rows:,} rows, {total_events:,} target events, {total_bytes:,} bytes counted from the files",
    )
    listed = {e["file"] for e in m["files"]}
    stray = sorted(p.name for p in folder.glob(ORIGIN_FILE_GLOB) if p.name not in listed)
    add("no_unlisted_files", not stray, f"unlisted origin files: {stray[:5]}" if stray else "no unlisted origin files")
    return checks


def read_origin_verified(manifest_path: Path, origin: date) -> pl.DataFrame:
    """Load one origin's table after checking its size, SHA-256 and row count against the manifest."""
    manifest_path = Path(manifest_path)
    m = json.loads(manifest_path.read_text(encoding="utf-8"))
    entry = next((f for f in m["files"] if f["origin"] == origin.isoformat()), None)
    if entry is None:
        raise DatasetError(f"{origin} is not in the dataset described by {manifest_path}")
    data = (manifest_path.parent / entry["file"]).read_bytes()
    if len(data) != entry["bytes"] or sha256_bytes(data) != entry["sha256"]:
        raise DatasetError(f"{entry['file']} does not match the manifest (size or SHA-256)")
    frame = pl.read_parquet(io.BytesIO(data))
    if frame.height != entry["rows"]:
        raise DatasetError(f"{entry['file']} has {frame.height:,} rows, the manifest says {entry['rows']:,}")
    return frame


# ---------------------------------------------------------------------------------------------
# dry run
# ---------------------------------------------------------------------------------------------


def make_plan(
    counts: pl.DataFrame,
    cfg: dict,
    split: str,
    every: int = 1,
    sample_k: int = 5,
    windows: tuple[int, ...] = of.WINDOWS,
    run_checks: bool = True,
) -> dict:
    """Exact row counts for every origin plus a timed, sized sample build in a temporary folder."""
    windows = tuple(windows)
    all_origins = select_origins(cfg, split, 1)
    selected = select_origins(cfg, split, every)
    eligible = eligible_per_origin(counts, all_origins, cfg["lookback_days"])
    sample = []
    with tempfile.TemporaryDirectory() as tmp:
        for origin in sample_origins(selected, sample_k):
            t0 = time.perf_counter()
            grid, feats, target = _parts(counts, cfg, origin, windows)
            frame = combine(feats, target)
            t1 = time.perf_counter()
            info = write_parquet_verified(frame, Path(tmp) / origin_file_name(origin))
            t2 = time.perf_counter()
            entry = {
                "origin": origin,
                "rows": frame.height,
                "planner_rows": eligible[origin],
                "assemble_s": t1 - t0,
                "write_s": t2 - t1,
                "bytes": info["bytes"],
                "mem_bytes": frame.estimated_size(),
                "n_checks": 0,
                "failed_checks": [],
                "check_s": 0.0,
            }
            if run_checks:
                c0 = time.perf_counter()
                checks = _all_checks(grid, feats, target, counts)
                entry["check_s"] = time.perf_counter() - c0
                entry["n_checks"] = len(checks)
                entry["failed_checks"] = [c["name"] for c in checks if not c["ok"]]
            sample.append(entry)
    return {
        "split": split,
        "every": every,
        "windows": windows,
        "horizon_days": cfg["horizon_days"],
        "all_origins": all_origins,
        "selected": selected,
        "eligible": eligible,
        "sample": sample,
        "n_columns": len(dataset_schema(windows, cfg["horizon_days"])),
    }


def plan_ok(plan: dict) -> bool:
    return bool(plan["sample"]) and all(s["rows"] == s["planner_rows"] and not s["failed_checks"] for s in plan["sample"])


def _fmt_bytes(n: float) -> str:
    return f"{n / 1024**3:.1f} GB" if n >= 1024**3 else f"{n / 1024**2:.1f} MB"


def _fmt_seconds(s: float) -> str:
    if s < 90:
        return f"{s:.0f} s"
    return f"{s / 60:.0f} min" if s < 5400 else f"{s / 3600:.1f} h"


def format_plan_report(plan: dict) -> str:
    elig, selected, allo = plan["eligible"], plan["selected"], plan["all_origins"]
    sample = plan["sample"]
    rows_sel = sum(elig[o] for o in selected)
    lo = min(allo, key=lambda o: elig[o])
    hi = max(allo, key=lambda o: elig[o])
    median = sorted(elig[o] for o in allo)[len(allo) // 2]
    sample_rows = sum(s["rows"] for s in sample)
    bytes_per_row = sum(s["bytes"] for s in sample) / max(sample_rows, 1)
    mem_per_row = sum(s["mem_bytes"] for s in sample) / max(sample_rows, 1)
    sec_per_origin = sum(s["assemble_s"] + s["write_s"] for s in sample) / max(len(sample), 1)
    check_runs = [s for s in sample if s["n_checks"]]
    check_s = sum(s["check_s"] for s in check_runs) / max(len(check_runs), 1)

    lines = [
        "",
        "===== origin dataset plan (dry run: nothing was written) =====",
        f"split             : {plan['split']} ({len(allo)} origins in the split, {allo[0]} .. {allo[-1]})",
        f"selected origins  : {len(selected)} (every {plan['every']}), {selected[0]} .. {selected[-1]}",
        f"articles / origin : min {elig[lo]:,} ({lo}), median {median:,}, max {elig[hi]:,} ({hi})  [exact, from the counts]",
        f"rows selected     : {rows_sel:,} article-origins",
        f"columns           : {plan['n_columns']} (origin, article_id, {len(of.history_columns(plan['windows'])) - 1} features, "
        f"{plan['horizon_days']} targets)",
        "",
        f"sample build      : {len(sample)} origins: {', '.join(str(s['origin']) for s in sample)}",
        f"  time per origin : {sec_per_origin:.1f} s to assemble and write"
        + (f"; {check_s:.1f} s for the {check_runs[0]['n_checks']} independent checks" if check_runs else ""),
        f"  Parquet size    : {_fmt_bytes(sum(s['bytes'] for s in sample) / len(sample))} per origin, {bytes_per_row:.0f} bytes per row",
        f"  in memory       : {_fmt_bytes(sum(s['mem_bytes'] for s in sample) / len(sample))} per origin, {mem_per_row:.0f} bytes per row",
        "",
        "what the choice of origins costs (rows are exact; size and time are scaled from the sample):",
        f"  {'every':>6}{'origins':>9}{'rows':>14}{'disk':>11}{'RAM if loaded':>15}{'build time':>12}",
    ]
    for n in OPTION_EVERY:
        chosen = allo[::n]
        rows = sum(elig[o] for o in chosen)
        lines.append(
            f"  {n:>6}{len(chosen):>9}{rows:>14,}{_fmt_bytes(rows * bytes_per_row):>11}"
            f"{_fmt_bytes(rows * mem_per_row):>15}{_fmt_seconds(len(chosen) * sec_per_origin):>12}"
        )
    lines += ["", "checks:"]
    planner_bad = [s["origin"] for s in sample if s["rows"] != s["planner_rows"]]
    lines.append(
        f"  [{'OK' if not planner_bad else 'FAIL'}] planner_rows_match_built: the independent eligible-article count "
        f"equals the built row count at {len(sample) - len(planner_bad)} of {len(sample)} sample origins"
    )
    failed = {s["origin"]: s["failed_checks"] for s in sample if s["failed_checks"]}
    if check_runs:
        lines.append(
            f"  [{'OK' if not failed else 'FAIL'}] sample_checks: {check_runs[0]['n_checks']} independent checks at "
            f"{len(check_runs)} sample origins" + (f"; failed: {failed}" if failed else "")
        )
    lines += ["", "RESULT: " + ("plan is consistent" if plan_ok(plan) else "SOME CHECKS FAILED")]
    return "\n".join(lines)


def format_verify_report(manifest_path: Path, checks: list[dict]) -> str:
    lines = ["", f"===== origin dataset verification: {manifest_path} =====", "", "checks:"]
    for c in checks:
        lines.append(f"  [{'OK' if c['ok'] else 'FAIL'}] {c['name']}: {c['detail']}")
    lines += ["", "RESULT: " + ("all checks passed" if all(c["ok"] for c in checks) else "SOME CHECKS FAILED")]
    return "\n".join(lines)


def format_build_report(manifest: dict, output_dir: Path, checks: list[dict]) -> str:
    t = manifest["totals"]
    sc = manifest["sample_checks"]
    lines = [
        "",
        "===== origin dataset built =====",
        f"folder            : {output_dir}",
        f"split             : {manifest['split']} (every {manifest['every']}), {t['origins']} origins, "
        f"{manifest['origins'][0]} .. {manifest['origins'][-1]}",
        f"rows              : {t['rows']:,} article-origins, {len(manifest['columns'])} columns",
        f"target events     : {t['target_events']:,}",
        f"disk              : {_fmt_bytes(t['bytes'])} in {t['origins']} origin files + calendar.parquet + manifest.json",
        f"build time        : {_fmt_seconds(manifest['build_seconds'])}",
        f"independent checks: {sc['checks_each']} checks at {len(sc['origins'])} origins: {', '.join(sc['origins'])}",
        "",
        "verification of the written files:",
    ]
    for c in checks:
        lines.append(f"  [{'OK' if c['ok'] else 'FAIL'}] {c['name']}: {c['detail']}")
    lines += ["", "RESULT: " + ("all checks passed" if all(c["ok"] for c in checks) else "SOME CHECKS FAILED")]
    return "\n".join(lines)


# ---------------------------------------------------------------------------------------------
# command line
# ---------------------------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Plan (default), build (--write) or verify (--verify) the per-origin dataset of the train or "
        "validation split. The locked test split cannot be requested here. Exit 0 = all checks passed, "
        "1 = a check failed, 2 = could not run."
    )
    parser.add_argument("--config", type=Path, default=splits.DEFAULT_DATA_CONFIG)
    parser.add_argument("--split", choices=CLI_SPLITS, required=True)
    parser.add_argument("--every", type=int, default=1, help="Use every N-th origin of the split (default 1 = all).")
    parser.add_argument("--sample", type=int, default=5, help="Origins used for timing, size and full checks (default 5).")
    parser.add_argument("--output-dir", type=Path, help="Default: <processed data dir>/origin_dataset/<split>.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true", help="Build and verify the dataset (default is a dry run).")
    mode.add_argument("--verify", action="store_true", help="Verify an existing dataset against the current config and counts.")
    parser.add_argument("--overwrite", action="store_true", help="With --write: replace the dataset files already in the folder.")
    args = parser.parse_args(argv)

    try:
        config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
        cfg = splits.settings(config)
        _, counts_manifest_path = canonical.output_paths(canonical.settings(config))
        output_dir = args.output_dir or default_output_dir(config, args.split)
        manifest_path = output_dir / MANIFEST_FILE

        if args.verify:
            if not manifest_path.exists():
                raise DatasetError(f"no dataset manifest at {manifest_path}")
            checks = verify_output(manifest_path, cfg, counts_manifest_path)
            print(format_verify_report(manifest_path, checks))
            return 0 if all(c["ok"] for c in checks) else 1

        origins = select_origins(cfg, args.split, args.every)
        counts = splits.read_split_counts(counts_manifest_path, cfg, args.split)  # never allow_test from the CLI

        if not args.write:
            plan = make_plan(counts, cfg, args.split, args.every, args.sample)
            print(format_plan_report(plan))
            return 0 if plan_ok(plan) else 1

        def progress(i: int, n: int, origin: date, rows: int, mean_s: float) -> None:
            if i == 1 or i == n or i % max(1, n // 20) == 0:
                print(f"  [{i:>4}/{n}] {origin}  {rows:>7,} rows  {mean_s:.1f} s per origin so far", flush=True)

        manifest = build_dataset(
            counts, cfg, args.split, origins, output_dir, counts_manifest_path, every=args.every,
            check_origins=sample_origins(origins, args.sample), overwrite=args.overwrite, progress=progress,
        )
        checks = verify_output(output_dir / MANIFEST_FILE, cfg, counts_manifest_path)
        print(format_build_report(manifest, output_dir, checks))
        return 0 if all(c["ok"] for c in checks) else 1
    except (DatasetError, og.OriginGridError, splits.SplitLockedError, canonical.CanonicalError, OSError, ValueError) as exc:
        print(f"Could not complete: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
