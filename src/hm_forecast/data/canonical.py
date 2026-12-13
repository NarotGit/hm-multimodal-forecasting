"""Stage 4, Step 1: the canonical article-day counts file.

What this builds
----------------
One Parquet file with one row per **record cell**, i.e. per (article, date) pair that
has at least one purchase row in ``transactions_train.csv``:

======================  =======  ===============================================
column                  type     meaning
======================  =======  ===============================================
``article_id``          string   10-character zero-padded key (D-006), never an int
``date``                date     purchase date
``n_events``            int32    number of transaction rows for that article and day
======================  =======  ===============================================

Every later stage (features, splits, baselines, models) reads this file instead of
the 3.5 GB CSV. About 7.4 M rows are expected for the full data.

What this does NOT do (on purpose)
----------------------------------
* It does **not** add zero rows. A missing (article, date) pair stays missing here.
  Turning missing days into "masked" (before first sale) or "zero recorded events"
  (after first sale, for eligible articles) is decision D-009 and happens in the
  feature stage, where the eligibility rule (D-008) is known. Keeping this file
  "record cells only" means it makes no modelling choice at all.
* It does not drop articles, filter dates, or split the data.

Safety measures
---------------
1. The validation gate (D-007) runs first, on the whole raw data. If it does not
   pass, nothing is written.
2. Checks on the result: no null keys or dates, every key 10 characters, no
   duplicate (article, date), counts at least 1 and within int32, and
   **conservation**: the sum of ``n_events`` equals the number of CSV rows scanned.
3. The file is written to a temporary name, read back with a different reader
   (PyArrow) and compared cell for cell with what was computed, and only then
   renamed into place. A crash can leave a stray ``.tmp`` file, never a half-written
   result under the real name.
4. A manifest (JSON) records where the data came from (file fingerprints, gate
   result, Git revision), what was produced (rows, date range, totals) and the
   SHA-256 of the Parquet file. ``read_verified`` refuses to load a file whose
   hash no longer matches its manifest.

Usage:  python -m hm_forecast.data.canonical [--n-rows N] [--verify-only]
Exit codes: 0 = written (or verified), 1 = data/gate/verification failure,
2 = configuration or I/O problem.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import polars as pl
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from hm_forecast.config import DEFAULT_DATA_CONFIG, REPO_ROOT, load_yaml, resolve_raw_data_dir
from hm_forecast.data import validate as gate
from hm_forecast.data.profile_transactions import DATE_FORMAT, scan_transactions

SCHEMA_VERSION = 1
KEY_LENGTH = 10
INT32_MAX = 2**31 - 1
HASH_CHUNK_BYTES = 8 * 1024 * 1024
COLUMNS = ["article_id", "date", "n_events"]
# Polars writes text as Arrow "large_string"; it is the same Parquet text type, so both are accepted.
EXPECTED_ARROW_TYPES = {
    "article_id": (pa.string(), pa.large_string()),
    "date": (pa.date32(),),
    "n_events": (pa.int32(),),
}

DEFAULTS = {
    "output_dir": "data/processed",
    "counts_file": "article_day_counts.parquet",
    "manifest_file": "article_day_counts.manifest.json",
    "gate_output_dir": "artifacts/validation",
    "compression": "zstd",
    "compression_level": 6,
}


class CanonicalError(Exception):
    """The data or the gate did not meet the requirements; nothing was published."""


def settings(config: dict | None) -> dict:
    """Defaults overridden by the ``canonical`` section of the data config."""
    merged = dict(DEFAULTS)
    merged.update((config or {}).get("canonical") or {})
    if merged["compression"] not in ("zstd", "snappy", "lz4", "gzip", "uncompressed"):
        raise ValueError(f"unsupported compression: {merged['compression']}")
    if int(merged["compression_level"]) < 1:
        raise ValueError("compression_level must be at least 1")
    return merged


def _resolve(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else REPO_ROOT / path


def output_paths(cfg: dict, output_dir: Path | None = None, trial: bool = False) -> tuple[Path, Path]:
    """Parquet and manifest paths. Trial runs get a ``_trial`` suffix so they can never replace the real file."""
    base = Path(output_dir) if output_dir else _resolve(cfg["output_dir"])
    counts, manifest = Path(cfg["counts_file"]), Path(cfg["manifest_file"])
    if trial:
        counts = counts.with_name(f"{counts.stem}_trial{counts.suffix}")
        manifest = manifest.with_name(manifest.name.replace(".manifest.json", "_trial.manifest.json"))
    return base / counts, base / manifest


# ----------------------------------------------------------------- aggregation
def aggregate(lf: pl.LazyFrame) -> tuple[pl.DataFrame, dict]:
    """One streaming scan: (article, date) -> event count. Returns the table and raw scan facts."""
    raw = (
        lf.select(
            pl.col("article_id"),
            pl.col("t_dat").str.to_date(DATE_FORMAT, strict=False).alias("date"),
        )
        .group_by("article_id", "date")
        .agg(pl.len().cast(pl.Int64).alias("n_events"))
        .collect(engine="streaming")
    )
    rows_scanned = int(lf.select(pl.len()).collect(engine="streaming").item())
    bad = raw.filter(pl.col("date").is_null() | pl.col("article_id").is_null())
    facts = {
        "rows_scanned": rows_scanned,
        "rows_with_null_key_or_date": int(bad["n_events"].sum()) if bad.height else 0,
    }
    good = raw.drop_nulls(["article_id", "date"])
    return good, facts


def finalize(good: pl.DataFrame) -> pl.DataFrame:
    """Sort and apply the output types. Raises CanonicalError if counts do not fit int32."""
    if good.height and int(good["n_events"].max()) > INT32_MAX:
        raise CanonicalError("an article-day count does not fit in int32")
    return (
        good.select(
            pl.col("article_id").cast(pl.String),
            pl.col("date").cast(pl.Date),
            pl.col("n_events").cast(pl.Int32),
        )
        .sort("article_id", "date")
    )


def run_checks(table: pl.DataFrame, facts: dict) -> list[dict]:
    """Quality checks on the finished table. Each check is {name, ok, detail}."""
    checks = []

    def add(name: str, ok: bool, detail: str) -> None:
        checks.append({"name": name, "ok": bool(ok), "detail": detail})

    add("no_null_keys_or_dates", facts["rows_with_null_key_or_date"] == 0,
        f"{facts['rows_with_null_key_or_date']} CSV rows had a null key or unparseable date")
    if table.height == 0:
        add("table_not_empty", False, "no article-days were produced")
        return checks
    lengths = table["article_id"].str.len_chars()
    add("keys_are_10_characters", int(lengths.min()) == KEY_LENGTH and int(lengths.max()) == KEY_LENGTH,
        f"key length min {lengths.min()}, max {lengths.max()}")
    same_as_previous = table.select(
        ((pl.col("article_id") == pl.col("article_id").shift()) & (pl.col("date") == pl.col("date").shift())).sum()
    ).item()
    add("no_duplicate_article_days", int(same_as_previous) == 0, f"{same_as_previous} duplicate (article, date) pairs")
    lo, hi = int(table["n_events"].min()), int(table["n_events"].max())
    add("counts_at_least_one", lo >= 1, f"smallest count {lo}, largest {hi}")
    total = int(table["n_events"].cast(pl.Int64).sum())
    add("event_conservation", total == facts["rows_scanned"] - facts["rows_with_null_key_or_date"],
        f"sum of counts {total} vs CSV rows used {facts['rows_scanned'] - facts['rows_with_null_key_or_date']}")
    return checks


# --------------------------------------------------------------------- writing
def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(HASH_CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_parquet_verified(
    table: pl.DataFrame,
    final_path: Path,
    compression: str,
    level: int,
    expected_columns: list[str] | None = None,
    expected_types: dict | None = None,
) -> dict:
    """Write to a temporary file, read it back with PyArrow, compare, then rename into place.

    Defaults check the counts schema; other tables pass their own expected columns and,
    optionally, expected Arrow types (a column left out of ``expected_types`` is not type-checked here,
    but the cell-for-cell comparison below still covers it).
    """
    if expected_columns is None:
        expected_columns, expected_types = COLUMNS, EXPECTED_ARROW_TYPES
    expected_types = expected_types or {}
    final_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = final_path.with_name(final_path.name + ".tmp")
    try:
        table.write_parquet(tmp_path, compression=compression, compression_level=level if compression in ("zstd", "gzip") else None)
        arrow = pq.read_table(tmp_path)
        if arrow.schema.names != expected_columns:
            raise CanonicalError(f"read-back columns {arrow.schema.names} differ from {expected_columns}")
        for name, expected in expected_types.items():
            if arrow.schema.field(name).type not in expected:
                raise CanonicalError(f"read-back type of {name} is {arrow.schema.field(name).type}, expected one of {[str(e) for e in expected]}")
        if arrow.num_rows != table.height:
            raise CanonicalError(f"read-back rows {arrow.num_rows} differ from {table.height}")
        if not pl.from_arrow(arrow).equals(table):
            raise CanonicalError("read-back content differs from what was computed")
        digest = sha256_of(tmp_path)
        size = tmp_path.stat().st_size
        os.replace(tmp_path, final_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return {"sha256": digest, "size_bytes": size}


def write_json_atomic(path: Path, payload: dict) -> None:
    tmp_path = path.with_name(path.name + ".tmp")
    try:
        tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def describe(table: pl.DataFrame) -> dict:
    return {
        "rows": table.height,
        "articles": int(table["article_id"].n_unique()),
        "dates": int(table["date"].n_unique()),
        "date_min": table["date"].min().isoformat(),
        "date_max": table["date"].max().isoformat(),
        "total_events": int(table["n_events"].cast(pl.Int64).sum()),
        "max_count": int(table["n_events"].max()),
    }


# --------------------------------------------------------------------- reading
def verify_output(parquet_path: Path, manifest_path: Path) -> list[dict]:
    """Re-check a written file against its manifest. Returns checks as {name, ok, detail}."""
    checks = []

    def add(name: str, ok: bool, detail: str) -> None:
        checks.append({"name": name, "ok": bool(ok), "detail": detail})

    if not manifest_path.is_file() or not parquet_path.is_file():
        add("files_exist", False, f"missing: {[str(p) for p in (parquet_path, manifest_path) if not p.is_file()]}")
        return checks
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    out = manifest["output"]
    add("sha256_matches_manifest", sha256_of(parquet_path) == out["sha256"], "file hash vs manifest")
    try:
        meta = pq.ParquetFile(parquet_path).metadata
        add("row_count_matches_manifest", meta.num_rows == out["rows"], f"{meta.num_rows} vs {out['rows']}")
        arrow = pq.read_table(parquet_path)
        total = pc.sum(arrow["n_events"].cast(pa.int64())).as_py()
        add("event_total_matches_manifest", total == out["total_events"], f"{total} vs {out['total_events']}")
    except (OSError, pa.ArrowException, KeyError) as exc:
        add("parquet_readable", False, f"{type(exc).__name__}: {exc}")
    add("manifest_gate_passed", manifest["gate"]["overall"] == "passed" and manifest["gate"]["full_validation"] is True,
        f"gate overall={manifest['gate']['overall']}, full_validation={manifest['gate']['full_validation']}")
    return checks


def read_verified(manifest_path: Path) -> pl.DataFrame:
    """Load the counts file named by a manifest, after verifying hash, row count and totals."""
    manifest_path = Path(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    parquet_path = manifest_path.parent / manifest["output"]["file"]
    failed = [c for c in verify_output(parquet_path, manifest_path) if not c["ok"]]
    if failed:
        raise CanonicalError("counts file does not match its manifest: " + "; ".join(f"{c['name']} ({c['detail']})" for c in failed))
    return pl.read_parquet(parquet_path)


# ----------------------------------------------------------------------- build
def build(raw_dir: Path, config_path: Path, cfg: dict, output_dir: Path | None, n_rows: int | None) -> dict:
    """Gate, aggregate, check, write, verify, write manifest. Returns the manifest dict."""
    trial = n_rows is not None
    parquet_path, manifest_path = output_paths(cfg, output_dir, trial)
    started = time.perf_counter()

    gate_dir = _resolve(cfg["gate_output_dir"])
    print("===== step 1: validation gate (whole raw data) =====")
    gate_code = gate.main(["--raw-dir", str(raw_dir), "--config", str(config_path), "--output-dir", str(gate_dir)])
    if gate_code != 0:
        raise CanonicalError(f"validation gate did not pass (exit code {gate_code}); nothing was written")
    gate_summary = json.loads((gate_dir / gate.SUMMARY_NAME).read_text(encoding="utf-8"))
    if not gate_summary.get("full_validation"):
        raise CanonicalError("gate summary is not a full validation; nothing was written")

    print("\n===== step 2: aggregate transactions to article-day counts =====")
    t0 = time.perf_counter()
    good, facts = aggregate(scan_transactions(raw_dir / "transactions_train.csv", n_rows=n_rows))
    table = finalize(good)
    print(f"{facts['rows_scanned']:,} CSV rows -> {table.height:,} article-days in {time.perf_counter() - t0:.1f} s")

    print("\n===== step 3: quality checks =====")
    checks = run_checks(table, facts)
    for c in checks:
        print(f"  {'OK  ' if c['ok'] else 'FAIL'} {c['name']}: {c['detail']}")
    if not all(c["ok"] for c in checks):
        raise CanonicalError("quality checks failed; nothing was written")

    print("\n===== step 4: write, read back, publish =====")
    stats = describe(table)
    # A stale manifest must never sit next to a newer data file.
    manifest_path.unlink(missing_ok=True)
    written = write_parquet_verified(table, parquet_path, cfg["compression"], int(cfg["compression_level"]))
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "trial": trial,
        "trial_n_rows": n_rows,
        "code_revision": gate.code_revision(),
        "source": {
            "transactions_train.csv": gate_summary["data_files"].get("transactions_train.csv"),
            "rows_scanned": facts["rows_scanned"],
        },
        "gate": {
            "overall": gate_summary["overall"],
            "full_validation": gate_summary["full_validation"],
            "generated_at_utc": gate_summary["generated_at_utc"],
            "stages": {s["name"]: s["status"] for s in gate_summary["stages"]},
        },
        "settings": {"compression": cfg["compression"], "compression_level": int(cfg["compression_level"]),
                     "sorted_by": ["article_id", "date"]},
        "checks": checks,
        "output": {"file": parquet_path.name, **written, **stats,
                   "columns": {"article_id": "string", "date": "date", "n_events": "int32"}},
        "note": "Record cells only: no zero rows. Masking and zero-filling follow D-009 in the feature stage.",
    }
    write_json_atomic(manifest_path, manifest)
    manifest["_seconds"] = round(time.perf_counter() - started, 1)
    return manifest


def format_report(manifest: dict, parquet_path: Path, manifest_path: Path) -> str:
    out = manifest["output"]
    lines = [
        "",
        "===== canonical dataset summary =====",
        f"file        : {parquet_path}",
        f"manifest    : {manifest_path}",
        f"size        : {out['size_bytes'] / 1e6:,.1f} MB   sha256 {out['sha256'][:16]}...",
        f"rows        : {out['rows']:,} article-days, {out['articles']:,} articles, {out['dates']:,} dates",
        f"date range  : {out['date_min']} to {out['date_max']}",
        f"events      : {out['total_events']:,} (largest single article-day: {out['max_count']:,})",
        f"gate        : {manifest['gate']['overall']} (full validation: {manifest['gate']['full_validation']})",
        f"trial run   : {manifest['trial']}" + (f" (first {manifest['trial_n_rows']:,} rows)" if manifest["trial"] else ""),
        "RESULT: WRITTEN AND VERIFIED",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build the canonical article-day counts Parquet file.")
    parser.add_argument("--raw-dir", type=Path, help="Override raw_data_dir from configs/local.yaml.")
    parser.add_argument("--config", type=Path, default=DEFAULT_DATA_CONFIG)
    parser.add_argument("--output-dir", type=Path, help="Override canonical.output_dir.")
    parser.add_argument("--gate-output-dir", type=Path, help="Override canonical.gate_output_dir (where gate reports go).")
    parser.add_argument("--n-rows", type=int, help="Trial run on the first N CSV rows (writes *_trial files).")
    parser.add_argument("--verify-only", action="store_true", help="Only re-check an existing file against its manifest.")
    args = parser.parse_args(argv)

    try:
        cfg = settings(load_yaml(args.config))
        if args.gate_output_dir:
            cfg["gate_output_dir"] = str(args.gate_output_dir)
        if args.n_rows is not None and args.n_rows < 1:
            raise ValueError("--n-rows must be at least 1")
        parquet_path, manifest_path = output_paths(cfg, args.output_dir, trial=args.n_rows is not None)
        raw_dir = None
        if not args.verify_only:
            raw_dir = args.raw_dir if args.raw_dir else resolve_raw_data_dir()
            if not raw_dir.is_dir():
                raise FileNotFoundError(f"raw data directory does not exist: {raw_dir}")
    except (FileNotFoundError, ValueError, KeyError) as exc:
        print(f"Configuration problem: {exc}", file=sys.stderr)
        return 2

    try:
        if args.verify_only:
            checks = verify_output(parquet_path, manifest_path)
            for c in checks:
                print(f"  {'OK  ' if c['ok'] else 'FAIL'} {c['name']}: {c['detail']}")
            ok = bool(checks) and all(c["ok"] for c in checks)
            print("RESULT: VERIFIED" if ok else "RESULT: VERIFICATION FAILED")
            return 0 if ok else 1
        manifest = build(raw_dir, args.config, cfg, args.output_dir, args.n_rows)
    except CanonicalError as exc:
        print(f"\nRESULT: NOT WRITTEN - {exc}", file=sys.stderr)
        return 1
    except OSError as exc:
        print(f"I/O problem: {exc}", file=sys.stderr)
        return 2

    print(format_report(manifest, parquet_path, manifest_path))
    print(f"(total time {manifest['_seconds']} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
