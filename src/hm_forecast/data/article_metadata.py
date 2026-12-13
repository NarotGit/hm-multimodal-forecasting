"""Stage 4, Step 2: the canonical article metadata table and its coverage report.

What this builds
----------------
``articles_metadata.parquet``: one row per article in ``articles.csv`` (105,542 rows),
with the key kept as 10-character text and typed columns:

* ``article_id`` (text), ``product_code`` and the other ``*_no`` / ``*_code`` / ``*_id``
  columns as int32 (numeric codes are the identifiers, see DATA_QUALITY.md: names are
  generic labels reused across codes),
* the name columns and ``index_code`` as text, with surrounding spaces removed and blank
  text turned into null,
* ``detail_desc_missing`` (bool): true when the description is null (D: needs an explicit
  missing-text rule at Stage 6; this step only records the fact).

The metadata is **static**: it holds nothing computed from sales, so joining it onto
any forecast origin cannot leak the future. It is kept as its own table (keyed by
``article_id``) instead of being copied onto the 7.4 M count rows; features join it when needed.

The coverage report (stored in the manifest) answers, with the sales counts as context:
how complete is the metadata for articles that actually sell, how large are the categories,
and how many events sit in tiny categories? Measurement only: no category is merged or dropped.

Safety measures: same pattern as ``canonical.py`` (gate first, quality checks, verified
atomic write, manifest with SHA-256). The counts file is loaded through its manifest, so
a tampered counts file stops this step.

Usage:  python -m hm_forecast.data.article_metadata [--verify-only]
Exit codes: 0 = written (or verified), 1 = data/gate/verification failure, 2 = configuration/I/O problem.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import polars as pl
import pyarrow.parquet as pq

from hm_forecast.config import DEFAULT_DATA_CONFIG, load_yaml, resolve_raw_data_dir
from hm_forecast.data import canonical as cn
from hm_forecast.data import validate as gate

SCHEMA_VERSION = 1
KEY_LENGTH = 10

DEFAULTS = {
    "metadata_file": "articles_metadata.parquet",
    "manifest_file": "articles_metadata.manifest.json",
    "rare_category_articles": 10,
    "report_columns": [
        "index_code", "index_group_no", "product_group_name", "garment_group_no",
        "colour_group_code", "product_type_no", "department_no", "section_no",
        "graphical_appearance_no", "perceived_colour_master_id",
    ],
}


def settings(config: dict | None) -> dict:
    merged = dict(DEFAULTS)
    merged.update((config or {}).get("article_metadata") or {})
    if int(merged["rare_category_articles"]) < 1:
        raise ValueError("rare_category_articles must be at least 1")
    return merged


def output_paths(cfg: dict, canonical_cfg: dict, output_dir: Path | None = None) -> tuple[Path, Path]:
    base = Path(output_dir) if output_dir else cn._resolve(canonical_cfg["output_dir"])
    return base / cfg["metadata_file"], base / cfg["manifest_file"]


# ----------------------------------------------------------------- building
def integer_columns(config: dict) -> list[str]:
    """Columns of articles.csv declared as integer in the data config, except the key (kept as text)."""
    spec = config["files"]["articles.csv"]["columns"]
    return [c for c, d in spec.items() if str(d).startswith("integer") and c != "article_id"]


def read_articles(path: Path, config: dict) -> tuple[pl.DataFrame, dict]:
    """Read articles.csv as text, then type it. Returns the table and facts needed by the checks."""
    raw = pl.read_csv(path, infer_schema=False)
    int_cols = integer_columns(config)
    text_cols = [c for c in raw.columns if c != "article_id" and c not in int_cols]
    cleaned = raw.with_columns(
        pl.col(c).str.strip_chars().replace("", None).alias(c) for c in text_cols
    ).with_columns(pl.col("article_id").str.strip_chars().replace("", None), *[pl.col(c).str.strip_chars().replace("", None) for c in int_cols])
    typed = cleaned.with_columns(pl.col(c).cast(pl.Int32, strict=False) for c in int_cols)
    new_nulls = {c: int(typed[c].null_count() - cleaned[c].null_count()) for c in int_cols}
    table = typed.with_columns((pl.col("detail_desc").is_null()).alias("detail_desc_missing"))
    return table, {"csv_rows": raw.height, "unparseable_integers": {c: n for c, n in new_nulls.items() if n}}


def run_checks(table: pl.DataFrame, facts: dict, counted_articles: pl.Series) -> list[dict]:
    checks = []

    def add(name: str, ok: bool, detail: str) -> None:
        checks.append({"name": name, "ok": bool(ok), "detail": detail})

    key = table["article_id"]
    add("key_present_unique_10_chars",
        key.null_count() == 0 and key.n_unique() == table.height
        and key.str.len_chars().min() == KEY_LENGTH and key.str.len_chars().max() == KEY_LENGTH,
        f"{table.height} rows, {key.n_unique()} unique, {key.null_count()} null, length {key.str.len_chars().min()}-{key.str.len_chars().max()}")
    add("rows_match_csv", table.height == facts["csv_rows"], f"{table.height} table rows vs {facts['csv_rows']} CSV rows")
    add("integer_columns_parse", not facts["unparseable_integers"],
        f"values that did not parse as integers: {facts['unparseable_integers'] or 'none'}")
    missing = counted_articles.filter(~counted_articles.is_in(key.implode()))
    add("every_counted_article_has_metadata", missing.len() == 0, f"{missing.len()} article_ids in the counts have no metadata row")
    blanks = sum(int((table[c].str.len_chars() == 0).sum() or 0) for c in table.columns if table[c].dtype == pl.String)
    add("no_blank_text_left", blanks == 0, f"{blanks} empty strings remain (blank text must be null)")
    flag_ok = bool((table["detail_desc_missing"] == table["detail_desc"].is_null()).all())
    add("missing_flag_consistent", flag_ok, "detail_desc_missing equals (detail_desc is null)")
    return checks


# ------------------------------------------------------------------- report
def activity(counts: pl.DataFrame) -> pl.DataFrame:
    """Per article: total events and number of record days (context for coverage only)."""
    return counts.group_by("article_id").agg(
        pl.col("n_events").cast(pl.Int64).sum().alias("events"), pl.len().alias("record_days")
    )


def category_report(joined: pl.DataFrame, column: str, rare_below: int) -> dict:
    """Size and event share of each category of one column (nulls form their own category)."""
    per = joined.group_by(column).agg(
        pl.len().alias("articles"),
        pl.col("events").sum().alias("events"),
    )
    total_events = int(per["events"].sum()) or 1
    total_articles = int(per["articles"].sum())
    rare = per.filter(pl.col("articles") < rare_below)
    top = per.sort("events", descending=True).row(0, named=True)
    return {
        "categories": per.height,
        "articles_per_category_min_median_max": [int(per["articles"].min()), float(per["articles"].median()), int(per["articles"].max())],
        "rare_categories": rare.height,
        "articles_in_rare_categories": int(rare["articles"].sum() or 0),
        "events_share_in_rare_categories": round(int(rare["events"].sum() or 0) / total_events, 6),
        "top_category_by_events": {"value": top[column], "events_share": round(int(top["events"]) / total_events, 4),
                                   "articles_share": round(int(top["articles"]) / total_articles, 4)},
        "null_articles": int(joined[column].null_count()),
    }


def text_report(joined: pl.DataFrame) -> dict:
    desc = joined["detail_desc"]
    present = joined.filter(pl.col("detail_desc").is_not_null())
    total_events = int(joined["events"].sum()) or 1
    missing = joined.filter(pl.col("detail_desc_missing"))
    shared = present.group_by("detail_desc").agg(pl.len().alias("n")).filter(pl.col("n") >= 2)
    lengths = present["detail_desc"].str.len_chars()
    return {
        "detail_desc_missing_articles": missing.height,
        "detail_desc_missing_sold_articles": int((missing["events"] > 0).sum()),
        "detail_desc_missing_events_share": round(int(missing["events"].sum() or 0) / total_events, 6),
        "detail_desc_unique": int(desc.n_unique() - (1 if desc.null_count() else 0)),
        "articles_sharing_description_with_another": int(shared["n"].sum() or 0),
        "detail_desc_non_ascii_articles": int(present["detail_desc"].str.contains(r"[^\x00-\x7F]").sum()),
        "detail_desc_length_median_p95_max": [float(lengths.median()), float(lengths.quantile(0.95)), int(lengths.max())],
        "prod_name_unique": int(joined["prod_name"].n_unique()),
        "prod_name_missing_articles": int(joined["prod_name"].null_count()),
    }


def build_report(table: pl.DataFrame, counts: pl.DataFrame, cfg: dict) -> dict:
    joined = table.join(activity(counts), on="article_id", how="left").with_columns(
        pl.col("events").fill_null(0), pl.col("record_days").fill_null(0)
    )
    sold = joined.filter(pl.col("events") > 0)
    rare_below = int(cfg["rare_category_articles"])
    cols = [c for c in cfg["report_columns"] if c in table.columns]
    return {
        "articles": table.height,
        "articles_with_sales": sold.height,
        "articles_never_sold": table.height - sold.height,
        "total_events": int(joined["events"].sum()),
        "rare_category_threshold_articles": rare_below,
        "null_counts": {c: int(table[c].null_count()) for c in table.columns if table[c].null_count()},
        "text": text_report(joined),
        "categories": {c: category_report(joined, c, rare_below) for c in cols},
    }


# ------------------------------------------------------------------- output
def verify_output(parquet_path: Path, manifest_path: Path, counts_manifest_path: Path | None = None) -> list[dict]:
    checks = []

    def add(name: str, ok: bool, detail: str) -> None:
        checks.append({"name": name, "ok": bool(ok), "detail": detail})

    if not manifest_path.is_file() or not parquet_path.is_file():
        add("files_exist", False, f"missing: {[str(p) for p in (parquet_path, manifest_path) if not p.is_file()]}")
        return checks
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    out = manifest["output"]
    add("sha256_matches_manifest", cn.sha256_of(parquet_path) == out["sha256"], "file hash vs manifest")
    try:
        rows = pq.ParquetFile(parquet_path).metadata.num_rows
        add("row_count_matches_manifest", rows == out["rows"], f"{rows} vs {out['rows']}")
    except (OSError, cn.pa.ArrowException) as exc:
        add("parquet_readable", False, f"{type(exc).__name__}: {exc}")
    add("manifest_gate_passed", manifest["gate"]["overall"] == "passed" and manifest["gate"]["full_validation"] is True,
        f"gate overall={manifest['gate']['overall']}, full_validation={manifest['gate']['full_validation']}")
    if counts_manifest_path is not None and counts_manifest_path.is_file():
        counts_manifest = json.loads(counts_manifest_path.read_text(encoding="utf-8"))
        add("built_from_current_counts", counts_manifest["output"]["sha256"] == manifest["inputs"]["counts_sha256"],
            "counts file hash recorded at build time vs counts manifest now")
    return checks


def read_verified(manifest_path: Path, counts_manifest_path: Path | None = None) -> pl.DataFrame:
    manifest_path = Path(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    parquet_path = manifest_path.parent / manifest["output"]["file"]
    failed = [c for c in verify_output(parquet_path, manifest_path, counts_manifest_path) if not c["ok"]]
    if failed:
        raise cn.CanonicalError("metadata file does not match its manifest: " + "; ".join(f"{c['name']} ({c['detail']})" for c in failed))
    return pl.read_parquet(parquet_path)


def build(raw_dir: Path, config_path: Path, config: dict, cfg: dict, ccfg: dict, output_dir: Path | None) -> dict:
    parquet_path, manifest_path = output_paths(cfg, ccfg, output_dir)
    counts_parquet, counts_manifest_path = cn.output_paths(ccfg, output_dir)
    started = time.perf_counter()

    if not counts_manifest_path.is_file():
        raise cn.CanonicalError(f"counts manifest not found: {counts_manifest_path}. Run hm_forecast.data.canonical first")
    print("===== step 1: validation gate (whole raw data) =====")
    gate_dir = cn._resolve(ccfg["gate_output_dir"])
    gate_code = gate.main(["--raw-dir", str(raw_dir), "--config", str(config_path), "--output-dir", str(gate_dir)])
    if gate_code != 0:
        raise cn.CanonicalError(f"validation gate did not pass (exit code {gate_code}); nothing was written")
    gate_summary = json.loads((gate_dir / gate.SUMMARY_NAME).read_text(encoding="utf-8"))
    if not gate_summary.get("full_validation"):
        raise cn.CanonicalError("gate summary is not a full validation; nothing was written")

    print("\n===== step 2: load the verified counts file =====")
    counts = cn.read_verified(counts_manifest_path)
    counts_manifest = json.loads(counts_manifest_path.read_text(encoding="utf-8"))
    if counts_manifest.get("trial"):
        raise cn.CanonicalError("the counts file is from a trial run; build the full counts first")
    print(f"counts: {counts.height:,} article-days")

    print("\n===== step 3: read and type articles.csv =====")
    table, facts = read_articles(raw_dir / "articles.csv", config)
    print(f"{table.height:,} articles, {table.width} columns")

    print("\n===== step 4: quality checks =====")
    checks = run_checks(table, facts, counts["article_id"].unique())
    for c in checks:
        print(f"  {'OK  ' if c['ok'] else 'FAIL'} {c['name']}: {c['detail']}")
    if not all(c["ok"] for c in checks):
        raise cn.CanonicalError("quality checks failed; nothing was written")

    report = build_report(table, counts, cfg)

    print("\n===== step 5: write, read back, publish =====")
    manifest_path.unlink(missing_ok=True)
    written = cn.write_parquet_verified(table, parquet_path, ccfg["compression"], int(ccfg["compression_level"]), expected_columns=table.columns)
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "code_revision": gate.code_revision(),
        "inputs": {
            "articles.csv": gate_summary["data_files"].get("articles.csv"),
            "counts_file": counts_parquet.name,
            "counts_sha256": counts_manifest["output"]["sha256"],
        },
        "gate": {
            "overall": gate_summary["overall"],
            "full_validation": gate_summary["full_validation"],
            "generated_at_utc": gate_summary["generated_at_utc"],
            "stages": {s["name"]: s["status"] for s in gate_summary["stages"]},
        },
        "checks": checks,
        "output": {"file": parquet_path.name, **written, "rows": table.height, "columns": {c: str(t) for c, t in table.schema.items()}},
        "report": report,
        "note": "Static metadata only; nothing here is computed from sales except the coverage report.",
    }
    cn.write_json_atomic(manifest_path, manifest)
    manifest["_seconds"] = round(time.perf_counter() - started, 1)
    return manifest


def format_report(manifest: dict, parquet_path: Path, manifest_path: Path) -> str:
    r, out = manifest["report"], manifest["output"]
    t = r["text"]
    lines = [
        "", "===== article metadata summary =====",
        f"file      : {parquet_path}",
        f"manifest  : {manifest_path}",
        f"size      : {out['size_bytes'] / 1e6:,.1f} MB   sha256 {out['sha256'][:16]}...",
        f"articles  : {r['articles']:,} ({r['articles_with_sales']:,} with sales, {r['articles_never_sold']:,} never sold)",
        f"text      : detail_desc missing for {t['detail_desc_missing_articles']} articles "
        f"({t['detail_desc_missing_sold_articles']} sold, {t['detail_desc_missing_events_share'] * 100:.3f}% of events); "
        f"{t['detail_desc_unique']:,} unique descriptions; {t['detail_desc_non_ascii_articles']:,} contain non-ASCII characters",
        f"categories (rare = fewer than {r['rare_category_threshold_articles']} articles):",
    ]
    for col, c in r["categories"].items():
        lines.append(f"  {col:28} {c['categories']:>4} categories, {c['rare_categories']:>3} rare "
                     f"({c['articles_in_rare_categories']} articles, {c['events_share_in_rare_categories'] * 100:.3f}% of events), "
                     f"top = {c['top_category_by_events']['value']} ({c['top_category_by_events']['events_share'] * 100:.1f}% of events)")
    lines.append("RESULT: WRITTEN AND VERIFIED")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build the canonical article metadata Parquet file and coverage report.")
    parser.add_argument("--raw-dir", type=Path, help="Override raw_data_dir from configs/local.yaml.")
    parser.add_argument("--config", type=Path, default=DEFAULT_DATA_CONFIG)
    parser.add_argument("--output-dir", type=Path, help="Override canonical.output_dir.")
    parser.add_argument("--gate-output-dir", type=Path, help="Override canonical.gate_output_dir.")
    parser.add_argument("--verify-only", action="store_true", help="Only re-check existing files against their manifests.")
    args = parser.parse_args(argv)

    try:
        config = load_yaml(args.config)
        ccfg = cn.settings(config)
        if args.gate_output_dir:
            ccfg["gate_output_dir"] = str(args.gate_output_dir)
        cfg = settings(config)
        parquet_path, manifest_path = output_paths(cfg, ccfg, args.output_dir)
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
            _, counts_manifest_path = cn.output_paths(ccfg, args.output_dir)
            checks = verify_output(parquet_path, manifest_path, counts_manifest_path)
            for c in checks:
                print(f"  {'OK  ' if c['ok'] else 'FAIL'} {c['name']}: {c['detail']}")
            ok = bool(checks) and all(c["ok"] for c in checks)
            print("RESULT: VERIFIED" if ok else "RESULT: VERIFICATION FAILED")
            return 0 if ok else 1
        manifest = build(raw_dir, args.config, config, cfg, ccfg, args.output_dir)
    except cn.CanonicalError as exc:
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
