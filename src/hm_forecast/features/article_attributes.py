"""Stage 6, Step 3: model-ready article attributes (the static, multimodal inputs of every model).

One row per article (105,542), sorted by ``article_id``, built from two verified sources:

* the Stage 4 metadata table ``articles_metadata.parquet`` (read through its manifest, so a changed
  file stops this step), and
* the Stage 6 Step 2 text embeddings (``article_text_map.parquet`` + ``embeddings.npy``).

What the table holds
--------------------
* ``article_idx``    position in the sorted article list (0 .. n-1): a stable row number for models.
* ``product_code``   the product identifier as a plain integer (a grouping key, NOT a category input:
                     47k values).
* ``cat_<column>``   integer codes for 11 categorical attributes (the numeric ``*_no`` / ``*_code`` / ``*_id``
                     columns, plus ``index_code`` and ``product_group_name`` which have no numeric code).
                     Code 0 = UNKNOWN (value missing); real values are 1 .. K in sorted order. The list of
                     values behind every code is stored in ``vocab.json`` together with the table size
                     K+1 each embedding layer needs.
* ``has_text``       False when the description is missing (the explicit rule of Step 2).
* ``text_index``     row in the PADDED text matrix: 0 = no text (a zero vector), ``text_id + 1`` otherwise.
                     ``read_text_matrix`` returns exactly that matrix, so ``matrix[text_index]`` is the
                     article's text vector, and the no-text model simply ignores it.

Leakage: nothing here is computed from sales. Names (``prod_name``, ``*_name``) are not used as inputs,
because names are reused across codes (docs/DATA_QUALITY.md); codes are the identifiers. Categories are
never merged or dropped here (the rare-category report is measurement only).

Usage:  python -m hm_forecast.features.article_attributes            (dry run: report, nothing written)
        python -m hm_forecast.features.article_attributes --write     (build, write, verify)
        python -m hm_forecast.features.article_attributes --verify    (re-check the files against the sources)
Exit codes: 0 = all checks passed, 1 = a check failed, 2 = could not run.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import polars as pl

from hm_forecast.data import article_metadata as am
from hm_forecast.text import embed_texts as et

SCHEMA_VERSION = 1
UNKNOWN_CODE = 0
ID_COLUMN = "article_id"
CATEGORICAL_COLUMNS = (
    "product_type_no",
    "product_group_name",
    "graphical_appearance_no",
    "colour_group_code",
    "perceived_colour_value_id",
    "perceived_colour_master_id",
    "department_no",
    "index_code",
    "index_group_no",
    "section_no",
    "garment_group_no",
)
REQUIRED_METADATA = (ID_COLUMN, "product_code", *CATEGORICAL_COLUMNS, "detail_desc", "detail_desc_missing")
DEFAULT_METADATA_MANIFEST = Path("data") / "processed" / "articles_metadata.manifest.json"
DEFAULT_OUTPUT_DIR = Path("data") / "processed" / "article_attributes"
TABLE_FILE = "article_attributes.parquet"
VOCAB_FILE = "vocab.json"
MANIFEST_FILE = "manifest.json"
OUTPUT_FILES = (TABLE_FILE, VOCAB_FILE)
RARE_BELOW = 10  # a category with fewer articles than this is reported as rare (never merged)
TABLE_SCHEMA = {
    "article_id": pl.String, "article_idx": pl.Int32, "product_code": pl.Int32,
    **{f"cat_{c}": pl.Int32 for c in CATEGORICAL_COLUMNS},
    "has_text": pl.Boolean, "text_index": pl.Int32,
}


class AttributesError(Exception):
    """An input is malformed or the step cannot run."""


# ---------------------------------------------------------------------------------------------
# the text side: verified read of the Step 2 output
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class TextLink:
    mapping: pl.DataFrame  # article_id, text_id (null = no text), has_text
    texts: list[str]
    dim: int
    manifest_sha256: str
    model: dict
    embeddings_path: Path


def read_text_link(embeddings_dir: Path) -> TextLink:
    """Read the Step 2 output; every output file is checked against the SHA-256 in its manifest first."""
    embeddings_dir = Path(embeddings_dir)
    manifest_path = embeddings_dir / et.MANIFEST_FILE
    try:
        m = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise AttributesError(f"cannot read the embedding manifest {manifest_path}: {exc}") from exc
    for name in et.OUTPUT_FILES:
        entry, p = m.get("files", {}).get(name), embeddings_dir / name
        if entry is None or not p.is_file() or p.stat().st_size != entry["bytes"] or et.sha256_file(p) != entry["sha256"]:
            raise AttributesError(f"embedding file {name} is missing or differs from its manifest; run: python -m hm_forecast.text.embed_texts --verify")
    return TextLink(
        mapping=pl.read_parquet(embeddings_dir / et.MAP_FILE),
        texts=pl.read_parquet(embeddings_dir / et.TEXTS_FILE)["text"].to_list(),
        dim=int(m["model"]["dim"]),
        manifest_sha256=et.sha256_file(manifest_path),
        model=m["model"],
        embeddings_path=embeddings_dir / et.EMB_FILE,
    )


def read_text_matrix(embeddings_dir: Path) -> np.ndarray:
    """(n_texts + 1, dim) float32: row 0 is all zeros (= no text), row ``text_id + 1`` is that text's vector."""
    link = read_text_link(embeddings_dir)
    emb = np.load(link.embeddings_path, allow_pickle=False)
    if emb.ndim != 2 or emb.shape != (len(link.texts), link.dim):
        raise AttributesError(f"embeddings have shape {emb.shape}, expected {(len(link.texts), link.dim)}")
    return np.vstack([np.zeros((1, link.dim), dtype=np.float32), emb.astype(np.float32, copy=False)])


# ---------------------------------------------------------------------------------------------
# building the table
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Attributes:
    table: pl.DataFrame
    vocab: dict  # column -> sorted list of the values behind codes 1..K


def build_attributes(metadata: pl.DataFrame, mapping: pl.DataFrame) -> Attributes:
    missing = [c for c in REQUIRED_METADATA if c not in metadata.columns]
    if missing:
        raise AttributesError(f"metadata is missing columns {missing}")
    for c in (ID_COLUMN, "text_id", "has_text"):
        if c not in mapping.columns:
            raise AttributesError(f"text mapping is missing column {c!r}")
    for name, frame in (("metadata", metadata), ("text mapping", mapping)):
        if frame[ID_COLUMN].null_count() or frame[ID_COLUMN].n_unique() != frame.height:
            raise AttributesError(f"{name} article_id is not unique or has missing values")
    if set(metadata[ID_COLUMN].to_list()) != set(mapping[ID_COLUMN].to_list()):
        raise AttributesError("metadata and text mapping do not describe the same articles")

    meta = metadata.select(REQUIRED_METADATA).sort(ID_COLUMN)
    link = mapping.select(ID_COLUMN, "text_id", "has_text").sort(ID_COLUMN)
    n = meta.height

    has_text = link["has_text"].to_list()
    text_id = link["text_id"].to_list()
    for flag, tid in zip(has_text, text_id):
        if flag is None or flag != (tid is not None):
            raise AttributesError("text mapping is inconsistent: has_text must be True exactly when text_id is set")
    data = {
        "article_id": meta[ID_COLUMN],
        "article_idx": pl.Series(range(n), dtype=pl.Int32),
        "product_code": meta["product_code"],
    }
    vocab = {}
    for col in CATEGORICAL_COLUMNS:
        values = meta[col].to_list()
        distinct = sorted({v for v in values if v is not None})
        index = {v: i + 1 for i, v in enumerate(distinct)}
        vocab[col] = distinct
        data[f"cat_{col}"] = pl.Series([index.get(v, UNKNOWN_CODE) for v in values], dtype=pl.Int32)
    data["has_text"] = pl.Series(has_text, dtype=pl.Boolean)
    data["text_index"] = pl.Series([0 if t is None else t + 1 for t in text_id], dtype=pl.Int32)
    return Attributes(pl.DataFrame(data, schema=TABLE_SCHEMA), vocab)


def vocab_payload(vocab: dict) -> dict:
    return {"unknown_code": UNKNOWN_CODE,
            "columns": {c: {"n_codes": len(v) + 1, "values": v} for c, v in vocab.items()}}


def category_stats(attrs: Attributes) -> list[dict]:
    rows = []
    n = attrs.table.height
    for col in CATEGORICAL_COLUMNS:
        counts = Counter(attrs.table[f"cat_{col}"].to_list())
        known = {k: v for k, v in counts.items() if k != UNKNOWN_CODE}
        rare = {k: v for k, v in known.items() if v < RARE_BELOW}
        rows.append({
            "column": col, "n_codes": len(attrs.vocab[col]) + 1, "n_unknown": counts.get(UNKNOWN_CODE, 0),
            "smallest": min(known.values()) if known else 0, "largest": max(known.values()) if known else 0,
            "n_rare": len(rare), "articles_in_rare": sum(rare.values()), "share_in_rare": sum(rare.values()) / max(1, n),
        })
    return rows


# ---------------------------------------------------------------------------------------------
# checks (shared by dry run, write and verify)
# ---------------------------------------------------------------------------------------------


def content_checks(attrs: Attributes, metadata: pl.DataFrame, link: TextLink) -> list[dict]:
    checks: list[dict] = []

    def add(name: str, ok: bool, detail: str) -> None:
        checks.append({"name": name, "ok": bool(ok), "detail": detail})

    t = attrs.table
    meta = metadata.sort(ID_COLUMN)
    ids = t[ID_COLUMN].to_list()
    add("one_row_per_article", ids == meta[ID_COLUMN].to_list() and t.height == len(set(ids)),
        f"{t.height:,} rows, article_id unique and equal to the metadata articles, sorted")
    add("article_idx_is_position", t["article_idx"].to_list() == list(range(t.height)), "article_idx = 0 .. n-1 in article_id order")
    add("schema", dict(t.schema) == TABLE_SCHEMA, f"{t.width} columns with the documented types")

    bad_range, bad_decode, unknown_vs_null = [], [], []
    for col in CATEGORICAL_COLUMNS:
        codes, raw, values = t[f"cat_{col}"].to_list(), meta[col].to_list(), attrs.vocab[col]
        if values != sorted(set(values)) or any(v is None for v in values):
            bad_range.append(f"{col}: vocabulary not sorted/unique/non-null")
        if min(codes, default=0) < 0 or max(codes, default=0) > len(values):
            bad_range.append(f"{col}: code outside 0..{len(values)}")
        invalid = object()  # an impossible code decodes to something that never equals a metadata value
        decoded = [None if c == UNKNOWN_CODE else (values[c - 1] if 0 < c <= len(values) else invalid) for c in codes]
        if decoded != raw:
            bad_decode.append(col)
        if sum(c == UNKNOWN_CODE for c in codes) != sum(v is None for v in raw):
            unknown_vs_null.append(col)
    add("codes_in_range", not bad_range, "every code is between 0 and the vocabulary size" if not bad_range else "; ".join(bad_range))
    add("codes_decode_to_metadata", not bad_decode,
        f"decoding the codes with vocab.json gives back the metadata values for all {t.height:,} rows x {len(CATEGORICAL_COLUMNS)} columns"
        if not bad_decode else f"columns that do not round-trip: {bad_decode}")
    add("unknown_only_for_missing", not unknown_vs_null,
        "code 0 appears exactly where the metadata value is missing" if not unknown_vs_null else f"columns: {unknown_vs_null}")
    add("product_code_copied", t["product_code"].to_list() == meta["product_code"].to_list(), "product_code equals the metadata")

    n_texts = len(link.texts)
    idx, flag = t["text_index"].to_list(), t["has_text"].to_list()
    norm = [et.normalize_text(v) for v in meta["detail_desc"].to_list()]
    flag_ok = all((i == 0) == (not f) for i, f in zip(idx, flag))
    range_ok = all(0 <= i <= n_texts for i in idx)
    add("text_index_rule", flag_ok and range_ok,
        f"text_index 0 exactly for the {sum(not f for f in flag):,} articles without text; otherwise 1 .. {n_texts:,}")
    wrong = sum(1 for i, s in zip(idx, norm) if (i == 0) != (s is None) or (i > 0 and (i > n_texts or link.texts[i - 1] != s)))
    add("text_matches_description", wrong == 0,
        f"{wrong:,} articles whose linked text differs from their own normalised description (all {t.height:,} compared)")
    meta_missing = int(meta["detail_desc_missing"].sum())
    add("missing_text_agrees_with_metadata", meta_missing == sum(not f for f in flag),
        f"{sum(not f for f in flag):,} without text here; detail_desc_missing says {meta_missing:,}")
    return checks


# ---------------------------------------------------------------------------------------------
# writing and verifying the output
# ---------------------------------------------------------------------------------------------


def _write_json_atomic(path: Path, payload: dict) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def write_output(attrs: Attributes, output_dir: Path, metadata_manifest: Path, link: TextLink, overwrite: bool = False) -> dict:
    output_dir = Path(output_dir)
    existing = [p for p in [*(output_dir / f for f in OUTPUT_FILES), output_dir / MANIFEST_FILE] if p.exists()]
    if existing and not overwrite:
        raise AttributesError(f"{output_dir} already holds attribute files ({existing[0].name}, ...); use --overwrite to replace them")
    for p in existing:
        p.unlink()
    output_dir.mkdir(parents=True, exist_ok=True)

    tmp = output_dir / (TABLE_FILE + ".tmp")
    attrs.table.write_parquet(tmp, compression="zstd")
    os.replace(tmp, output_dir / TABLE_FILE)
    _write_json_atomic(output_dir / VOCAB_FILE, vocab_payload(attrs.vocab))
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sources": {
            "metadata_manifest": {"file": Path(metadata_manifest).name, "sha256": et.sha256_file(Path(metadata_manifest))},
            "text_manifest": {"sha256": link.manifest_sha256, "model": link.model.get("name"),
                              "revision": link.model.get("resolved_revision"), "dim": link.dim, "n_texts": len(link.texts)},
        },
        "counts": {"n_articles": attrs.table.height, "n_without_text": int((~attrs.table["has_text"]).sum()),
                   "categorical_columns": list(CATEGORICAL_COLUMNS), "n_codes": {c: len(v) + 1 for c, v in attrs.vocab.items()}},
        "files": {name: {"bytes": (output_dir / name).stat().st_size, "sha256": et.sha256_file(output_dir / name)} for name in OUTPUT_FILES},
    }
    _write_json_atomic(output_dir / MANIFEST_FILE, manifest)  # last: a manifest means the files are complete
    return manifest


REQUIRED_MANIFEST_KEYS = ("schema_version", "sources", "counts", "files")


def verify_output(output_dir: Path, metadata_manifest: Path, embeddings_dir: Path, metadata: pl.DataFrame | None = None) -> list[dict]:
    output_dir = Path(output_dir)
    checks: list[dict] = []

    def add(name: str, ok: bool, detail: str) -> None:
        checks.append({"name": name, "ok": bool(ok), "detail": detail})

    try:
        m = json.loads((output_dir / MANIFEST_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        add("manifest_readable", False, f"{output_dir / MANIFEST_FILE}: {type(exc).__name__}: {exc}")
        return checks
    missing = [k for k in REQUIRED_MANIFEST_KEYS if k not in m]
    add("manifest_readable", not missing and m.get("schema_version") == SCHEMA_VERSION,
        f"schema_version {m.get('schema_version')}, missing keys {missing}")
    if missing:
        return checks
    bad = [n for n in OUTPUT_FILES if (output_dir / n).is_file() is False or (output_dir / n).stat().st_size != m["files"].get(n, {}).get("bytes")
           or et.sha256_file(output_dir / n) != m["files"][n]["sha256"]]
    add("files_sha256", not bad, f"{len(bad)} of {len(OUTPUT_FILES)} output files missing or different from the manifest {bad}")
    if bad:
        return checks

    try:
        link = read_text_link(embeddings_dir)
        if metadata is None:
            metadata = am.read_verified(Path(metadata_manifest))
    except (AttributesError, OSError, ValueError) as exc:
        add("sources_readable", False, str(exc))
        return checks
    add("metadata_unchanged", et.sha256_file(Path(metadata_manifest)) == m["sources"]["metadata_manifest"]["sha256"],
        "the metadata manifest is the one the attributes were built from")
    add("text_embeddings_unchanged", link.manifest_sha256 == m["sources"]["text_manifest"]["sha256"],
        "the embedding manifest is the one the attributes were built from")

    stored = Attributes(pl.read_parquet(output_dir / TABLE_FILE), json.loads((output_dir / VOCAB_FILE).read_text(encoding="utf-8"))["columns"])
    stored = Attributes(stored.table, {c: v["values"] for c, v in stored.vocab.items()})
    try:
        rebuilt = build_attributes(metadata, link.mapping)
    except AttributesError as exc:
        add("rebuild", False, str(exc))
        return checks
    add("table_equals_rebuild", stored.table.equals(rebuilt.table), f"{stored.table.height:,} stored rows equal a fresh build from the sources")
    add("vocab_equals_rebuild", stored.vocab == rebuilt.vocab, "stored vocabularies equal a fresh build")
    add("n_codes_match_manifest", m["counts"]["n_codes"] == {c: len(v) + 1 for c, v in stored.vocab.items()}, "code table sizes in the manifest equal the vocabularies")
    checks += content_checks(stored, metadata, link)
    stray = sorted(p.name for p in output_dir.iterdir() if p.name not in {*OUTPUT_FILES, MANIFEST_FILE})
    add("no_unlisted_files", not stray, f"unlisted files: {stray}" if stray else "no unlisted files")
    return checks


# ---------------------------------------------------------------------------------------------
# reports and command line
# ---------------------------------------------------------------------------------------------


def format_checks(checks: list[dict]) -> list[str]:
    return [f"  [{'OK' if c['ok'] else 'FAIL'}] {c['name']}: {c['detail']}" for c in checks] + \
           ["", "RESULT: all checks passed" if all(c["ok"] for c in checks) else "RESULT: CHECKS FAILED"]


def format_report(attrs: Attributes, link: TextLink, checks: list[dict], title: str) -> str:
    t = attrs.table
    lines = [f"===== {title} =====",
             f"articles        : {t.height:,}",
             f"with text       : {int(t['has_text'].sum()):,}   without text: {int((~t['has_text']).sum()):,} (text_index 0 = zero vector)",
             f"text matrix     : {len(link.texts) + 1:,} rows x {link.dim} ({len(link.texts):,} texts + 1 zero row)",
             "", "categorical attributes (code 0 = unknown; rare = fewer than "
             f"{RARE_BELOW} articles, reported only, never merged):",
             f"  {'column':<28}{'codes':>7}{'unknown':>9}{'smallest':>10}{'largest':>9}{'rare':>6}{'in rare':>9}"]
    for r in category_stats(attrs):
        lines.append(f"  {r['column']:<28}{r['n_codes']:>7}{r['n_unknown']:>9}{r['smallest']:>10,}{r['largest']:>9,}"
                     f"{r['n_rare']:>6}{r['articles_in_rare']:>9,}")
    lines += ["", "checks:", *format_checks(checks)]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build (--write), verify (--verify) or just report (default) the article attribute table. "
        "Exit 0 = all checks passed, 1 = a check failed, 2 = could not run."
    )
    parser.add_argument("--metadata-manifest", type=Path, default=DEFAULT_METADATA_MANIFEST)
    parser.add_argument("--embeddings-dir", type=Path, default=et.DEFAULT_OUTPUT_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true", help="Build the table, write it and verify the files.")
    mode.add_argument("--verify", action="store_true", help="Verify the files in the output folder against the sources.")
    parser.add_argument("--overwrite", action="store_true", help="With --write: replace existing attribute files.")
    args = parser.parse_args(argv)
    try:
        if args.verify:
            checks = verify_output(args.output_dir, args.metadata_manifest, args.embeddings_dir)
            print(f"===== article attribute verification: {Path(args.output_dir) / MANIFEST_FILE} =====\n\nchecks:")
            print("\n".join(format_checks(checks)))
            return 0 if all(c["ok"] for c in checks) else 1
        metadata = am.read_verified(args.metadata_manifest)
        link = read_text_link(args.embeddings_dir)
        attrs = build_attributes(metadata, link.mapping)
        checks = content_checks(attrs, metadata, link)
        if not args.write:
            print(format_report(attrs, link, checks, "article attributes (dry run, nothing written)"))
            return 0 if all(c["ok"] for c in checks) else 1
        if not all(c["ok"] for c in checks):
            print(format_report(attrs, link, checks, "article attributes (NOT written)"))
            return 1
        write_output(attrs, args.output_dir, args.metadata_manifest, link, args.overwrite)
        checks = verify_output(args.output_dir, args.metadata_manifest, args.embeddings_dir, metadata)
        print(format_report(attrs, link, checks, f"article attributes written: {args.output_dir}"))
        return 0 if all(c["ok"] for c in checks) else 1
    except (AttributesError, et.EmbedError, OSError, ValueError) as exc:
        print(f"could not run: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
