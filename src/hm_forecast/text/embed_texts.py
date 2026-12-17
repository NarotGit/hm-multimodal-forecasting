"""Stage 6, Step 2: sentence embeddings of the article descriptions (``detail_desc``).

What this step does
-------------------
1. Reads ``articles.csv`` (article_id as TEXT, D-006) and takes the description of every article.
2. Text rule (explicit, never silent):
   * whitespace is normalised (runs of blanks / newlines -> one space, ends trimmed); case is kept;
   * a description that is missing or blank after that is MISSING: the article gets ``has_text = False``
     and ``text_id = null``. No embedding is invented for it. Models use a zero vector plus the flag.
3. Articles that share the same normalised text share ONE embedding (about 43k unique texts for 105k
   articles). ``text_id`` is the position in the sorted list of unique texts, so it does not depend on
   the order of the CSV rows.
4. Each unique text is embedded with ``sentence-transformers/all-MiniLM-L6-v2`` (384 numbers, unit length).
   Texts longer than the model's token limit are cut by the model; the number is counted and reported.
5. Everything is written with a manifest (model name and revision, library versions, SHA-256 of the
   source file and of every output) and can be re-verified later without the model.

Leakage: descriptions are static article attributes, not sales, so they carry no information about the
future of any forecast. No transaction data is read here.

The encoder is injectable (``Encoder`` protocol), which is how the tests run without downloading a model.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import polars as pl
import yaml

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
ID_COLUMN = "article_id"
TEXT_COLUMN = "detail_desc"
ID_LENGTH = 10
SCHEMA_VERSION = 1
ARTICLES_FILE = "articles.csv"
DEFAULT_LOCAL_CONFIG = Path("configs") / "local.yaml"
DEFAULT_OUTPUT_DIR = Path("data") / "embeddings" / "minilm_l6_v2"
TEXTS_FILE = "texts.parquet"
MAP_FILE = "article_text_map.parquet"
EMB_FILE = "embeddings.npy"
MANIFEST_FILE = "manifest.json"
WORK_DIR = "_work"
OUTPUT_FILES = (TEXTS_FILE, MAP_FILE, EMB_FILE)
UNIT_NORM_TOLERANCE = 1e-3
ALIGNMENT_TOLERANCE = 1e-4
MISSING_RULE = (
    "description missing or blank after whitespace normalisation -> has_text False, text_id null, "
    "no embedding (models use a zero vector plus the flag)"
)


class EmbedError(Exception):
    """The input is malformed, or the embedding run cannot continue."""


# ---------------------------------------------------------------------------------------------
# reading and preparing the texts
# ---------------------------------------------------------------------------------------------


def normalize_text(value) -> str | None:
    """Collapse whitespace and trim; ``None`` for a missing or blank value. Case is kept."""
    if value is None:
        return None
    text = " ".join(str(value).split())
    return text or None


def read_articles(path: Path) -> pl.DataFrame:
    """article_id (text, 10 characters, unique) and the raw description, sorted by article_id."""
    path = Path(path)
    if not path.is_file():
        raise EmbedError(f"articles file not found: {path}")
    try:
        df = pl.read_csv(
            path,
            columns=[ID_COLUMN, TEXT_COLUMN],
            schema_overrides={ID_COLUMN: pl.String, TEXT_COLUMN: pl.String},
        )
    except pl.exceptions.PolarsError as exc:
        raise EmbedError(f"could not read {ID_COLUMN} and {TEXT_COLUMN} from {path}: {exc}") from exc
    if df[ID_COLUMN].null_count():
        raise EmbedError(f"{ID_COLUMN} has missing values")
    if df[ID_COLUMN].n_unique() != df.height:
        raise EmbedError(f"{ID_COLUMN} is not unique")
    bad = df.filter(pl.col(ID_COLUMN).str.len_chars() != ID_LENGTH)
    if bad.height:
        raise EmbedError(f"{bad.height} {ID_COLUMN} values are not {ID_LENGTH} characters long, e.g. {bad[ID_COLUMN][0]!r}")
    return df.sort(ID_COLUMN)


def texts_sha256(texts: list[str]) -> str:
    """Order-sensitive hash of a list of strings (each one length-prefixed, so ('ab','c') != ('a','bc'))."""
    h = hashlib.sha256()
    for text in texts:
        data = text.encode("utf-8")
        h.update(len(data).to_bytes(8, "big"))
        h.update(data)
    return h.hexdigest()


class TextTable:
    """Unique normalised texts, the article -> text mapping, and counts."""

    def __init__(self, texts: list[str], mapping: pl.DataFrame, stats: dict):
        self.texts = texts
        self.mapping = mapping
        self.stats = stats
        self.texts_sha256 = texts_sha256(texts)


def prepare_texts(articles: pl.DataFrame, limit: int | None = None) -> TextTable:
    """Apply the text rule. ``limit`` keeps only the first N articles (by article_id): for trial runs."""
    if limit is not None:
        if not isinstance(limit, int) or isinstance(limit, bool) or limit < 1:
            raise EmbedError(f"limit must be a positive integer, got {limit!r}")
        articles = articles.sort(ID_COLUMN).head(limit)
    ids = articles[ID_COLUMN].to_list()
    raw = articles[TEXT_COLUMN].to_list()
    norm = [normalize_text(v) for v in raw]
    unique = sorted({t for t in norm if t is not None})
    index = {t: i for i, t in enumerate(unique)}
    text_id = [index[t] if t is not None else None for t in norm]
    mapping = pl.DataFrame(
        {ID_COLUMN: ids, "text_id": text_id, "has_text": [t is not None for t in norm]},
        schema={ID_COLUMN: pl.String, "text_id": pl.Int32, "has_text": pl.Boolean},
    )
    raw_usable = [v for v, t in zip(raw, norm) if t is not None]
    lengths = np.array([len(t) for t in unique]) if unique else np.array([0])
    counts: dict[int, int] = {}
    for i in text_id:
        if i is not None:
            counts[i] = counts.get(i, 0) + 1
    stats = {
        "n_articles": len(ids),
        "n_missing": sum(t is None for t in norm),
        "n_with_text": sum(t is not None for t in norm),
        "n_unique_raw": len(set(raw_usable)),
        "n_unique": len(unique),
        "n_changed_by_normalisation": sum(1 for v, t in zip(raw, norm) if t is not None and v != t),
        "max_articles_sharing_a_text": max(counts.values()) if counts else 0,
        "chars_min": int(lengths.min()),
        "chars_median": float(np.median(lengths)),
        "chars_p95": float(np.percentile(lengths, 95)),
        "chars_max": int(lengths.max()),
    }
    return TextTable(unique, mapping, stats)


def token_stats(lengths: np.ndarray, max_seq_length: int) -> dict:
    lengths = np.asarray(lengths)
    if lengths.size == 0:
        return {"n_texts": 0, "max_seq_length": max_seq_length, "n_truncated": 0, "share_truncated": 0.0,
                "tokens_median": 0.0, "tokens_p95": 0.0, "tokens_max": 0}
    cut = int((lengths > max_seq_length).sum())
    return {
        "n_texts": int(lengths.size),
        "max_seq_length": int(max_seq_length),
        "n_truncated": cut,
        "share_truncated": cut / lengths.size,
        "tokens_median": float(np.median(lengths)),
        "tokens_p95": float(np.percentile(lengths, 95)),
        "tokens_max": int(lengths.max()),
    }


# ---------------------------------------------------------------------------------------------
# the encoder
# ---------------------------------------------------------------------------------------------


class SentenceTransformerEncoder:
    """Thin wrapper around sentence-transformers (imported only when used)."""

    def __init__(self, model_name: str = MODEL_NAME, revision: str | None = None, device: str = "cpu"):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise EmbedError("sentence-transformers is not installed; run: python -m pip install sentence-transformers") from exc
        self.model_name = model_name
        self.requested_revision = revision
        kwargs = {"device": device}
        if revision:
            kwargs["revision"] = revision
        self.model = SentenceTransformer(model_name, **kwargs)
        self.max_seq_length = int(self.model.max_seq_length)
        self.dim = int(self.encode(["probe"], 1).shape[1])

    def encode(self, texts, batch_size: int) -> np.ndarray:
        out = self.model.encode(
            list(texts), batch_size=batch_size, show_progress_bar=False, convert_to_numpy=True, normalize_embeddings=True
        )
        return np.asarray(out, dtype=np.float32)

    def token_lengths(self, texts) -> np.ndarray:
        ids = self.model.tokenizer(list(texts), add_special_tokens=True, truncation=False, padding=False)["input_ids"]
        return np.array([len(x) for x in ids], dtype=np.int64)

    def info(self) -> dict:
        from importlib import metadata

        versions = {}
        for pkg in ("sentence-transformers", "torch", "transformers", "huggingface-hub", "numpy"):
            try:
                versions[pkg] = metadata.version(pkg)
            except metadata.PackageNotFoundError:
                versions[pkg] = None
        resolved = None
        try:  # needs the network; the manifest simply records null if it cannot be asked
            from huggingface_hub import HfApi

            resolved = HfApi().model_info(self.model_name, revision=self.requested_revision).sha
        except Exception:  # noqa: BLE001 - any failure just means the revision is not recorded
            resolved = None
        return {
            "name": self.model_name,
            "requested_revision": self.requested_revision,
            "resolved_revision": resolved,
            "max_seq_length": self.max_seq_length,
            "dim": self.dim,
            "normalized": True,
            "versions": versions,
        }


# ---------------------------------------------------------------------------------------------
# embedding with resumable chunks
# ---------------------------------------------------------------------------------------------


def sha256_file(path: Path, chunk: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def _save_npy_atomic(path: Path, array: np.ndarray) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        np.save(f, array)
    os.replace(tmp, path)


def _write_json_atomic(path: Path, payload: dict) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def _valid_chunk(path: Path, n: int, dim: int) -> np.ndarray | None:
    try:
        arr = np.load(path, allow_pickle=False)
    except (OSError, ValueError):
        return None
    if arr.shape != (n, dim) or arr.dtype != np.float32 or not np.isfinite(arr).all():
        return None
    return arr


def embed_all(texts, encoder, work_dir: Path, batch_size: int = 64, chunk_size: int = 2048, progress=None) -> np.ndarray:
    """Embed ``texts`` in chunks saved to ``work_dir``; chunks already there are reused (resume)."""
    for name, value in (("batch_size", batch_size), ("chunk_size", chunk_size)):
        if not isinstance(value, int) or isinstance(value, bool) or value < 1:
            raise EmbedError(f"{name} must be a positive integer, got {value!r}")
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    plan = {"texts_sha256": texts_sha256(list(texts)), "n_texts": len(texts), "chunk_size": chunk_size,
            "model": encoder.model_name, "dim": encoder.dim}
    plan_path = work_dir / "plan.json"
    if plan_path.exists():
        if json.loads(plan_path.read_text(encoding="utf-8")) != plan:
            raise EmbedError(f"{work_dir} holds unfinished work for different texts or settings; use --overwrite to start again")
    else:
        _write_json_atomic(plan_path, plan)

    parts = []
    n_chunks = -(-len(texts) // chunk_size)
    started, encoded = time.perf_counter(), 0
    for i in range(n_chunks):
        lo, hi = i * chunk_size, min(len(texts), (i + 1) * chunk_size)
        path = work_dir / f"chunk_{i:05d}.npy"
        arr = _valid_chunk(path, hi - lo, encoder.dim) if path.exists() else None
        if arr is None:
            arr = np.asarray(encoder.encode(texts[lo:hi], batch_size), dtype=np.float32)
            if arr.shape != (hi - lo, encoder.dim):
                raise EmbedError(f"encoder returned shape {arr.shape}, expected {(hi - lo, encoder.dim)}")
            _save_npy_atomic(path, arr)
            encoded += hi - lo
        parts.append(arr)
        if progress:
            rate = encoded / max(1e-9, time.perf_counter() - started)
            progress(i + 1, n_chunks, hi, len(texts), rate)
    return np.concatenate(parts, axis=0) if parts else np.zeros((0, encoder.dim), dtype=np.float32)


# ---------------------------------------------------------------------------------------------
# checks that need the encoder, and human-readable examples
# ---------------------------------------------------------------------------------------------


def alignment_check(texts: list[str], emb: np.ndarray, encoder, k: int = 16, seed: int = 0) -> dict:
    """Re-embed a few texts one at a time and compare with the stored rows: catches misaligned rows."""
    n = len(texts)
    if n == 0:
        return {"name": "alignment_spot_check", "ok": True, "detail": "no texts to check"}
    picks = sorted({0, n - 1, *random.Random(seed).sample(range(n), min(k, n))})
    worst = 0.0
    for i in picks:
        one = encoder.encode([texts[i]], 1)[0]
        worst = max(worst, float(np.abs(one - emb[i]).max()))
    return {"name": "alignment_spot_check", "ok": worst < ALIGNMENT_TOLERANCE,
            "detail": f"{len(picks)} texts re-embedded one at a time; largest difference to the stored row {worst:.2e} (limit {ALIGNMENT_TOLERANCE:g})"}


def neighbour_examples(texts: list[str], emb: np.ndarray, k: int = 3, seed: int = 1) -> list[dict]:
    """For a few texts, the most similar other text: a human sanity check, not a pass/fail test."""
    n = len(texts)
    if n < 2:
        return []
    out = []
    for i in sorted(random.Random(seed).sample(range(n), min(k, n))):
        sims = emb @ emb[i]
        sims[i] = -np.inf
        j = int(np.argmax(sims))
        out.append({"text": texts[i], "nearest": texts[j], "cosine": float(sims[j])})
    return out


# ---------------------------------------------------------------------------------------------
# writing the output
# ---------------------------------------------------------------------------------------------


def _write_parquet_atomic(frame: pl.DataFrame, path: Path) -> None:
    tmp = path.with_name(path.name + ".tmp")
    frame.write_parquet(tmp, compression="zstd")
    os.replace(tmp, path)


def build_output(
    table: TextTable,
    encoder,
    output_dir: Path,
    articles_csv: Path,
    limit: int | None = None,
    batch_size: int = 64,
    chunk_size: int = 2048,
    overwrite: bool = False,
    progress=None,
) -> dict:
    """Embed the unique texts and write texts, mapping, embeddings and (last) the manifest."""
    output_dir = Path(output_dir)
    manifest_path = output_dir / MANIFEST_FILE
    existing = [p for p in [*(output_dir / f for f in OUTPUT_FILES), manifest_path] if p.exists()]
    if existing and not overwrite:
        raise EmbedError(f"{output_dir} already holds embedding files ({existing[0].name}, ...); use --overwrite to replace them")
    if overwrite:
        for p in existing:
            p.unlink()
        shutil.rmtree(output_dir / WORK_DIR, ignore_errors=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    if not table.texts:
        raise EmbedError("there are no texts to embed")

    emb = embed_all(table.texts, encoder, output_dir / WORK_DIR, batch_size, chunk_size, progress)
    lengths = encoder.token_lengths(table.texts) if hasattr(encoder, "token_lengths") else None
    tokens = token_stats(lengths, encoder.max_seq_length) if lengths is not None else None

    texts_frame = pl.DataFrame(
        {"text_id": list(range(len(table.texts))), "text": table.texts, "n_chars": [len(t) for t in table.texts]},
        schema={"text_id": pl.Int32, "text": pl.String, "n_chars": pl.Int32},
    )
    _write_parquet_atomic(texts_frame, output_dir / TEXTS_FILE)
    _write_parquet_atomic(table.mapping, output_dir / MAP_FILE)
    _save_npy_atomic(output_dir / EMB_FILE, emb)

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": encoder.info() if hasattr(encoder, "info") else {"name": encoder.model_name, "dim": encoder.dim,
                                                                  "max_seq_length": encoder.max_seq_length},
        "source": {"file": Path(articles_csv).name, "sha256": sha256_file(articles_csv), "bytes": Path(articles_csv).stat().st_size,
                   "text_column": TEXT_COLUMN, "limit": limit},
        "missing_rule": MISSING_RULE,
        "counts": table.stats,
        "texts_sha256": table.texts_sha256,
        "tokens": tokens,
        "embedding": {"shape": list(emb.shape), "dtype": str(emb.dtype)},
        "files": {name: {"bytes": (output_dir / name).stat().st_size, "sha256": sha256_file(output_dir / name)} for name in OUTPUT_FILES},
    }
    _write_json_atomic(manifest_path, manifest)  # last: a manifest means the files are complete
    shutil.rmtree(output_dir / WORK_DIR, ignore_errors=True)
    return manifest


# ---------------------------------------------------------------------------------------------
# verification (no model needed)
# ---------------------------------------------------------------------------------------------


REQUIRED_MANIFEST_KEYS = ("schema_version", "model", "source", "counts", "texts_sha256", "embedding", "files")


def verify_output(output_dir: Path, articles_csv: Path) -> list[dict]:
    output_dir = Path(output_dir)
    checks: list[dict] = []

    def add(name: str, ok: bool, detail: str) -> None:
        checks.append({"name": name, "ok": bool(ok), "detail": detail})

    manifest_path = output_dir / MANIFEST_FILE
    try:
        m = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        add("manifest_readable", False, f"{manifest_path}: {type(exc).__name__}: {exc}")
        return checks
    missing = [k for k in REQUIRED_MANIFEST_KEYS if k not in m]
    add("manifest_readable", not missing and m.get("schema_version") == SCHEMA_VERSION,
        f"schema_version {m.get('schema_version')}, missing keys {missing}")
    if missing:
        return checks

    bad = []
    for name in OUTPUT_FILES:
        p, entry = output_dir / name, m["files"].get(name)
        if entry is None or not p.is_file() or p.stat().st_size != entry["bytes"] or sha256_file(p) != entry["sha256"]:
            bad.append(name)
    add("files_sha256", not bad, f"{len(bad)} of {len(OUTPUT_FILES)} output files missing or different from the manifest {bad}")
    if bad:
        return checks

    texts_frame, mapping = pl.read_parquet(output_dir / TEXTS_FILE), pl.read_parquet(output_dir / MAP_FILE)
    emb = np.load(output_dir / EMB_FILE, allow_pickle=False)
    texts = texts_frame["text"].to_list()
    add("embedding_shape", emb.ndim == 2 and emb.shape == (len(texts), m["model"]["dim"]) and emb.dtype == np.float32
        and list(emb.shape) == m["embedding"]["shape"],
        f"embeddings {emb.shape} {emb.dtype}; {len(texts):,} texts x dim {m['model']['dim']}")
    add("text_ids_in_order", texts_frame["text_id"].to_list() == list(range(len(texts))),
        "text_id equals the row position in texts.parquet")
    finite = bool(np.isfinite(emb).all())
    add("embeddings_finite", finite, "no NaN or infinite values" if finite else "NaN or infinite values found")
    if finite and emb.size:
        norms = np.linalg.norm(emb.astype(np.float64), axis=1)
        worst = float(np.abs(norms - 1.0).max())
        add("embeddings_unit_length", worst < UNIT_NORM_TOLERANCE, f"largest |length - 1| = {worst:.2e} (limit {UNIT_NORM_TOLERANCE:g})")
        zero_rows = int((norms == 0).sum())
        add("no_zero_vectors", zero_rows == 0, f"{zero_rows} all-zero embedding rows")
        dup = len(texts) - len({row.tobytes() for row in emb})
        add("duplicate_rows_info", True, f"{dup} embedding rows equal another row (texts that differ only after the token limit can collide)")

    try:
        rebuilt = prepare_texts(read_articles(articles_csv), m["source"].get("limit"))
    except EmbedError as exc:
        add("source_readable", False, str(exc))
        return checks
    add("source_file_unchanged", sha256_file(Path(articles_csv)) == m["source"]["sha256"],
        "articles.csv is the file the embeddings were built from")
    add("texts_match_source", rebuilt.texts == texts and rebuilt.texts_sha256 == m["texts_sha256"],
        f"{len(texts):,} stored texts equal the texts rebuilt from articles.csv with today's text rule")
    add("mapping_matches_source", mapping.equals(rebuilt.mapping),
        f"{mapping.height:,} article rows: ids, text_id and has_text equal the rebuild")
    flag_ok = mapping.filter(pl.col("has_text") != pl.col("text_id").is_not_null()).height == 0
    n_missing = mapping.filter(~pl.col("has_text")).height
    add("missing_rule", flag_ok and n_missing == m["counts"]["n_missing"],
        f"{n_missing:,} articles without text have has_text False and text_id null; manifest says {m['counts']['n_missing']:,}")
    in_range = mapping.filter(pl.col("text_id").is_not_null() & ((pl.col("text_id") < 0) | (pl.col("text_id") >= len(texts)))).height == 0
    add("text_ids_in_range", in_range, "every text_id points at a stored text")

    stray = sorted(p.name for p in output_dir.iterdir() if p.name not in {*OUTPUT_FILES, MANIFEST_FILE})
    add("no_unlisted_files", not stray, f"unlisted files: {stray}" if stray else "no unlisted files")
    return checks


# ---------------------------------------------------------------------------------------------
# reports and command line
# ---------------------------------------------------------------------------------------------


def _fmt_stats(stats: dict) -> list[str]:
    return [
        f"articles                : {stats['n_articles']:,}",
        f"missing or blank text   : {stats['n_missing']:,} ({100 * stats['n_missing'] / max(1, stats['n_articles']):.3f}%)  -> has_text False, no embedding",
        f"with text               : {stats['n_with_text']:,}",
        f"unique texts (raw)      : {stats['n_unique_raw']:,}",
        f"unique texts (normalised): {stats['n_unique']:,}  <- number of embeddings",
        f"changed by normalisation: {stats['n_changed_by_normalisation']:,} articles had extra whitespace trimmed or collapsed",
        f"most shared text        : {stats['max_articles_sharing_a_text']:,} articles",
        f"characters per text     : min {stats['chars_min']}, median {stats['chars_median']:.0f}, p95 {stats['chars_p95']:.0f}, max {stats['chars_max']}",
    ]


def _fmt_tokens(t: dict | None) -> list[str]:
    if not t:
        return []
    return [f"model token limit      : {t['max_seq_length']}",
            f"tokens per text        : median {t['tokens_median']:.0f}, p95 {t['tokens_p95']:.0f}, max {t['tokens_max']}",
            f"texts cut by the limit : {t['n_truncated']:,} of {t['n_texts']:,} ({100 * t['share_truncated']:.2f}%)"]


def prepare_checks(table: TextTable) -> list[dict]:
    s = table.stats
    return [
        {"name": "counts_add_up", "ok": s["n_missing"] + s["n_with_text"] == s["n_articles"] == table.mapping.height,
         "detail": f"{s['n_missing']:,} missing + {s['n_with_text']:,} with text = {s['n_articles']:,} articles"},
        {"name": "unique_texts_bounded", "ok": s["n_unique"] <= s["n_unique_raw"] <= s["n_with_text"],
         "detail": f"{s['n_unique']:,} normalised <= {s['n_unique_raw']:,} raw <= {s['n_with_text']:,} articles with text"},
        {"name": "normalisation_is_stable", "ok": all(normalize_text(t) == t for t in table.texts),
         "detail": "normalising a stored text changes nothing"},
        {"name": "text_ids_complete", "ok": set(table.mapping["text_id"].drop_nulls().to_list()) == set(range(len(table.texts))),
         "detail": "every unique text is used by at least one article, and by no id outside the list"},
    ]


def format_checks(checks: list[dict]) -> list[str]:
    return [f"  [{'OK' if c['ok'] else 'FAIL'}] {c['name']}: {c['detail']}" for c in checks] + \
           ["", "RESULT: all checks passed" if all(c["ok"] for c in checks) else "RESULT: CHECKS FAILED"]


def format_prepare_report(table: TextTable, checks: list[dict], tokens: dict | None, source: Path) -> str:
    lines = [f"===== article texts ({source}) =====", *_fmt_stats(table.stats), *_fmt_tokens(tokens),
             "", f"text rule: {MISSING_RULE}", "", "checks:", *format_checks(checks)]
    return "\n".join(lines)


def format_build_report(manifest: dict, output_dir: Path, checks: list[dict], examples: list[dict]) -> str:
    mo = manifest["model"]
    lines = [f"===== text embeddings built: {output_dir} =====",
             f"model          : {mo['name']} (revision {mo.get('resolved_revision') or 'not recorded'})",
             f"embedding      : {tuple(manifest['embedding']['shape'])} {manifest['embedding']['dtype']}, unit length",
             *_fmt_stats(manifest["counts"]), *_fmt_tokens(manifest.get("tokens")),
             f"versions       : {mo.get('versions')}", ""]
    if examples:
        lines.append("nearest-neighbour examples (should read as similar articles):")
        for e in examples:
            lines += [f"  {e['text'][:110]}", f"    -> {e['nearest'][:110]}  (cosine {e['cosine']:.3f})"]
        lines.append("")
    lines += ["checks:", *format_checks(checks)]
    return "\n".join(lines)


def articles_path(args) -> Path:
    if args.articles_csv:
        return Path(args.articles_csv)
    try:
        local = yaml.safe_load(Path(args.config).read_text(encoding="utf-8")) or {}
    except OSError as exc:
        raise EmbedError(f"cannot read {args.config}: {exc}; or pass --articles-csv") from exc
    raw = local.get("raw_data_dir")
    if not raw:
        raise EmbedError(f"raw_data_dir is not set in {args.config}")
    return Path(raw) / ARTICLES_FILE


def main(argv: list[str] | None = None, encoder_factory=None) -> int:
    parser = argparse.ArgumentParser(
        description="Prepare (default dry run), embed (--embed) or verify (--verify) the article description embeddings. "
        "Exit 0 = all checks passed, 1 = a check failed, 2 = could not run."
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_LOCAL_CONFIG)
    parser.add_argument("--articles-csv", type=Path, help="Default: <raw_data_dir from configs/local.yaml>/articles.csv.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--model", default=MODEL_NAME)
    parser.add_argument("--revision", help="Pin a model revision (commit hash).")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--chunk-size", type=int, default=2048)
    parser.add_argument("--limit", type=int, help="Trial run on the first N articles; needs a non-default --output-dir.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--tokens", action="store_true", help="Dry run plus token lengths (loads the model, no embedding).")
    mode.add_argument("--embed", action="store_true", help="Embed the unique texts and write the output.")
    mode.add_argument("--verify", action="store_true", help="Verify an existing output against articles.csv (no model needed).")
    parser.add_argument("--overwrite", action="store_true", help="With --embed: replace an existing output.")
    args = parser.parse_args(argv)
    factory = encoder_factory or (lambda: SentenceTransformerEncoder(args.model, args.revision, args.device))

    try:
        source = articles_path(args)
        if args.limit is not None and Path(args.output_dir) == DEFAULT_OUTPUT_DIR and (args.embed or args.verify):
            raise EmbedError("--limit makes a trial output; give it its own --output-dir so it cannot be taken for the real one")
        if args.verify:
            manifest_path = Path(args.output_dir) / MANIFEST_FILE
            if not manifest_path.exists():
                raise EmbedError(f"no embedding manifest at {manifest_path}")
            checks = verify_output(args.output_dir, source)
            texts = pl.read_parquet(Path(args.output_dir) / TEXTS_FILE)["text"].to_list() if all(c["ok"] for c in checks) else []
            examples = neighbour_examples(texts, np.load(Path(args.output_dir) / EMB_FILE)) if texts else []
            print(f"===== embedding verification: {manifest_path} =====\n\nchecks:")
            print("\n".join(format_checks(checks)))
            if examples:
                print("\nnearest-neighbour examples (should read as similar articles):")
                for e in examples:
                    print(f"  {e['text'][:110]}\n    -> {e['nearest'][:110]}  (cosine {e['cosine']:.3f})")
            return 0 if all(c["ok"] for c in checks) else 1

        table = prepare_texts(read_articles(source), args.limit)
        checks = prepare_checks(table)
        if not args.embed:
            tokens = None
            if args.tokens:
                encoder = factory()
                tokens = token_stats(encoder.token_lengths(table.texts), encoder.max_seq_length)
            print(format_prepare_report(table, checks, tokens, source))
            return 0 if all(c["ok"] for c in checks) else 1
        if not all(c["ok"] for c in checks):
            print(format_prepare_report(table, checks, None, source))
            return 1

        encoder = factory()

        def progress(i, n, done, total, rate):
            print(f"  chunk {i:>3}/{n}  {done:>7,}/{total:,} texts  {rate:,.0f} texts/s encoded this run", flush=True)

        manifest = build_output(table, encoder, args.output_dir, source, args.limit, args.batch_size, args.chunk_size,
                                args.overwrite, progress)
        checks = verify_output(args.output_dir, source)
        emb = np.load(Path(args.output_dir) / EMB_FILE)
        checks.append(alignment_check(table.texts, emb, encoder))
        print()
        print(format_build_report(manifest, args.output_dir, checks, neighbour_examples(table.texts, emb)))
        return 0 if all(c["ok"] for c in checks) else 1
    except (EmbedError, OSError, ValueError) as exc:
        print(f"could not run: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
