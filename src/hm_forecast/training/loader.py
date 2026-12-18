"""Batch loader for the quantile model (Stage 6, step 4).

What one batch holds (every array has the same first dimension B = number of article-origins):

    features    (B, F)   float32  the 16 history features, transformed (see ``FEATURE_RULES``)
    cats        (B, 11)  int32    attribute codes, 0 = unknown (article_attributes.CATEGORICAL_COLUMNS)
    text_index  (B,)     int32    0 = no text, otherwise text_id + 1 (a row of the text matrix)
    text        (B, dim) float32  the sentence vector (zeros when there is no text); None if ``with_text=False``
    calendar    (B, 7, 5) int32   weekday, day_of_month, month, iso_week, days_since_data_start of each target day
    target      (B, 7)   float32  purchase-event counts for forecast days 1 .. 7
    origin_index (B,)    int32    position of the row's origin in ``loader.origins``
    article_idx  (B,)    int32    position of the row's article in ``loader.article_ids``

Rules that keep it honest:
  * only the ``train`` and ``validation`` splits can be loaded; the locked test split is refused (D-011);
  * every origin file is checked against its SHA-256 before use, and every origin must belong to the split;
  * features come from the origin files only (history up to the origin); attributes and text carry no sales;
  * the order of rows is a pure function of (seed, epoch): the same settings give the same batches after a
    restart, and ``iter_epoch(epoch, skip_batches=k)`` continues exactly where an interrupted epoch stopped;
  * rows are shuffled inside a chunk of ``origins_per_chunk`` origins and a batch never spans two chunks.

Run ``python -m hm_forecast.training.loader --split validation`` to check all of this on the real data.
Exit codes: 0 = all checks passed, 1 = a check failed, 2 = could not run.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import yaml

from hm_forecast.data import canonical, splits
from hm_forecast.features import article_attributes as aa
from hm_forecast.features import origin_dataset as ds
from hm_forecast.text import embed_texts as et

ALLOWED_SPLITS = ("train", "validation")
CALENDAR_FEATURES = ("weekday", "day_of_month", "month", "iso_week", "days_since_data_start")
CATEGORICAL_COLUMNS = aa.CATEGORICAL_COLUMNS

FEATURE_RULES = (
    "sum_<w>, mean_<w>, days_since_last_sale, days_since_first_sale: log1p(x)",
    "sum_change_<w>: sign(x) * log1p(|x|)",
    "observed_days_<w>: x / w (share of the window that was observed)",
    "zero_share_<w>, unknown_age: unchanged (unknown_age as 0/1)",
)


class LoaderError(Exception):
    """The loader could not be set up or a batch could not be built."""


# ---------------------------------------------------------------------------------------------
# feature transform (one polars version, one independent pure-Python version for the checks)
# ---------------------------------------------------------------------------------------------


def _window_of(name: str) -> int:
    return int(name.rsplit("_", 1)[1])


def feature_kind(name: str) -> str:
    if name.startswith(("sum_change_",)):
        return "signed_log"
    if name.startswith(("sum_", "mean_")) or name in ("days_since_last_sale", "days_since_first_sale"):
        return "log"
    if name.startswith("observed_days_"):
        return "share_of_window"
    if name.startswith("zero_share_") or name == "unknown_age":
        return "plain"
    raise LoaderError(f"no transform rule for the feature {name!r}")


def transform_features(frame: pl.DataFrame, feature_names: list[str]) -> np.ndarray:
    """(n_rows, F) float32 matrix, columns in ``feature_names`` order."""
    exprs = []
    for name in feature_names:
        c = pl.col(name).cast(pl.Float64)
        kind = feature_kind(name)
        if kind == "log":
            e = c.log1p()
        elif kind == "signed_log":
            e = c.sign() * c.abs().log1p()
        elif kind == "share_of_window":
            e = c / _window_of(name)
        else:
            e = c
        exprs.append(e.cast(pl.Float32).alias(name))
    return frame.select(exprs).to_numpy().astype(np.float32, copy=False)


def reference_feature_value(name: str, value) -> float:
    """The same transform written separately, for one value (used only by the checks)."""
    x = float(value)
    kind = feature_kind(name)
    if kind == "log":
        return math.log1p(x)
    if kind == "signed_log":
        return math.copysign(math.log1p(abs(x)), x) if x != 0 else 0.0
    if kind == "share_of_window":
        return x / _window_of(name)
    return x


# ---------------------------------------------------------------------------------------------
# batches
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Batch:
    origin_index: np.ndarray
    article_idx: np.ndarray
    features: np.ndarray
    cats: np.ndarray
    text_index: np.ndarray
    text: np.ndarray | None
    calendar: np.ndarray
    target: np.ndarray

    def __len__(self) -> int:
        return int(self.target.shape[0])

    def arrays(self) -> dict[str, np.ndarray]:
        out = {k: getattr(self, k) for k in ("origin_index", "article_idx", "features", "cats", "text_index", "calendar", "target")}
        if self.text is not None:
            out["text"] = self.text
        return out

    def digest(self) -> str:
        h = hashlib.sha256()
        for k, v in self.arrays().items():
            h.update(k.encode())
            h.update(np.ascontiguousarray(v).tobytes())
        return h.hexdigest()


# ---------------------------------------------------------------------------------------------
# the loader
# ---------------------------------------------------------------------------------------------


def _read_json(path: Path) -> dict:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise LoaderError(f"cannot read {path}: {exc}") from exc


def _check_file(path: Path, entry: dict, label: str) -> None:
    if not path.is_file() or path.stat().st_size != entry["bytes"] or et.sha256_file(path) != entry["sha256"]:
        raise LoaderError(f"{label} is missing or differs from its manifest (size or SHA-256)")


class OriginLoader:
    """Deterministic batches over the origins of one split (``train`` or ``validation``)."""

    def __init__(
        self,
        cfg: dict,
        dataset_dir: Path,
        attributes_dir: Path,
        embeddings_dir: Path,
        split: str,
        *,
        every: int = 1,
        origins: list[date] | None = None,
        batch_size: int = 1024,
        shuffle: bool = True,
        seed: int = 0,
        origins_per_chunk: int = 4,
        with_text: bool = True,
    ):
        if split == splits.LOCKED_SPLIT:
            raise splits.SplitLockedError("the test split is locked (D-011); it cannot be loaded for training or tuning")
        if split not in ALLOWED_SPLITS:
            raise LoaderError(f"split must be one of {ALLOWED_SPLITS}, got {split!r}")
        for name, v in (("batch_size", batch_size), ("origins_per_chunk", origins_per_chunk), ("every", every)):
            if not isinstance(v, int) or isinstance(v, bool) or v < 1:
                raise LoaderError(f"{name} must be a positive integer, got {v!r}")
        self.cfg, self.split, self.batch_size, self.shuffle = cfg, split, batch_size, bool(shuffle)
        self.seed, self.origins_per_chunk, self.with_text = int(seed), origins_per_chunk, bool(with_text)
        self.dataset_dir, self.attributes_dir, self.embeddings_dir = Path(dataset_dir), Path(attributes_dir), Path(embeddings_dir)

        self._load_dataset_manifest(every, origins)
        self._load_attributes()
        self._load_calendar()
        self._plan_cache: dict[int, list[tuple[list[int], int]]] = {}

    # ------------------------------------------------------------------ set-up

    def _load_dataset_manifest(self, every: int, origins: list[date] | None) -> None:
        self.manifest_path = self.dataset_dir / ds.MANIFEST_FILE
        m = _read_json(self.manifest_path)
        if m.get("split") != self.split:
            raise LoaderError(f"{self.manifest_path} holds the {m.get('split')!r} split, not {self.split!r}")
        if m.get("split_definition_sha256") != splits.definition_sha256(self.cfg):
            raise LoaderError("the dataset was built with a different split definition than the current config")
        if m.get("horizon_days") != self.cfg["horizon_days"]:
            raise LoaderError(f"the dataset has horizon {m.get('horizon_days')}, the config has {self.cfg['horizon_days']}")
        entries = {e["origin"]: e for e in m["files"]}
        all_origins = [date.fromisoformat(o) for o in m["origins"]]
        stray = [o for o in all_origins if splits.assign_origin(self.cfg, o) != self.split]
        if stray:
            raise LoaderError(f"{len(stray)} origins in the dataset are not in the {self.split} split (first: {stray[0]}); refusing to load")
        if sorted(entries) != sorted(o.isoformat() for o in all_origins):
            raise LoaderError("the dataset manifest lists origins and files that do not match")
        if origins is None:
            chosen = all_origins[::every]
        else:
            chosen = sorted(set(origins))
            missing = [o for o in chosen if o not in set(all_origins)]
            if missing:
                raise LoaderError(f"origin {missing[0]} is not in the dataset")
        if not chosen:
            raise LoaderError("no origins selected")
        self.horizon = int(m["horizon_days"])
        self.windows = tuple(m["windows"])
        self.feature_names = list(m["feature_names"])
        self.target_names = list(m["target_names"])
        for n in self.feature_names:
            feature_kind(n)  # fails early on a feature without a rule
        self.origins: list[date] = chosen
        self.rows_per_origin = np.array([entries[o.isoformat()]["rows"] for o in chosen], dtype=np.int64)
        self.n_rows = int(self.rows_per_origin.sum())
        self.manifest = m

    def _load_attributes(self) -> None:
        am_path = self.attributes_dir / aa.MANIFEST_FILE
        am = _read_json(am_path)
        _check_file(self.attributes_dir / aa.TABLE_FILE, am["files"][aa.TABLE_FILE], f"{aa.TABLE_FILE}")
        link = aa.read_text_link(self.embeddings_dir)  # verifies the embedding files against their manifest
        if am["sources"]["text_manifest"]["sha256"] != link.manifest_sha256:
            raise LoaderError("the attribute table was built from different text embeddings than the ones in the embeddings folder")
        table = pl.read_parquet(self.attributes_dir / aa.TABLE_FILE)
        ids = table["article_id"].to_list()
        if ids != sorted(ids) or table["article_idx"].to_list() != list(range(table.height)):
            raise LoaderError("the attribute table is not sorted by article_id with article_idx = position")
        cat_cols = [f"cat_{c}" for c in CATEGORICAL_COLUMNS]
        self.article_ids: list[str] = ids
        self._ids_np = np.array(ids)
        self._cats = table.select(cat_cols).to_numpy().astype(np.int32)
        self._text_index = table["text_index"].to_numpy().astype(np.int32)
        if int(self._text_index.max()) > len(link.texts) or int(self._text_index.min()) < 0:
            raise LoaderError("text_index points outside the text matrix")
        self.text_dim = link.dim
        self.n_codes: list[int] = [int(am["counts"]["n_codes"][c]) for c in CATEGORICAL_COLUMNS]  # incl. code 0 = unknown
        if (self._cats.max(axis=0) >= np.array(self.n_codes)).any() or self._cats.min() < 0:
            raise LoaderError("an attribute code is outside the code table sizes in the attribute manifest")
        self._text_matrix = aa.read_text_matrix(self.embeddings_dir) if self.with_text else None
        self._id_index = table.select(["article_id", "article_idx"])

    def _load_calendar(self) -> None:
        entry = self.manifest["calendar"]
        _check_file(self.dataset_dir / entry["file"], entry, entry["file"])
        cal = pl.read_parquet(self.dataset_dir / entry["file"])
        self._calendar: dict[date, np.ndarray] = {}
        step = timedelta(days=1)
        for origin in self.origins:
            part = cal.filter(pl.col("origin") == origin).sort("horizon_step")
            if part["horizon_step"].to_list() != list(range(1, self.horizon + 1)):
                raise LoaderError(f"calendar for {origin} does not have steps 1..{self.horizon}")
            if part["date"].to_list() != [origin + step * s for s in range(1, self.horizon + 1)]:
                raise LoaderError(f"calendar dates for {origin} are not origin + 1 .. origin + {self.horizon}")
            self._calendar[origin] = part.select(list(CALENDAR_FEATURES)).to_numpy().astype(np.int32)

    # ------------------------------------------------------------------ plan

    def _plan(self, epoch: int) -> list[tuple[list[int], int]]:
        """Chunks of this epoch: (positions of the origins in ``self.origins``, rows in the chunk)."""
        if epoch not in self._plan_cache:
            n = len(self.origins)
            order = np.random.default_rng([self.seed, int(epoch), 0]).permutation(n) if self.shuffle else np.arange(n)
            k = self.origins_per_chunk
            chunks = [[int(i) for i in order[s : s + k]] for s in range(0, n, k)]
            self._plan_cache = {epoch: [(c, int(self.rows_per_origin[c].sum())) for c in chunks]}
        return self._plan_cache[epoch]

    def batches_per_epoch(self, epoch: int = 0) -> int:
        return sum(-(-rows // self.batch_size) for _, rows in self._plan(epoch))

    def __len__(self) -> int:
        return self.batches_per_epoch(0)

    # ------------------------------------------------------------------ reading

    def _load_chunk(self, positions: list[int]) -> dict[str, np.ndarray]:
        frames = []
        for p in positions:
            f = ds.read_origin_verified(self.manifest_path, self.origins[p])
            frames.append(f.with_columns(pl.lit(p, dtype=pl.Int32).alias("_origin_index")))
        frame = pl.concat(frames)
        joined = frame.join(self._id_index, on="article_id", how="left", maintain_order="left")
        if joined["article_idx"].null_count():
            bad = joined.filter(pl.col("article_idx").is_null())["article_id"][0]
            raise LoaderError(f"article {bad} is in an origin file but not in the attribute table")
        expected_rows = int(sum(self.rows_per_origin[p] for p in positions))
        if joined.height != expected_rows:
            raise LoaderError(f"chunk of origins {[str(self.origins[p]) for p in positions]} has {joined.height:,} rows, expected {expected_rows:,}")
        art = joined["article_idx"].to_numpy().astype(np.int32)
        features = transform_features(joined, self.feature_names)
        if not np.isfinite(features).all():
            raise LoaderError("a transformed feature is NaN or infinite")
        origin_index = joined["_origin_index"].to_numpy().astype(np.int32)
        cal_by_pos = {p: self._calendar[self.origins[p]] for p in positions}
        calendar = np.empty((len(joined), self.horizon, len(CALENDAR_FEATURES)), dtype=np.int32)
        for p in positions:
            calendar[origin_index == p] = cal_by_pos[p]
        target = joined.select(self.target_names).to_numpy().astype(np.float32)
        return {
            "origin_index": origin_index,
            "article_idx": art,
            "features": features,
            "cats": self._cats[art],
            "text_index": self._text_index[art],
            "calendar": calendar,
            "target": target,
        }

    def _make_batch(self, chunk: dict[str, np.ndarray], rows: np.ndarray) -> Batch:
        text_index = chunk["text_index"][rows]
        return Batch(
            origin_index=chunk["origin_index"][rows],
            article_idx=chunk["article_idx"][rows],
            features=chunk["features"][rows],
            cats=chunk["cats"][rows],
            text_index=text_index,
            text=self._text_matrix[text_index] if self.with_text else None,
            calendar=chunk["calendar"][rows],
            target=chunk["target"][rows],
        )

    def iter_epoch(self, epoch: int = 0, skip_batches: int = 0):
        """Yield the batches of ``epoch``; ``skip_batches`` continues an interrupted epoch without re-reading skipped chunks."""
        if not isinstance(skip_batches, int) or skip_batches < 0:
            raise LoaderError(f"skip_batches must be a non-negative integer, got {skip_batches!r}")
        remaining = skip_batches
        for k, (positions, rows) in enumerate(self._plan(epoch)):
            n_batches = -(-rows // self.batch_size)
            if remaining >= n_batches:
                remaining -= n_batches
                continue
            chunk = self._load_chunk(positions)
            perm = np.random.default_rng([self.seed, int(epoch), 1, k]).permutation(rows) if self.shuffle else np.arange(rows)
            for j in range(remaining, n_batches):
                yield self._make_batch(chunk, perm[j * self.batch_size : (j + 1) * self.batch_size])
            remaining = 0

    def __iter__(self):
        return self.iter_epoch(0)


# ---------------------------------------------------------------------------------------------
# thin torch wrapper (torch is imported only when it is used)
# ---------------------------------------------------------------------------------------------


def to_torch(batch: Batch) -> dict:
    """Batch -> dict of torch tensors: float32 for features/text/target, int64 for codes and calendar."""
    import torch

    out = {
        "features": torch.from_numpy(np.ascontiguousarray(batch.features)),
        "target": torch.from_numpy(np.ascontiguousarray(batch.target)),
        "cats": torch.from_numpy(batch.cats.astype(np.int64)),
        "text_index": torch.from_numpy(batch.text_index.astype(np.int64)),
        "calendar": torch.from_numpy(batch.calendar.astype(np.int64)),
        "origin_index": torch.from_numpy(batch.origin_index.astype(np.int64)),
        "article_idx": torch.from_numpy(batch.article_idx.astype(np.int64)),
    }
    if batch.text is not None:
        out["text"] = torch.from_numpy(np.ascontiguousarray(batch.text))
    return out


class TorchBatches:
    """Iterable of torch batches for one epoch at a time: ``set_epoch(e)`` then ``for b in it``."""

    def __init__(self, loader: OriginLoader, epoch: int = 0, skip_batches: int = 0):
        self.loader, self.epoch, self.skip_batches = loader, epoch, skip_batches

    def set_epoch(self, epoch: int, skip_batches: int = 0) -> None:
        self.epoch, self.skip_batches = epoch, skip_batches

    def __len__(self) -> int:
        return self.loader.batches_per_epoch(self.epoch) - self.skip_batches

    def __iter__(self):
        for b in self.loader.iter_epoch(self.epoch, self.skip_batches):
            yield to_torch(b)


# ---------------------------------------------------------------------------------------------
# checks
# ---------------------------------------------------------------------------------------------


def _digest_of(batches) -> str:
    h = hashlib.sha256()
    for b in batches:
        h.update(b.digest().encode())
    return h.hexdigest()


def _take(it, n: int) -> list:
    out = []
    for b in it:
        out.append(b)
        if len(out) >= n:
            break
    return out


def run_checks(loader: OriginLoader, make_other, sample_rows: int = 300, seed: int = 0, speed_batches: int | None = None) -> tuple[list[dict], dict]:
    """Checks on a loader. ``make_other(**changes)`` builds a second loader with the same settings (plus changes)."""
    checks: list[dict] = []

    def add(name: str, ok: bool, detail: str) -> None:
        checks.append({"name": name, "ok": bool(ok), "detail": detail})

    lo = loader
    n_art = len(lo.article_ids)
    # --- origins and split ------------------------------------------------------------------
    bad = [o for o in lo.origins if splits.assign_origin(lo.cfg, o) != lo.split]
    add("origins_all_in_split", not bad and lo.split in ALLOWED_SPLITS,
        f"{len(lo.origins)} origins, all in {lo.split} ({lo.origins[0]} .. {lo.origins[-1]})" if not bad else f"{len(bad)} outside")
    try:
        make_other(split=splits.LOCKED_SPLIT)
        refused = False
    except splits.SplitLockedError:
        refused = True
    add("test_split_refused", refused, "asking for the test split raises SplitLockedError")

    # --- full pass: every row exactly once, shapes, finite -----------------------------------
    seen = []
    n_batches = 0
    rng = np.random.default_rng(seed)
    picked: list = []
    stride = max(1, lo.batches_per_epoch(0) // max(1, sample_rows // 3))  # spread the sample over the whole epoch
    shape_ok = finite_ok = True
    max_len = 0
    for b in lo.iter_epoch(0):
        n_batches += 1
        max_len = max(max_len, len(b))
        if (n_batches - 1) % stride == 0 and len(b):
            for r in rng.choice(len(b), size=min(3, len(b)), replace=False):
                picked.append((int(b.origin_index[r]), int(b.article_idx[r]), {a: v[r] for a, v in b.arrays().items()}))
        seen.append(b.origin_index.astype(np.int64) * n_art + b.article_idx)
        shape_ok &= (b.features.shape == (len(b), len(lo.feature_names)) and b.cats.shape == (len(b), len(CATEGORICAL_COLUMNS))
                     and b.calendar.shape == (len(b), lo.horizon, len(CALENDAR_FEATURES)) and b.target.shape == (len(b), lo.horizon)
                     and b.features.dtype == np.float32 and b.target.dtype == np.float32
                     and (b.text is None) == (not lo.with_text)
                     and (not lo.with_text or b.text.shape == (len(b), lo.text_dim)))
        finite_ok &= bool(np.isfinite(b.features).all() and np.isfinite(b.target).all() and (b.target >= 0).all())
    keys = np.sort(np.concatenate(seen)) if seen else np.array([], dtype=np.int64)
    expected = []
    for p, origin in enumerate(lo.origins):
        ids = ds.read_origin_verified(lo.manifest_path, origin)["article_id"].to_numpy().astype(str)
        idx = np.searchsorted(lo._ids_np, ids)
        found = (idx < n_art) & (lo._ids_np[np.minimum(idx, n_art - 1)] == ids)
        if not found.all():
            add("epoch_covers_each_row_once", False, f"{int((~found).sum())} articles of {origin} are not in the attribute table")
            break
        expected.append(p * n_art + idx.astype(np.int64))
    else:
        exp = np.sort(np.concatenate(expected))
        same = keys.shape == exp.shape and bool((keys == exp).all())
        add("epoch_covers_each_row_once", same,
            f"{len(keys):,} rows in {n_batches:,} batches, expected {len(exp):,}; "
            f"{'identical sets, no duplicates' if same else 'DIFFERENT from the origin files'}")
    add("batch_sizes", max_len <= lo.batch_size and n_batches == lo.batches_per_epoch(0),
        f"{n_batches:,} batches, largest {max_len:,} (limit {lo.batch_size:,}), plan said {lo.batches_per_epoch(0):,}")
    add("shapes_and_dtypes", shape_ok, f"features {len(lo.feature_names)}, cats {len(CATEGORICAL_COLUMNS)}, calendar {lo.horizon}x{len(CALENDAR_FEATURES)}, "
        f"text {'off' if not lo.with_text else lo.text_dim}")
    add("finite_and_nonnegative", finite_ok, "no NaN/inf in features or targets, targets >= 0")

    # --- content against the sources, written separately ---------------------------------------
    table = pl.read_parquet(lo.attributes_dir / aa.TABLE_FILE)
    attr_by_id = {r["article_id"]: r for r in table.iter_rows(named=True)}
    emb = np.load(lo.embeddings_dir / et.EMB_FILE, allow_pickle=False) if lo.with_text else None
    cal_all = pl.read_parquet(lo.dataset_dir / lo.manifest["calendar"]["file"])
    picked = picked[:sample_rows]
    problems: list[str] = []
    by_origin: dict[int, pl.DataFrame] = {}
    for p, a_idx, row in picked:
        origin = lo.origins[p]
        if p not in by_origin:
            by_origin[p] = ds.read_origin_verified(lo.manifest_path, origin)
        src = by_origin[p].filter(pl.col("article_id") == lo.article_ids[a_idx])
        if src.height != 1:
            problems.append(f"{lo.article_ids[a_idx]} not exactly once in {origin}")
            continue
        s = src.row(0, named=True)
        attr = attr_by_id[lo.article_ids[a_idx]]
        for j, n in enumerate(lo.feature_names):
            if abs(float(row["features"][j]) - reference_feature_value(n, s[n])) > 1e-5 * max(1.0, abs(reference_feature_value(n, s[n]))):
                problems.append(f"feature {n} of {lo.article_ids[a_idx]} at {origin}")
        if [int(x) for x in row["cats"]] != [attr[f"cat_{c}"] for c in CATEGORICAL_COLUMNS]:
            problems.append(f"cats of {lo.article_ids[a_idx]}")
        if int(row["text_index"]) != attr["text_index"]:
            problems.append(f"text_index of {lo.article_ids[a_idx]}")
        if lo.with_text:
            want = np.zeros(lo.text_dim, dtype=np.float32) if attr["text_index"] == 0 else emb[attr["text_index"] - 1]
            if not np.array_equal(row["text"], want):
                problems.append(f"text vector of {lo.article_ids[a_idx]}")
        if [int(x) for x in row["target"]] != [s[t] for t in lo.target_names]:
            problems.append(f"target of {lo.article_ids[a_idx]} at {origin}")
        cal = cal_all.filter(pl.col("origin") == origin).sort("horizon_step").select(list(CALENDAR_FEATURES)).to_numpy()
        if not np.array_equal(row["calendar"], cal):
            problems.append(f"calendar of {origin}")
    add("content_matches_sources", not problems and len(picked) > 0,
        f"{len(picked)} sampled rows compared with the origin files, attribute table, embeddings and calendar"
        + ("" if not problems else f"; {len(problems)} problems, first: {problems[0]}"))

    # --- restart determinism, resume, seeds -----------------------------------------------------
    n = min(12, lo.batches_per_epoch(0))
    first = _digest_of(_take(lo.iter_epoch(0), n))
    again = _digest_of(_take(make_other().iter_epoch(0), n))
    add("same_settings_same_batches_after_restart", first == again, f"first {n} batches of epoch 0 hash {first[:12]} both times" if first == again else "hashes differ")
    if lo.shuffle:
        e1 = _digest_of(_take(lo.iter_epoch(1), n))
        s1 = _digest_of(_take(make_other(seed=lo.seed + 1).iter_epoch(0), n))
        add("epoch_and_seed_change_the_order", e1 != first and s1 != first, "epoch 1 and seed+1 give different batches than epoch 0")
    else:
        add("epoch_and_seed_change_the_order", True, "shuffle is off (fixed order); not applicable")
    total = lo.batches_per_epoch(0)
    k = min(total - 1, max(1, total // 2)) if total > 1 else 0
    full_tail = _take((b for i, b in enumerate(lo.iter_epoch(0)) if i >= k), 6)
    resumed = _take(lo.iter_epoch(0, skip_batches=k), 6)
    add("resume_equals_rest_of_epoch", _digest_of(full_tail) == _digest_of(resumed) and len(full_tail) == len(resumed) > 0,
        f"skipping {k:,} batches continues with the same {len(resumed)} batches as an uninterrupted epoch")

    # --- speed (informational) -------------------------------------------------------------------
    if speed_batches is None:  # time about five chunks, so reading the origin files is part of the number
        speed_batches = sum(-(-r // lo.batch_size) for _, r in lo._plan(0)[:5])
    t0 = time.perf_counter()
    rows = 0
    count = 0
    for b in lo.iter_epoch(0):
        rows += len(b)
        count += 1
        if count >= speed_batches:
            break
    secs = max(time.perf_counter() - t0, 1e-9)
    stats = {"rows_per_second": rows / secs, "batches_per_second": count / secs, "batches_timed": count}
    add("speed_measured", rows > 0, f"{count} batches in {secs:.2f} s = {rows / secs:,.0f} rows/s (includes reading and hashing origin files)")
    return checks, stats


def format_checks(checks: list[dict]) -> list[str]:
    return [f"  [{'OK' if c['ok'] else 'FAIL'}] {c['name']}: {c['detail']}" for c in checks] + \
           ["", "RESULT: all checks passed" if all(c["ok"] for c in checks) else "RESULT: CHECKS FAILED"]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Check the batch loader on the train or validation split (the locked test split cannot be requested). "
        "Exit 0 = all checks passed, 1 = a check failed, 2 = could not run."
    )
    parser.add_argument("--config", type=Path, default=splits.DEFAULT_DATA_CONFIG)
    parser.add_argument("--split", choices=ALLOWED_SPLITS, required=True)
    parser.add_argument("--every", type=int, default=1, help="Use every N-th origin (default 1 = all).")
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--origins-per-chunk", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-text", action="store_true", help="Do not attach text vectors to the batches.")
    parser.add_argument("--sample-rows", type=int, default=300)
    parser.add_argument("--attributes-dir", type=Path, default=aa.DEFAULT_OUTPUT_DIR)
    parser.add_argument("--embeddings-dir", type=Path, default=et.DEFAULT_OUTPUT_DIR)
    args = parser.parse_args(argv)
    try:
        config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
        cfg = splits.settings(config)
        dataset_dir = ds.default_output_dir(config, args.split)

        def make(**changes):
            kw = {"every": args.every, "batch_size": args.batch_size, "origins_per_chunk": args.origins_per_chunk,
                  "seed": args.seed, "with_text": not args.no_text, "split": args.split}
            kw.update(changes)
            return OriginLoader(cfg, dataset_dir, args.attributes_dir, args.embeddings_dir, **kw)

        t0 = time.perf_counter()
        loader = make()
        setup = time.perf_counter() - t0
        print(f"===== batch loader check: {args.split} =====")
        print(f"origins         : {len(loader.origins)} ({loader.origins[0]} .. {loader.origins[-1]}), {loader.n_rows:,} article-origins")
        print(f"batches / epoch : {loader.batches_per_epoch(0):,} of up to {loader.batch_size:,} rows (chunks of {loader.origins_per_chunk} origins)")
        print(f"features        : {len(loader.feature_names)}  cats: {len(CATEGORICAL_COLUMNS)}  text: "
              f"{'off' if args.no_text else f'{loader.text_dim} dims'}  calendar: {loader.horizon} x {len(CALENDAR_FEATURES)}")
        print(f"set-up          : {setup:.1f} s")
        print("feature rules   :")
        for r in FEATURE_RULES:
            print(f"  {r}")
        print("\nchecks:")
        checks, stats = run_checks(loader, make, sample_rows=args.sample_rows, seed=args.seed)
        print("\n".join(format_checks(checks)))
        return 0 if all(c["ok"] for c in checks) else 1
    except splits.SplitLockedError as exc:
        print(f"could not run: {exc}", file=sys.stderr)
        return 2
    except (LoaderError, ds.DatasetError, aa.AttributesError, et.EmbedError, canonical.CanonicalError, OSError, ValueError, KeyError) as exc:
        print(f"could not run: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
