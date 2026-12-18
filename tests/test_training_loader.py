"""Tests for hm_forecast.training.loader (synthetic data only)."""

from __future__ import annotations

import hashlib
import json
import math
import random
import shutil
import sys
import types
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from hm_forecast.data import splits
from hm_forecast.features import article_attributes as aa
from hm_forecast.features import origin_dataset as ds
from hm_forecast.text import embed_texts as et
from hm_forecast.training import loader as ld

D = date
DIM = 6

REAL_SPLITS = {
    "horizon_days": 7,
    "lookback_days": 28,
    "origin_step_days": 1,
    "train_first_origin": D(2018, 10, 17),
    "validation_target_start": D(2020, 6, 3),
    "test_target_start": D(2020, 7, 29),
    "target_end": D(2020, 9, 22),
}
DATA_START = D(2018, 9, 20)
LAST_VISIBLE = D(2020, 7, 28)
N_ARTICLES = 40
EXTRA_ID = "9999999999"


class FakeEncoder:
    model_name = "fake/model"
    max_seq_length = 256
    dim = DIM

    def __init__(self, salt: str = ""):
        self.salt = salt

    def encode(self, texts, batch_size):
        out = []
        for t in texts:
            v = np.random.default_rng(int.from_bytes(hashlib.sha256((self.salt + t).encode()).digest()[:8], "big")).normal(size=DIM)
            out.append(v / np.linalg.norm(v))
        return np.array(out, dtype=np.float32)

    def token_lengths(self, texts):
        return np.array([len(t.split()) + 2 for t in texts])


def synthetic_counts(seed: int = 0) -> pl.DataFrame:
    rng = random.Random(seed)
    n_days = (LAST_VISIBLE - DATA_START).days + 1
    rows = [(EXTRA_ID, DATA_START, 1), (EXTRA_ID, LAST_VISIBLE, 1)]
    for k in range(N_ARTICLES):
        begin = rng.randrange(0, n_days - 30)
        end = min(n_days, begin + rng.randrange(20, 250))
        p = rng.choice([0.1, 0.3, 0.6])
        for off in range(begin, end):
            if rng.random() < p:
                rows.append((f"{k:010d}", DATA_START + timedelta(days=off), rng.randint(1, 5)))
    return pl.DataFrame(rows, schema={"article_id": pl.String, "date": pl.Date, "n_events": pl.Int32}, orient="row")


def make_meta(ids: list[str]) -> pl.DataFrame:
    rng = random.Random(5)
    n = len(ids)
    desc = [None if i % 7 == 3 else f"Description number {i % 11} of a garment" for i in range(n)]
    int_cols = {"product_type_no": 5, "graphical_appearance_no": 4, "colour_group_code": 6, "perceived_colour_value_id": 3,
                "perceived_colour_master_id": 4, "department_no": 7, "index_group_no": 3, "section_no": 5, "garment_group_no": 4}
    data = {"article_id": ids, "product_code": [i // 2 for i in range(n)]}
    for c, k in int_cols.items():
        data[c] = [100 + rng.randrange(k) for _ in range(n)]
    data["product_group_name"] = [rng.choice(["Upper", "Lower", "Socks"]) for _ in range(n)]
    data["index_code"] = [rng.choice(["A", "B", "C"]) for _ in range(n)]
    data["detail_desc"] = desc
    data["detail_desc_missing"] = [d is None for d in desc]
    return pl.DataFrame(data, schema_overrides={c: pl.Int32 for c in ("product_code", *int_cols)})


@pytest.fixture(scope="module")
def cfg() -> dict:
    return splits.settings({"splits": dict(REAL_SPLITS)})


@pytest.fixture(scope="module")
def world(tmp_path_factory, cfg):
    base = tmp_path_factory.mktemp("loader")
    counts = synthetic_counts()
    counts_manifest = base / "counts.manifest.json"
    counts_manifest.write_text('{"file": "x"}', encoding="utf-8")
    origins = ds.select_origins(cfg, "train", 100)
    train_dir = base / "train"
    ds.build_dataset(counts, cfg, "train", origins, train_dir, counts_manifest, every=100, check_origins=ds.sample_origins(origins, 2))

    ids = sorted({*counts["article_id"].to_list(), *(f"{k:010d}" for k in range(N_ARTICLES))})
    meta = make_meta(ids)
    csv = base / "articles.csv"
    csv.write_text("article_id,detail_desc\n" + "\n".join(
        f'{a},{"" if d is None else chr(34) + d + chr(34)}' for a, d in zip(meta["article_id"], meta["detail_desc"])) + "\n")
    emb_dir = base / "emb"
    et.build_output(et.prepare_texts(et.read_articles(csv)), FakeEncoder(), emb_dir, csv)
    meta_manifest = base / "articles_metadata.manifest.json"
    meta_manifest.write_text('{"file": "articles_metadata.parquet"}')
    link = aa.read_text_link(emb_dir)
    attrs = aa.build_attributes(meta, link.mapping)
    attr_dir = base / "attrs"
    aa.write_output(attrs, attr_dir, meta_manifest, link)
    return {"base": base, "cfg": cfg, "counts": counts, "train": train_dir, "emb": emb_dir, "attrs": attr_dir, "origins": origins,
            "meta": meta, "csv": csv, "meta_manifest": meta_manifest, "attrs_obj": attrs, "link": link}


def make_loader(world, **kw):
    split = kw.pop("split", "train")
    args = dict(batch_size=8, seed=0, origins_per_chunk=2)
    args.update(kw)
    return ld.OriginLoader(world["cfg"], world["train"], world["attrs"], world["emb"], split, **args)


def all_batches(loader, epoch=0):
    return list(loader.iter_epoch(epoch))


def cat_arrays(batches, key):
    return np.concatenate([getattr(b, key) for b in batches])


@pytest.fixture()
def copy_world(world, tmp_path):
    """A private copy of the dataset, attribute and embedding folders that a test may damage."""
    out = dict(world)
    for key in ("train", "emb", "attrs"):
        out[key] = tmp_path / key
        shutil.copytree(world[key], out[key])
    return out


def make_from(w, **kw):
    split = kw.pop("split", "train")
    args = dict(batch_size=8, seed=0, origins_per_chunk=2)
    args.update(kw)
    return ld.OriginLoader(w["cfg"], w["train"], w["attrs"], w["emb"], split, **args)


# ---------------------------------------------------------------- feature transform


def test_transform_by_hand():
    names = ["sum_7", "mean_14", "zero_share_28", "observed_days_14", "sum_change_7", "days_since_last_sale", "days_since_first_sale", "unknown_age"]
    frame = pl.DataFrame({
        "sum_7": [0, 3], "mean_14": [0.0, 1.5], "zero_share_28": [0.25, 1.0], "observed_days_14": [14, 7],
        "sum_change_7": [-3, 5], "days_since_last_sale": [0, 27], "days_since_first_sale": [28, 1], "unknown_age": [True, False],
    })
    m = ld.transform_features(frame, names)
    assert m.dtype == np.float32 and m.shape == (2, 8)
    want0 = [0.0, 0.0, 0.25, 1.0, -math.log1p(3), 0.0, math.log1p(28), 1.0]
    want1 = [math.log1p(3), math.log1p(1.5), 1.0, 0.5, math.log1p(5), math.log1p(27), math.log1p(1), 0.0]
    assert np.allclose(m[0], want0, atol=1e-6) and np.allclose(m[1], want1, atol=1e-6)


def test_reference_transform_agrees_with_the_polars_one():
    names = ["sum_7", "mean_28", "observed_days_28", "sum_change_7", "days_since_last_sale", "zero_share_7", "unknown_age"]
    rng = random.Random(1)
    frame = pl.DataFrame({
        "sum_7": [rng.randint(0, 50) for _ in range(20)], "mean_28": [rng.random() * 5 for _ in range(20)],
        "observed_days_28": [rng.randint(1, 28) for _ in range(20)], "sum_change_7": [rng.randint(-30, 30) for _ in range(20)],
        "days_since_last_sale": [rng.randint(0, 27) for _ in range(20)], "zero_share_7": [rng.random() for _ in range(20)],
        "unknown_age": [rng.random() < 0.5 for _ in range(20)],
    })
    m = ld.transform_features(frame, names)
    for i, row in enumerate(frame.iter_rows(named=True)):
        for j, n in enumerate(names):
            assert m[i, j] == pytest.approx(ld.reference_feature_value(n, row[n]), abs=1e-5)


def test_a_feature_without_a_rule_is_refused():
    with pytest.raises(ld.LoaderError, match="no transform rule"):
        ld.feature_kind("mystery_7")


# ---------------------------------------------------------------- set-up refusals


def test_the_test_split_is_refused(world):
    with pytest.raises(splits.SplitLockedError):
        make_loader(world, split="test")


def test_unknown_split_and_bad_numbers_are_refused(world):
    with pytest.raises(ld.LoaderError, match="split must be"):
        make_loader(world, split="holdout")
    for kw in ({"batch_size": 0}, {"origins_per_chunk": 0}, {"every": 0}, {"batch_size": True}):
        with pytest.raises(ld.LoaderError, match="positive integer"):
            make_loader(world, **kw)


def test_split_name_must_match_the_dataset(world):
    with pytest.raises(ld.LoaderError, match="holds the 'train' split, not 'validation'"):
        make_loader(world, split="validation")


def test_changed_split_definition_is_refused(copy_world):
    p = copy_world["train"] / ds.MANIFEST_FILE
    m = json.loads(p.read_text())
    m["split_definition_sha256"] = "0" * 64
    p.write_text(json.dumps(m))
    with pytest.raises(ld.LoaderError, match="different split definition"):
        make_from(copy_world)


def test_an_origin_outside_the_split_is_refused(copy_world):
    p = copy_world["train"] / ds.MANIFEST_FILE
    m = json.loads(p.read_text())
    stray = (REAL_SPLITS["validation_target_start"] - timedelta(days=1)).isoformat()  # first validation origin
    m["origins"][-1] = stray
    m["files"][-1]["origin"] = stray
    p.write_text(json.dumps(m))
    with pytest.raises(ld.LoaderError, match="not in the train split"):
        make_from(copy_world)


def test_origins_must_exist_in_the_dataset(world):
    with pytest.raises(ld.LoaderError, match="is not in the dataset"):
        make_loader(world, origins=[D(2019, 1, 1)])


def test_a_damaged_origin_file_is_caught_when_read(copy_world):
    loader = make_from(copy_world)
    f = next(copy_world["train"].glob("origin_*.parquet"))
    f.write_bytes(f.read_bytes()[:-5] + b"xxxxx")
    with pytest.raises(ds.DatasetError, match="does not match the manifest"):
        all_batches(loader)


def test_a_damaged_attribute_table_is_refused(copy_world):
    (copy_world["attrs"] / aa.TABLE_FILE).write_bytes(b"not parquet")
    with pytest.raises(ld.LoaderError, match="differs from its manifest"):
        make_from(copy_world)


def test_damaged_embeddings_are_refused(copy_world):
    p = copy_world["emb"] / et.EMB_FILE
    p.write_bytes(p.read_bytes() + b"0")
    with pytest.raises(aa.AttributesError, match="differs from its manifest"):
        make_from(copy_world)


def test_attributes_built_from_other_embeddings_are_refused(world, tmp_path):
    other = tmp_path / "emb2"
    et.build_output(et.prepare_texts(et.read_articles(world["csv"])), FakeEncoder(salt="other"), other, world["csv"])
    with pytest.raises(ld.LoaderError, match="different text embeddings"):
        ld.OriginLoader(world["cfg"], world["train"], world["attrs"], other, "train", batch_size=8)


def test_an_article_missing_from_the_attribute_table_is_reported(world, tmp_path):
    meta = world["meta"].filter(pl.col("article_id") != EXTRA_ID)
    attrs = aa.build_attributes(meta, world["link"].mapping.filter(pl.col("article_id") != EXTRA_ID))
    out = tmp_path / "attrs_short"
    aa.write_output(attrs, out, world["meta_manifest"], world["link"])
    loader = ld.OriginLoader(world["cfg"], world["train"], out, world["emb"], "train", batch_size=8)
    with pytest.raises(ld.LoaderError, match=f"article {EXTRA_ID} is in an origin file but not in the attribute table"):
        all_batches(loader)


# ---------------------------------------------------------------- content


def test_unshuffled_batch_matches_the_origin_file_row_by_row(world):
    loader = make_loader(world, shuffle=False, origins_per_chunk=1, batch_size=1000)
    batches = all_batches(loader)
    assert len(batches) == len(world["origins"])
    attrs = world["attrs_obj"].table
    cal = pl.read_parquet(world["train"] / "calendar.parquet")
    for b, origin in zip(batches, loader.origins):
        src = ds.read_origin_verified(world["train"] / ds.MANIFEST_FILE, origin)
        assert len(b) == src.height
        assert [loader.article_ids[i] for i in b.article_idx] == src["article_id"].to_list()  # file order = sorted ids
        assert b.target.tolist() == src.select([f"target_{s}" for s in range(1, 8)]).to_numpy().astype(np.float32).tolist()
        assert (b.origin_index == loader.origins.index(origin)).all()
        for r, row in enumerate(src.iter_rows(named=True)):
            a = attrs.filter(pl.col("article_id") == row["article_id"]).row(0, named=True)
            assert b.cats[r].tolist() == [a[f"cat_{c}"] for c in aa.CATEGORICAL_COLUMNS]
            assert b.text_index[r] == a["text_index"]
            for j, n in enumerate(loader.feature_names):
                assert b.features[r, j] == pytest.approx(ld.reference_feature_value(n, row[n]), abs=1e-5)
        c = cal.filter(pl.col("origin") == origin).sort("horizon_step")
        for r in range(len(b)):
            for s in range(7):
                day = origin + timedelta(days=s + 1)
                iso = day.isocalendar()
                assert b.calendar[r, s].tolist() == [day.isoweekday(), day.day, day.month, iso[1], (day - DATA_START).days]
        assert c["date"].to_list() == [origin + timedelta(days=s) for s in range(1, 8)]


def test_text_vectors_come_from_the_embedding_file(world):
    loader = make_loader(world, shuffle=False, origins_per_chunk=1, batch_size=1000)
    emb = np.load(world["emb"] / et.EMB_FILE)
    seen_zero = seen_text = False
    for b in all_batches(loader):
        assert b.text.shape == (len(b), DIM) and b.text.dtype == np.float32
        for r in range(len(b)):
            ti = int(b.text_index[r])
            assert np.array_equal(b.text[r], np.zeros(DIM, np.float32) if ti == 0 else emb[ti - 1])
            seen_zero |= ti == 0
            seen_text |= ti > 0
    assert seen_zero and seen_text  # the fixture has both kinds of article


def test_without_text_the_batch_has_no_vectors(world):
    loader = make_loader(world, with_text=False)
    b = all_batches(loader)[0]
    assert b.text is None and "text" not in b.arrays() and loader._text_matrix is None


def test_every_row_appears_exactly_once_per_epoch(world):
    loader = make_loader(world)
    batches = all_batches(loader)
    keys = cat_arrays(batches, "origin_index").astype(np.int64) * len(loader.article_ids) + cat_arrays(batches, "article_idx")
    assert len(keys) == loader.n_rows == len(set(keys.tolist()))
    assert len(batches) == loader.batches_per_epoch(0) == len(loader)


def test_batch_count_by_hand_and_batches_stay_inside_a_chunk(world):
    loader = make_loader(world, batch_size=5, origins_per_chunk=2, shuffle=False)
    rows = loader.rows_per_origin.tolist()
    chunks = [sum(rows[0:2]), sum(rows[2:4]), sum(rows[4:6])]
    assert loader.batches_per_epoch(0) == sum(-(-c // 5) for c in chunks)
    one = make_loader(world, origins_per_chunk=1, batch_size=5)
    for b in all_batches(one):
        assert len(set(b.origin_index.tolist())) == 1


def test_every_thins_the_origins(world):
    loader = make_loader(world, every=2)
    assert loader.origins == world["origins"][::2] and loader.n_rows == int(loader.rows_per_origin.sum())


def test_batches_are_shuffled_but_unshuffled_is_in_file_order(world):
    fixed = all_batches(make_loader(world, shuffle=False))
    mixed = all_batches(make_loader(world, shuffle=True))
    key = lambda bs: cat_arrays(bs, "origin_index").astype(np.int64) * 10**6 + cat_arrays(bs, "article_idx")
    assert not np.array_equal(key(fixed), key(mixed)) and np.array_equal(np.sort(key(fixed)), np.sort(key(mixed)))
    assert np.array_equal(key(fixed), np.sort(key(fixed)))  # origins in order, articles sorted within each origin


# ---------------------------------------------------------------- determinism and resume


def digest(loader, epoch=0, skip=0):
    return ld._digest_of(loader.iter_epoch(epoch, skip))


def test_same_settings_give_the_same_batches(world):
    assert digest(make_loader(world, seed=3)) == digest(make_loader(world, seed=3))


def test_seed_epoch_chunking_and_text_change_the_batches(world):
    base = digest(make_loader(world, seed=3))
    assert digest(make_loader(world, seed=4)) != base
    assert digest(make_loader(world, seed=3), epoch=1) != base
    assert digest(make_loader(world, seed=3, origins_per_chunk=3)) != base
    assert digest(make_loader(world, seed=3, with_text=False)) != base


def test_resume_continues_exactly_where_the_epoch_stopped(world):
    loader = make_loader(world, seed=2)
    full = all_batches(loader)
    for k in (0, 1, 4, len(full) - 1, len(full)):
        tail = list(loader.iter_epoch(0, skip_batches=k))
        assert [b.digest() for b in tail] == [b.digest() for b in full[k:]]
    assert list(loader.iter_epoch(0, skip_batches=len(full) + 5)) == []
    with pytest.raises(ld.LoaderError, match="skip_batches"):
        list(loader.iter_epoch(0, skip_batches=-1))


def test_resume_does_not_read_skipped_chunks(world, monkeypatch):
    loader = make_loader(world, seed=2, origins_per_chunk=2)
    calls = []
    real = ld.OriginLoader._load_chunk
    monkeypatch.setattr(ld.OriginLoader, "_load_chunk", lambda self, pos: (calls.append(tuple(pos)), real(self, pos))[1])
    first_chunk_batches = -(-loader._plan(0)[0][1] // loader.batch_size)
    list(loader.iter_epoch(0, skip_batches=first_chunk_batches))
    assert len(calls) == len(loader._plan(0)) - 1 and tuple(loader._plan(0)[0][0]) not in calls


# ---------------------------------------------------------------- the checks themselves


def run(world, **kw):
    loader = make_loader(world, **kw)
    return ld.run_checks(loader, lambda **ch: make_loader(world, **{**kw, **ch}), sample_rows=60, speed_batches=5)


def test_all_checks_pass_on_good_data(world):
    checks, stats = run(world)
    assert all(c["ok"] for c in checks), [c for c in checks if not c["ok"]]
    assert {c["name"] for c in checks} >= {"origins_all_in_split", "test_split_refused", "epoch_covers_each_row_once",
                                          "content_matches_sources", "same_settings_same_batches_after_restart",
                                          "resume_equals_rest_of_epoch", "speed_measured"}
    assert stats["rows_per_second"] > 0


def test_all_checks_pass_without_text_and_without_shuffle(world):
    for kw in ({"with_text": False}, {"shuffle": False}):
        checks, _ = run(world, **kw)
        assert all(c["ok"] for c in checks), (kw, [c for c in checks if not c["ok"]])


def failed(checks):
    return {c["name"] for c in checks if not c["ok"]}


def test_a_wrong_attribute_code_is_caught(world):
    loader = make_loader(world)
    loader._cats = loader._cats.copy()
    loader._cats[:, 0] += 1
    checks, _ = ld.run_checks(loader, lambda **ch: make_loader(world, **ch), sample_rows=60, speed_batches=3)
    assert "content_matches_sources" in failed(checks)


def test_a_wrong_text_row_is_caught(world):
    loader = make_loader(world)
    loader._text_matrix = np.roll(loader._text_matrix, 1, axis=0)
    checks, _ = ld.run_checks(loader, lambda **ch: make_loader(world, **ch), sample_rows=60, speed_batches=3)
    assert "content_matches_sources" in failed(checks)


def test_rows_read_twice_and_rows_never_read_are_caught(world, monkeypatch):
    real = ld.OriginLoader._make_batch
    monkeypatch.setattr(ld.OriginLoader, "_make_batch", lambda self, chunk, rows: real(self, chunk, np.zeros_like(rows)))
    assert "epoch_covers_each_row_once" in failed(run(world)[0])


def test_the_row_count_guard_fires_when_a_file_and_the_manifest_disagree(world, monkeypatch):
    loader = make_loader(world)
    loader.rows_per_origin = loader.rows_per_origin + 1
    with pytest.raises(ld.LoaderError, match="expected"):
        all_batches(loader)


def test_a_shifted_target_is_caught(world, monkeypatch):
    real = ld.OriginLoader._load_chunk

    def shifted(self, pos):
        c = real(self, pos)
        c["target"] = np.roll(c["target"], 1, axis=1)
        return c

    monkeypatch.setattr(ld.OriginLoader, "_load_chunk", shifted)
    assert "content_matches_sources" in failed(run(world)[0])


def test_a_wrong_calendar_is_caught(world, monkeypatch):
    real = ld.OriginLoader._load_chunk

    def wrong(self, pos):
        c = real(self, pos)
        c["calendar"] = c["calendar"][:, ::-1].copy()
        return c

    monkeypatch.setattr(ld.OriginLoader, "_load_chunk", wrong)
    assert "content_matches_sources" in failed(run(world)[0])


def test_hidden_randomness_is_caught(world, monkeypatch):
    monkeypatch.setattr(ld.OriginLoader, "_plan", lambda self, epoch: _random_plan(self))
    checks, _ = run(world)
    assert "same_settings_same_batches_after_restart" in failed(checks)


def _random_plan(self):
    n = len(self.origins)
    order = np.random.default_rng().permutation(n)  # unseeded: a different order every call
    k = self.origins_per_chunk
    chunks = [[int(i) for i in order[s : s + k]] for s in range(0, n, k)]
    return [(c, int(self.rows_per_origin[c].sum())) for c in chunks]


def test_resume_bug_is_caught(world, monkeypatch):
    real = ld.OriginLoader.iter_epoch
    monkeypatch.setattr(ld.OriginLoader, "iter_epoch", lambda self, epoch=0, skip_batches=0: real(self, epoch, 0))
    assert "resume_equals_rest_of_epoch" in failed(run(world)[0])


def test_format_checks_reports_failures():
    lines = ld.format_checks([{"name": "a", "ok": True, "detail": "x"}, {"name": "b", "ok": False, "detail": "y"}])
    assert "[OK] a: x" in lines[0] and "[FAIL] b: y" in lines[1] and lines[-1] == "RESULT: CHECKS FAILED"


# ---------------------------------------------------------------- torch wrapper


class StubTorch(types.ModuleType):
    def __init__(self):
        super().__init__("torch")
        self.from_numpy = lambda a: ("tensor", a.dtype.name, a.shape)


def test_torch_wrapper_dtypes_with_a_stub(world, monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", StubTorch())
    b = all_batches(make_loader(world))[0]
    t = ld.to_torch(b)
    n = len(b)
    assert t["features"] == ("tensor", "float32", (n, 16)) and t["target"] == ("tensor", "float32", (n, 7))
    assert t["cats"][1] == "int64" and t["text_index"][1] == "int64" and t["calendar"][1] == "int64"
    assert t["text"] == ("tensor", "float32", (n, DIM))
    it = ld.TorchBatches(make_loader(world))
    assert len(it) == len(list(it)) and len(it) == make_loader(world).batches_per_epoch(0)
    it.set_epoch(0, skip_batches=2)
    assert len(it) == len(list(it))


def test_torch_wrapper_with_real_torch(world):
    torch = pytest.importorskip("torch")
    b = all_batches(make_loader(world))[0]
    t = ld.to_torch(b)
    assert t["features"].dtype == torch.float32 and t["cats"].dtype == torch.int64 and t["text"].shape == (len(b), DIM)
    assert np.array_equal(t["target"].numpy(), b.target)
    emb = torch.nn.Embedding(200, 4)
    assert emb(t["cats"][:, 0]).shape == (len(b), 4)  # int64 codes can go straight into nn.Embedding


# ---------------------------------------------------------------- CLI


def test_cli_refuses_the_test_split():
    with pytest.raises(SystemExit) as exc:
        ld.main(["--split", "test"])
    assert exc.value.code == 2


def test_cli_reports_a_missing_config(tmp_path, capsys):
    assert ld.main(["--split", "train", "--config", str(tmp_path / "nope.yaml")]) == 2
    assert "could not run" in capsys.readouterr().err


# ---------------------------------------------------------------- more damage and epoch behaviour


def _rewrite_calendar(w, edit):
    path = w["train"] / "calendar.parquet"
    cal = edit(pl.read_parquet(path))
    cal.write_parquet(path)
    mp = w["train"] / ds.MANIFEST_FILE
    m = json.loads(mp.read_text())
    m["calendar"]["bytes"] = path.stat().st_size
    m["calendar"]["sha256"] = et.sha256_file(path)
    mp.write_text(json.dumps(m))


def test_a_damaged_calendar_file_is_refused(copy_world):
    path = copy_world["train"] / "calendar.parquet"
    path.write_bytes(path.read_bytes()[:-3] + b"xyz")
    with pytest.raises(ld.LoaderError, match="calendar.parquet is missing or differs"):
        make_from(copy_world)


def test_calendar_dates_must_follow_the_origin(copy_world):
    _rewrite_calendar(copy_world, lambda c: c.with_columns(pl.col("date") + pl.duration(days=1)))
    with pytest.raises(ld.LoaderError, match="calendar dates"):
        make_from(copy_world)


def test_calendar_needs_every_horizon_step(copy_world):
    _rewrite_calendar(copy_world, lambda c: c.filter(pl.col("horizon_step") != 7))
    with pytest.raises(ld.LoaderError, match="steps 1..7"):
        make_from(copy_world)


def test_attribute_table_must_be_sorted(copy_world):
    p = copy_world["attrs"] / aa.TABLE_FILE
    pl.read_parquet(p).reverse().with_columns(article_idx=pl.int_range(pl.len(), dtype=pl.Int32)).write_parquet(p)
    mp = copy_world["attrs"] / aa.MANIFEST_FILE
    m = json.loads(mp.read_text())
    m["files"][aa.TABLE_FILE] = {"bytes": p.stat().st_size, "sha256": et.sha256_file(p)}
    mp.write_text(json.dumps(m))
    with pytest.raises(ld.LoaderError, match="not sorted by article_id"):
        make_from(copy_world)


def test_nan_features_are_refused(world, monkeypatch):
    monkeypatch.setattr(ld, "transform_features", lambda frame, names: np.full((frame.height, len(names)), np.nan, np.float32))
    with pytest.raises(ld.LoaderError, match="NaN or infinite"):
        all_batches(make_loader(world))


def test_row_order_inside_an_origin_changes_with_the_epoch(world):
    def rows_of_origin_zero(epoch):
        for b in all_batches(make_loader(world, origins_per_chunk=1, batch_size=10**6), epoch):
            if int(b.origin_index[0]) == 0:
                return b.article_idx.tolist()

    a, b = rows_of_origin_zero(0), rows_of_origin_zero(1)
    assert a != b and sorted(a) == sorted(b)


def test_origin_order_changes_with_the_epoch(world):
    def order(epoch):
        seq = []
        for b in all_batches(make_loader(world, origins_per_chunk=1, batch_size=10**6), epoch):
            seq.append(int(b.origin_index[0]))
        return seq

    assert order(0) != order(1) and sorted(order(0)) == sorted(order(1)) == list(range(len(world["origins"])))


def test_code_table_sizes_are_exposed_and_cover_the_codes(world):
    loader = make_loader(world)
    manifest = json.loads((world["attrs"] / aa.MANIFEST_FILE).read_text())
    assert loader.n_codes == [manifest["counts"]["n_codes"][c] for c in aa.CATEGORICAL_COLUMNS]
    for b in all_batches(loader):
        assert (b.cats.max(axis=0) < np.array(loader.n_codes)).all()


def test_a_code_outside_the_table_sizes_is_refused(copy_world):
    mp = copy_world["attrs"] / aa.MANIFEST_FILE
    m = json.loads(mp.read_text())
    m["counts"]["n_codes"]["product_type_no"] = 1
    mp.write_text(json.dumps(m))
    with pytest.raises(ld.LoaderError, match="outside the code table sizes"):
        make_from(copy_world)


# ---------------------------------------------------------------- hook-up with the model


def test_model_built_from_the_loader_accepts_its_batches(world):
    torch = pytest.importorskip("torch")
    from hm_forecast.training import model as md

    loader = make_loader(world)
    b = ld.to_torch(next(iter(loader.iter_epoch(0))))
    for use_text in (False, True):
        net = md.build_model(loader, use_text).eval()
        out = net(b)
        assert out.shape == (len(b["target"]), 7, 19) and torch.isfinite(out).all()
        assert (out[..., 1:] >= out[..., :-1]).all() and (out >= 0).all()
        assert net.n_features == 16 and net.n_codes == loader.n_codes and (net.text_dim == DIM if use_text else net.text_dim is None)
    with pytest.raises(md.ModelError, match="with_text=True"):
        md.build_model(make_loader(world, with_text=False), True)
