"""Tests for hm_forecast.features.origin_dataset (synthetic data only)."""

from __future__ import annotations

import dataclasses
import json
import random
import shutil
from datetime import date, timedelta
from pathlib import Path

import polars as pl
import pytest
import yaml

from hm_forecast.data import splits
from hm_forecast.features import origin_dataset as ds
from hm_forecast.features import origin_features as of
from hm_forecast.features import origin_grid as og
from hm_forecast.features import origin_target as ot

D = date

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
LAST_VISIBLE = D(2020, 7, 28)  # last validation target date: the counts a validation run may see end here


def make_counts(rows) -> pl.DataFrame:
    return pl.DataFrame(
        rows, schema={"article_id": pl.String, "date": pl.Date, "n_events": pl.Int32}, orient="row"
    )


def synthetic_counts(seed: int = 0, n_articles: int = 40) -> pl.DataFrame:
    """Small stand-in for the real counts over the real date range (it has a sale on the first and last day)."""
    rng = random.Random(seed)
    n_days = (LAST_VISIBLE - DATA_START).days + 1
    rows = [("9999999999", DATA_START, 1), ("9999999999", LAST_VISIBLE, 1)]
    for k in range(n_articles):
        begin = rng.randrange(0, n_days - 30)
        end = min(n_days, begin + rng.randrange(20, 250))
        p = rng.choice([0.1, 0.3, 0.6])
        for off in range(begin, end):
            if rng.random() < p:
                rows.append((f"{k:010d}", DATA_START + timedelta(days=off), rng.randint(1, 5)))
    return make_counts(rows)


@pytest.fixture(scope="module")
def cfg() -> dict:
    return splits.settings({"splits": dict(REAL_SPLITS)})


@pytest.fixture(scope="module")
def counts() -> pl.DataFrame:
    return synthetic_counts()


def frame_for(counts, cfg, origin) -> pl.DataFrame:
    _, feats, target = ds._parts(counts, cfg, origin, of.WINDOWS)
    return ds.combine(feats, target)


# ---------------------------------------------------------------- exact eligible counts


def random_rows(seed: int, start: date, n_articles: int = 60, n_days: int = 100):
    rng = random.Random(seed)
    rows = [("9999999999", start, 1)]
    for k in range(n_articles):
        begin = rng.randrange(0, n_days - 5)
        end = rng.randrange(begin + 1, n_days)
        p = rng.choice([0.05, 0.2, 0.6])
        for off in range(begin, end):
            if rng.random() < p:
                rows.append((f"{k:010d}", start + timedelta(days=off), rng.randint(1, 6)))
    return rows


def brute_eligible(rows, origin, lookback):
    low = origin - timedelta(days=lookback - 1)
    return len({a for a, d, _ in rows if low <= d <= origin})


@pytest.mark.parametrize("seed", [1, 2, 3])
@pytest.mark.parametrize("lookback", [1, 5, 28])
def test_eligible_per_origin_matches_brute_force(seed, lookback):
    start = D(2020, 1, 1)
    rows = random_rows(seed, start)
    origins = [start + timedelta(days=x) for x in range(-5, 125)]  # also before and after the data
    got = ds.eligible_per_origin(make_counts(rows), origins, lookback)
    assert got == {o: brute_eligible(rows, o, lookback) for o in origins}


@pytest.mark.parametrize("seed", [1, 2])
def test_eligible_per_origin_equals_the_history_grid_row_count(seed):
    start = D(2020, 1, 1)
    c = make_counts(random_rows(seed, start))
    origins = [start + timedelta(days=x) for x in (27, 40, 63, 99)]
    got = ds.eligible_per_origin(c, origins, 28)
    for o in origins:
        assert got[o] == og.build_origin_grid(c, o, 28, start).articles.height


def test_eligible_per_origin_ignores_duplicates_and_row_order():
    start = D(2020, 1, 1)
    rows = random_rows(4, start)
    c = make_counts(rows)
    shuffled = make_counts(random.Random(0).sample(rows, len(rows)) + rows[:30])
    origins = [start + timedelta(days=x) for x in range(0, 100, 7)]
    assert ds.eligible_per_origin(shuffled, origins, 28) == ds.eligible_per_origin(c, origins, 28)


def test_eligible_per_origin_boundaries():
    # a sale on day s makes the article eligible for origins s .. s+27, not s+28
    c = make_counts([("A", D(2020, 1, 1), 1)])
    got = ds.eligible_per_origin(c, [D(2019, 12, 31), D(2020, 1, 1), D(2020, 1, 28), D(2020, 1, 29)], 28)
    assert list(got.values()) == [0, 1, 1, 0]
    # two sales 28 days apart are one continuous stretch and the article is counted once
    c2 = make_counts([("A", D(2020, 1, 1), 1), ("A", D(2020, 1, 29), 1)])
    got2 = ds.eligible_per_origin(c2, [D(2020, 1, 28), D(2020, 1, 29), D(2020, 2, 25), D(2020, 2, 26)], 28)
    assert list(got2.values()) == [1, 1, 1, 0]
    # 29 days apart leaves one uncovered origin in between
    c3 = make_counts([("A", D(2020, 1, 1), 1), ("A", D(2020, 1, 30), 1)])
    assert list(ds.eligible_per_origin(c3, [D(2020, 1, 28), D(2020, 1, 29), D(2020, 1, 30)], 28).values()) == [1, 0, 1]


def test_eligible_per_origin_edge_inputs():
    assert ds.eligible_per_origin(make_counts([]), [D(2020, 1, 1)], 28) == {D(2020, 1, 1): 0}
    assert ds.eligible_per_origin(make_counts([("A", D(2020, 1, 1), 1)]), [], 28) == {}


# ---------------------------------------------------------------- origins


def test_select_origins_thins_from_the_first(cfg):
    all_origins = splits.origins(cfg, "validation")
    assert ds.select_origins(cfg, "validation") == all_origins
    assert ds.select_origins(cfg, "validation", 7) == all_origins[::7]
    assert ds.select_origins(cfg, "validation", 7)[0] == all_origins[0]
    assert len(ds.select_origins(cfg, "train", 100)) == 6


@pytest.mark.parametrize("every", [0, -1, 2.5, True, "7"])
def test_bad_every_is_refused(cfg, every):
    with pytest.raises(ds.DatasetError):
        ds.select_origins(cfg, "train", every)


def test_unknown_split_is_refused(cfg):
    with pytest.raises(ds.DatasetError):
        ds.select_origins(cfg, "dev")


def test_sample_origins_spread_and_edges():
    origins = [D(2020, 1, 1) + timedelta(days=i) for i in range(50)]
    s = ds.sample_origins(origins, 5)
    assert s[0] == origins[0] and s[-1] == origins[-1] and len(s) == 5 and s == sorted(s)
    assert ds.sample_origins(origins, 1) == [origins[0]]
    assert ds.sample_origins(origins[:3], 5) == origins[:3]
    assert ds.sample_origins([], 5) == [] and ds.sample_origins(origins, 0) == []


# ---------------------------------------------------------------- combine (hand-checked)

FIX_START = D(2020, 1, 1)
FIX_ORIGIN = D(2020, 3, 10)
FIX_WINDOWS = (2, 3, 5)
FIX_ROWS = [
    ("A", D(2020, 1, 1), 5), ("A", D(2020, 3, 7), 3), ("A", D(2020, 3, 10), 1),
    ("B", D(2020, 3, 8), 2), ("B", D(2020, 3, 9), 1),
    ("C", D(2020, 2, 1), 4), ("C", D(2020, 3, 6), 5),
    ("D", D(2020, 3, 5), 6), ("F", D(2020, 3, 10), 2), ("G", D(2020, 3, 1), 1),
    ("A", D(2020, 3, 11), 4), ("A", D(2020, 3, 13), 1), ("B", D(2020, 3, 12), 2), ("F", D(2020, 3, 11), 1),
    ("E", D(2020, 3, 12), 7), ("G", D(2020, 3, 11), 9), ("A", D(2020, 3, 14), 50), ("B", D(2020, 4, 1), 60),
]


def fixture_parts():
    c = make_counts(FIX_ROWS)
    grid = og.build_origin_grid(c, FIX_ORIGIN, 5, FIX_START)
    return grid, of.build_origin_features(grid, 3, FIX_WINDOWS), ot.build_origin_target(c, grid, 3)


def test_combine_matches_hand_calculation():
    _, feats, target = fixture_parts()
    frame = ds.combine(feats, target)
    assert frame.columns[:2] == ["origin", "article_id"] and frame.columns[-3:] == ["target_1", "target_2", "target_3"]
    assert dict(frame.schema) == ds.dataset_schema(FIX_WINDOWS, 3)
    rows = {r["article_id"]: r for r in frame.iter_rows(named=True)}
    assert sorted(rows) == ["A", "B", "C", "F"]  # D is too old, E and G only sell after the origin
    assert {a: (r["target_1"], r["target_2"], r["target_3"]) for a, r in rows.items()} == {
        "A": (4, 0, 1), "B": (0, 2, 0), "C": (0, 0, 0), "F": (1, 0, 0),
    }
    assert {a: r["sum_5"] for a, r in rows.items()} == {"A": 4, "B": 3, "C": 5, "F": 2}
    assert all(r["origin"] == FIX_ORIGIN for r in rows.values())
    assert frame.equals(frame.sort("article_id"))


def test_combine_keeps_every_feature_column_unchanged():
    _, feats, target = fixture_parts()
    frame = ds.combine(feats, target)
    assert frame.select(feats.history.columns).equals(feats.history)


def test_combine_refuses_parts_that_do_not_belong_together():
    _, feats, target = fixture_parts()
    with pytest.raises(ds.DatasetError, match="do not belong together"):
        ds.combine(dataclasses.replace(feats, origin=FIX_ORIGIN + timedelta(days=1)), target)
    with pytest.raises(ds.DatasetError, match="do not belong together"):
        ds.combine(dataclasses.replace(feats, horizon_days=2), target)
    short = dataclasses.replace(target, target=target.target.filter(pl.col("article_id") != "A"))
    with pytest.raises(ds.DatasetError, match="do not cover the same articles"):
        ds.combine(feats, short)


# ---------------------------------------------------------------- leakage at dataset level


def test_rows_after_the_target_window_change_nothing(cfg, counts):
    origin = D(2019, 6, 3)
    base = frame_for(counts, cfg, origin)
    art = base["article_id"][0]
    later = make_counts([(art, origin + timedelta(days=20), 99), ("NEWARTICLE", origin + timedelta(days=9), 4)])
    assert frame_for(pl.concat([counts, later]), cfg, origin).equals(base)


def test_target_window_events_change_only_the_target_columns(cfg, counts):
    origin = D(2019, 6, 3)
    base = frame_for(counts, cfg, origin)
    art = base["article_id"][0]
    changed = frame_for(pl.concat([counts, make_counts([(art, origin + timedelta(days=3), 40)])]), cfg, origin)
    feature_cols = [c for c in base.columns if not c.startswith("target_")]
    assert changed.select(feature_cols).equals(base.select(feature_cols))
    before = base.filter(pl.col("article_id") == art)["target_3"][0]
    assert changed.filter(pl.col("article_id") == art)["target_3"][0] == before + 40


# ---------------------------------------------------------------- build and verify


@pytest.fixture(scope="module")
def built(tmp_path_factory, cfg, counts):
    base = tmp_path_factory.mktemp("dataset")
    counts_manifest = base / "counts.manifest.json"
    counts_manifest.write_text('{"file": "x"}', encoding="utf-8")
    out = base / "train"
    origins = ds.select_origins(cfg, "train", 100)
    manifest = ds.build_dataset(
        counts, cfg, "train", origins, out, counts_manifest, every=100, check_origins=ds.sample_origins(origins, 2)
    )
    return {"dir": out, "manifest": manifest, "counts_manifest": counts_manifest, "origins": origins}


@pytest.fixture
def copy_of_built(built, tmp_path):
    folder = tmp_path / "train"
    shutil.copytree(built["dir"], folder)
    counts_manifest = tmp_path / "counts.manifest.json"
    shutil.copy(built["counts_manifest"], counts_manifest)
    return folder, counts_manifest


def verify(folder, counts_manifest, cfg):
    return ds.verify_output(folder / ds.MANIFEST_FILE, cfg, counts_manifest)


def failed(folder, counts_manifest, cfg):
    return {c["name"] for c in verify(folder, counts_manifest, cfg) if not c["ok"]}


def test_manifest_contents(built, cfg, counts):
    m = built["manifest"]
    assert m["split"] == "train" and m["every"] == 100 and len(m["origins"]) == 6
    assert m["horizon_days"] == 7 and m["lookback_days"] == 28 and m["windows"] == [7, 14, 28]
    assert m["columns"][:2] == ["origin", "article_id"] and m["columns"][-7:] == [f"target_{s}" for s in range(1, 8)]
    assert len(m["feature_names"]) == 16 and m["target_names"] == [f"target_{s}" for s in range(1, 8)]
    assert m["split_definition_sha256"] == splits.definition_sha256(cfg)
    assert m["source_counts_manifest_sha256"] == ds.sha256_file(built["counts_manifest"])
    assert m["sample_checks"]["checks_each"] == 31 and len(m["sample_checks"]["origins"]) == 2
    assert m["calendar"]["rows"] == 6 * 7
    expected = ds.eligible_per_origin(counts, built["origins"], 28)
    assert [f["rows"] for f in m["files"]] == [expected[o] for o in built["origins"]]
    assert m["totals"]["rows"] == sum(expected.values()) == sum(f["rows"] for f in m["files"])
    assert (built["dir"] / ds.MANIFEST_FILE).exists() and not list(built["dir"].glob("*.tmp"))


def test_written_files_equal_the_assembled_frames(built, cfg, counts):
    manifest_path = built["dir"] / ds.MANIFEST_FILE
    for origin in built["origins"]:
        assert ds.read_origin_verified(manifest_path, origin).equals(frame_for(counts, cfg, origin))


def test_target_events_in_the_manifest_match_the_counts(built, counts):
    for entry in built["manifest"]["files"]:
        origin = D.fromisoformat(entry["origin"])
        window = counts.filter((pl.col("date") > origin) & (pl.col("date") <= origin + timedelta(days=7)))
        eligible = pl.read_parquet(built["dir"] / entry["file"]).select("article_id")
        assert entry["target_events"] == int(window.join(eligible, on="article_id", how="semi")["n_events"].sum() or 0)


def test_a_fresh_dataset_verifies_cleanly(built, cfg):
    checks = verify(built["dir"], built["counts_manifest"], cfg)
    assert checks and all(c["ok"] for c in checks), [c for c in checks if not c["ok"]]


def test_progress_callback_is_called_once_per_origin(tmp_path, cfg, counts):
    cm = tmp_path / "c.json"
    cm.write_text("{}", encoding="utf-8")
    origins = ds.select_origins(cfg, "train", 300)
    seen = []
    ds.build_dataset(counts, cfg, "train", origins, tmp_path / "o", cm, every=300,
                     progress=lambda i, n, o, rows, mean_s: seen.append((i, n, o)))
    assert seen == [(i + 1, len(origins), o) for i, o in enumerate(origins)]


def test_origin_without_eligible_articles_is_written_and_verified(tmp_path, cfg):
    sparse = make_counts([("A", DATA_START, 1), ("A", LAST_VISIBLE, 1)])  # nothing sells in between
    cm = tmp_path / "c.json"
    cm.write_text("{}", encoding="utf-8")
    origins = ds.select_origins(cfg, "train", 300)
    manifest = ds.build_dataset(sparse, cfg, "train", origins, tmp_path / "o", cm, every=300, check_origins=origins)
    assert 0 in [f["rows"] for f in manifest["files"]]
    assert all(c["ok"] for c in ds.verify_output(tmp_path / "o" / ds.MANIFEST_FILE, cfg, cm))
    empty = ds.read_origin_verified(tmp_path / "o" / ds.MANIFEST_FILE, origins[-1])
    assert empty.height == 0 and dict(empty.schema) == ds.dataset_schema(of.WINDOWS, 7)


# ---------------------------------------------------------------- build refusals


def build_small(counts, cfg, out, cm, **kw):
    origins = ds.select_origins(cfg, "train", 300)
    return ds.build_dataset(counts, cfg, "train", origins, out, cm, every=300, **kw)


@pytest.fixture
def cm(tmp_path):
    path = tmp_path / "counts.manifest.json"
    path.write_text("{}", encoding="utf-8")
    return path


def test_existing_dataset_is_not_replaced_without_overwrite(tmp_path, cfg, counts, cm):
    out = tmp_path / "o"
    build_small(counts, cfg, out, cm)
    before = (out / ds.MANIFEST_FILE).read_bytes()
    with pytest.raises(ds.DatasetError, match="already contains"):
        build_small(counts, cfg, out, cm)
    assert (out / ds.MANIFEST_FILE).read_bytes() == before


def test_leftovers_of_an_interrupted_run_need_overwrite(tmp_path, cfg, counts, cm):
    out = tmp_path / "o"
    build_small(counts, cfg, out, cm)
    (out / ds.MANIFEST_FILE).unlink()  # what an interrupted run looks like: files, no manifest
    with pytest.raises(ds.DatasetError, match="already contains"):
        build_small(counts, cfg, out, cm)


def test_overwrite_replaces_our_files_only(tmp_path, cfg, counts, cm):
    out = tmp_path / "o"
    build_small(counts, cfg, out, cm)
    stray = out / "origin_1999-01-01.parquet"
    stray.write_bytes(b"old")
    other = out / "notes.txt"
    other.write_text("keep me", encoding="utf-8")
    build_small(counts, cfg, out, cm, overwrite=True)
    assert not stray.exists() and other.read_text(encoding="utf-8") == "keep me"
    assert all(c["ok"] for c in ds.verify_output(out / ds.MANIFEST_FILE, cfg, cm))


def test_the_test_split_is_locked(tmp_path, cfg, counts, cm):
    origins = ds.select_origins(cfg, "test", 50)
    with pytest.raises(splits.SplitLockedError):
        ds.build_dataset(counts, cfg, "test", origins, tmp_path / "o", cm, every=50)
    assert not (tmp_path / "o").exists()


def test_origins_of_another_split_are_refused(tmp_path, cfg, counts, cm):
    with pytest.raises(ds.DatasetError, match="not a forecast origin of the train split"):
        ds.build_dataset(counts, cfg, "train", ds.select_origins(cfg, "validation", 10), tmp_path / "o", cm)
    with pytest.raises(ds.DatasetError, match="no origins"):
        ds.build_dataset(counts, cfg, "train", [], tmp_path / "o", cm)
    with pytest.raises(ds.DatasetError, match="unknown split"):
        ds.build_dataset(counts, cfg, "dev", [D(2019, 1, 1)], tmp_path / "o", cm)


def test_a_row_count_that_disagrees_with_the_planner_stops_the_run(tmp_path, cfg, counts, cm, monkeypatch):
    real = ds.eligible_per_origin
    monkeypatch.setattr(ds, "eligible_per_origin", lambda *a, **k: {o: n + 1 for o, n in real(*a, **k).items()})
    with pytest.raises(ds.DatasetError, match="independent eligible-article count"):
        build_small(counts, cfg, tmp_path / "o", cm)
    assert not (tmp_path / "o" / ds.MANIFEST_FILE).exists()


def test_a_failing_check_stops_the_run_before_any_manifest(tmp_path, cfg, counts, cm, monkeypatch):
    monkeypatch.setattr(ds, "_all_checks", lambda *a: [{"name": "made_up_check", "ok": False, "detail": "x"}])
    origins = ds.select_origins(cfg, "train", 300)
    with pytest.raises(ds.DatasetError, match="made_up_check"):
        ds.build_dataset(counts, cfg, "train", origins, tmp_path / "o", cm, every=300, check_origins=origins[:1])
    assert not (tmp_path / "o" / ds.MANIFEST_FILE).exists()


def test_write_leaves_no_temporary_files_and_returns_the_hash(tmp_path):
    frame = pl.DataFrame({"a": [1, 2, 3]})
    info = ds.write_parquet_verified(frame, tmp_path / "x.parquet")
    assert info["rows"] == 3 and info["sha256"] == ds.sha256_file(tmp_path / "x.parquet")
    assert info["bytes"] == (tmp_path / "x.parquet").stat().st_size and not list(tmp_path.glob("*.tmp"))


# ---------------------------------------------------------------- verify must catch broken datasets


def rewrite(folder, index, mutate):
    """Replace one origin file with a changed frame and make the manifest agree on size and hash."""
    manifest_path = folder / ds.MANIFEST_FILE
    m = json.loads(manifest_path.read_text(encoding="utf-8"))
    entry = m["files"][index]
    new = mutate(pl.read_parquet(folder / entry["file"]))
    info = ds.write_parquet_verified(new, folder / entry["file"])
    entry["sha256"], entry["bytes"] = info["sha256"], info["bytes"]
    manifest_path.write_text(json.dumps(m), encoding="utf-8")


def edit_manifest(folder, mutate):
    path = folder / ds.MANIFEST_FILE
    m = json.loads(path.read_text(encoding="utf-8"))
    mutate(m)
    path.write_text(json.dumps(m), encoding="utf-8")


def first_with_rows(built):
    return next(i for i, f in enumerate(built["manifest"]["files"]) if f["rows"] >= 2)


@pytest.mark.parametrize(
    "case,expected",
    [
        ("flip_byte", "files_sha256"),
        ("delete_file", "files_present"),
        ("drop_row", "files_rows"),
        ("wrong_origin_column", "files_content"),
        ("duplicate_article", "files_content"),
        ("negative_target", "files_content"),
        ("null_feature", "files_content"),
        ("wrong_schema", "files_schema"),
        ("changed_target_total", "files_target_events"),
        ("stray_file", "no_unlisted_files"),
        ("totals_edited", "totals_match"),
        ("calendar_weekday", "calendar_file"),
        ("calendar_missing", "calendar_file"),
        ("counts_changed", "source_counts_match"),
        ("origin_dropped", "origins_match_config"),
        ("origin_dropped", "files_listed_for_all_origins"),
    ],
)
def test_verify_catches_corruption(built, copy_of_built, cfg, case, expected):
    folder, counts_manifest = copy_of_built
    i = first_with_rows(built)
    name = built["manifest"]["files"][i]["file"]
    if case == "flip_byte":
        data = bytearray((folder / name).read_bytes())
        data[len(data) // 2] ^= 0xFF
        (folder / name).write_bytes(bytes(data))
    elif case == "delete_file":
        (folder / name).unlink()
    elif case == "drop_row":
        rewrite(folder, i, lambda f: f.slice(1))
    elif case == "wrong_origin_column":
        rewrite(folder, i, lambda f: f.with_columns(pl.lit(D(1999, 1, 1)).alias("origin")))
    elif case == "duplicate_article":
        rewrite(folder, i, lambda f: pl.concat([f, f.head(1)]))
        edit_manifest(folder, lambda m: m["files"][i].update(rows=m["files"][i]["rows"] + 1))
    elif case == "negative_target":
        rewrite(folder, i, lambda f: f.with_columns(pl.when(pl.int_range(pl.len()) == 0).then(-1).otherwise(pl.col("target_1")).cast(pl.Int32).alias("target_1")))
    elif case == "null_feature":
        rewrite(folder, i, lambda f: f.with_columns(pl.when(pl.int_range(pl.len()) == 0).then(None).otherwise(pl.col("sum_7")).alias("sum_7")))
    elif case == "wrong_schema":
        rewrite(folder, i, lambda f: f.with_columns(pl.col("sum_7").cast(pl.Int32)))
    elif case == "changed_target_total":
        rewrite(folder, i, lambda f: f.with_columns((pl.col("target_1") + 1).alias("target_1")))
    elif case == "stray_file":
        (folder / "origin_2000-01-01.parquet").write_bytes(b"x")
    elif case == "totals_edited":
        edit_manifest(folder, lambda m: m["totals"].update(rows=m["totals"]["rows"] + 1))
    elif case == "calendar_weekday":
        cal_path = folder / ds.CALENDAR_FILE
        info = ds.write_parquet_verified(
            pl.read_parquet(cal_path).with_columns(((pl.col("weekday") % 7) + 1).cast(pl.Int32).alias("weekday")), cal_path
        )
        edit_manifest(folder, lambda m: m["calendar"].update(sha256=info["sha256"], bytes=info["bytes"]))
    elif case == "calendar_missing":
        (folder / ds.CALENDAR_FILE).unlink()
    elif case == "counts_changed":
        counts_manifest.write_text('{"file": "something else"}', encoding="utf-8")
    elif case == "origin_dropped":
        edit_manifest(folder, lambda m: m["origins"].pop())
    assert expected in failed(folder, counts_manifest, cfg)


def test_verify_catches_a_changed_split_config(built, copy_of_built, cfg):
    folder, counts_manifest = copy_of_built
    other = dict(cfg, horizon_days=6)
    assert "split_definition_matches" in failed(folder, counts_manifest, other)
    other = dict(cfg, train_first_origin=D(2018, 10, 18))
    assert "split_definition_matches" in failed(folder, counts_manifest, other)


def test_verify_handles_a_missing_or_incomplete_manifest(tmp_path, built, copy_of_built, cfg):
    folder, counts_manifest = copy_of_built
    (folder / ds.MANIFEST_FILE).unlink()
    assert failed(folder, counts_manifest, cfg) == {"manifest_readable"}
    folder2 = tmp_path / "second"
    shutil.copytree(built["dir"], folder2)
    edit_manifest(folder2, lambda m: m.pop("totals"))
    assert failed(folder2, counts_manifest, cfg) == {"manifest_readable"}
    (folder2 / ds.MANIFEST_FILE).write_text("not json", encoding="utf-8")
    assert failed(folder2, counts_manifest, cfg) == {"manifest_readable"}


def test_read_origin_verified_refuses_unknown_origins_and_tampered_files(built, copy_of_built):
    folder, _ = copy_of_built
    manifest_path = folder / ds.MANIFEST_FILE
    with pytest.raises(ds.DatasetError, match="not in the dataset"):
        ds.read_origin_verified(manifest_path, D(1999, 1, 1))
    i = first_with_rows(built)
    name = built["manifest"]["files"][i]["file"]
    origin = D.fromisoformat(built["manifest"]["files"][i]["origin"])
    data = bytearray((folder / name).read_bytes())
    data[len(data) // 2] ^= 0xFF
    (folder / name).write_bytes(bytes(data))
    with pytest.raises(ds.DatasetError, match="does not match the manifest"):
        ds.read_origin_verified(manifest_path, origin)


# ---------------------------------------------------------------- dry run


def test_plan_reports_exact_rows_and_a_consistent_sample(cfg, counts):
    plan = ds.make_plan(counts, cfg, "validation", every=10, sample_k=3)
    assert ds.plan_ok(plan)
    assert len(plan["sample"]) == 3 and plan["n_columns"] == 2 + 16 + 7
    assert plan["eligible"] == ds.eligible_per_origin(counts, splits.origins(cfg, "validation"), 28)
    assert plan["selected"] == splits.origins(cfg, "validation")[::10]
    for s in plan["sample"]:
        assert s["rows"] == s["planner_rows"] and s["n_checks"] == 31 and s["bytes"] > 0 and s["mem_bytes"] > 0


def test_plan_report_shows_the_options_table(cfg, counts):
    plan = ds.make_plan(counts, cfg, "validation", every=10, sample_k=3)
    text = ds.format_plan_report(plan)
    allo = plan["all_origins"]
    for n in ds.OPTION_EVERY:
        chosen = allo[::n]
        rows = sum(plan["eligible"][o] for o in chosen)
        assert f"{n:>6}{len(chosen):>9}{rows:>14,}" in text
    assert "dry run: nothing was written" in text and "planner_rows_match_built" in text
    assert "31 independent checks" in text and "RESULT: plan is consistent" in text


def test_plan_without_checks_and_with_a_wrong_planner(cfg, counts, monkeypatch):
    plan = ds.make_plan(counts, cfg, "validation", every=25, sample_k=2, run_checks=False)
    assert ds.plan_ok(plan) and all(s["n_checks"] == 0 for s in plan["sample"])
    real = ds.eligible_per_origin
    monkeypatch.setattr(ds, "eligible_per_origin", lambda *a, **k: {o: n + 1 for o, n in real(*a, **k).items()})
    bad = ds.make_plan(counts, cfg, "validation", every=25, sample_k=2)
    assert not ds.plan_ok(bad)
    assert "[FAIL] planner_rows_match_built" in ds.format_plan_report(bad)
    assert "SOME CHECKS FAILED" in ds.format_plan_report(bad)


def test_plan_does_not_leave_files_behind(cfg, counts, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    ds.make_plan(counts, cfg, "validation", every=25, sample_k=2)
    assert list(tmp_path.iterdir()) == []


def test_build_and_verify_reports(built, cfg):
    checks = verify(built["dir"], built["counts_manifest"], cfg)
    text = ds.format_build_report(built["manifest"], built["dir"], checks)
    assert "origin dataset built" in text and "6 origins" in text and "31 checks at 2 origins" in text
    assert "RESULT: all checks passed" in text
    bad = checks + [{"name": "x", "ok": False, "detail": "y"}]
    assert "SOME CHECKS FAILED" in ds.format_verify_report(built["dir"] / ds.MANIFEST_FILE, bad)


# ---------------------------------------------------------------- command line


def write_config(tmp_path: Path) -> Path:
    config = {"splits": dict(REAL_SPLITS), "canonical": {"output_dir": str(tmp_path)}}
    path = tmp_path / "data.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return path


def test_default_output_dir_is_inside_the_processed_folder(tmp_path):
    config = {"canonical": {"output_dir": str(tmp_path)}}
    assert ds.default_output_dir(config, "train") == tmp_path / "origin_dataset" / "train"


def test_the_test_split_cannot_be_requested_from_the_command_line(tmp_path):
    with pytest.raises(SystemExit) as exc:
        ds.main(["--config", str(write_config(tmp_path)), "--split", "test"])
    assert exc.value.code == 2


def test_write_and_verify_cannot_be_combined(tmp_path):
    with pytest.raises(SystemExit) as exc:
        ds.main(["--config", str(write_config(tmp_path)), "--split", "train", "--write", "--verify"])
    assert exc.value.code == 2


def test_main_returns_2_when_the_counts_file_is_missing(tmp_path, capsys):
    assert ds.main(["--config", str(write_config(tmp_path)), "--split", "validation"]) == 2
    assert "Could not complete" in capsys.readouterr().err


def test_main_returns_2_for_a_bad_every_and_a_missing_dataset(tmp_path, capsys):
    path = write_config(tmp_path)
    assert ds.main(["--config", str(path), "--split", "train", "--every", "0"]) == 2
    assert "every must be a positive integer" in capsys.readouterr().err
    assert ds.main(["--config", str(path), "--split", "train", "--verify"]) == 2
    assert "no dataset manifest" in capsys.readouterr().err
