"""Tests for hm_forecast.evaluation.slice_analysis (tiny synthetic runs plus hand-made bucket results)."""

from __future__ import annotations

import json
import math
from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest

torch = pytest.importorskip("torch")

from test_training_loader import DATA_START, LAST_VISIBLE, cfg, world  # noqa: E402,F401  (fixtures and constants)

from hm_forecast.evaluation import report_figures as rf  # noqa: E402
from hm_forecast.evaluation import slice_analysis as sa  # noqa: E402
from hm_forecast.features import origin_dataset as ds  # noqa: E402
from hm_forecast.training import loader as ld  # noqa: E402
from hm_forecast.training import model as md  # noqa: E402
from hm_forecast.training import train as tr  # noqa: E402

NAMES = ["sum_28", "days_since_first_sale", "unknown_age", "zero_share_7"]


def feats(sums, ages, unknown):
    n = len(sums)
    f = np.zeros((n, 4), np.float32)
    f[:, 0] = np.log1p(np.array(sums, dtype=np.float64))
    f[:, 1] = np.log1p(np.array(ages, dtype=np.float64))
    f[:, 2] = np.array(unknown, dtype=np.float64)
    return f


# ---------------------------------------------------------------- buckets by hand


def test_bucket_edges_by_hand():
    sums = [0, 1, 2, 3, 9, 10, 29, 30, 500]
    f = feats(sums, [5] * 9, [False] * 9)
    assert sa.assign_buckets(f, NAMES)["sales_28d"].tolist() == [-1, 0, 0, 1, 1, 2, 2, 3, 3]
    ages = [0, 27, 28, 89, 90, 400]
    g = feats([5] * 6, ages, [False] * 6)
    assert sa.assign_buckets(g, NAMES)["article_age"].tolist() == [0, 0, 1, 1, 2, 2]


def test_unknown_age_overrides_the_age_value():
    f = feats([5, 5, 5], [3, 60, 300], [True, True, False])
    assert sa.assign_buckets(f, NAMES)["article_age"].tolist() == [3, 3, 2]


def test_a_missing_feature_is_reported():
    with pytest.raises(sa.SliceError, match="unknown_age"):
        sa.assign_buckets(np.zeros((2, 2), np.float32), ["sum_28", "days_since_first_sale"])


def test_every_bucket_label_has_a_number():
    f = feats(list(range(1, 200)), list(range(1, 199)) + [5], [False] * 199)
    ids = sa.assign_buckets(f, NAMES)
    for s, labels in sa.BUCKETS.items():
        assert set(ids[s].tolist()) <= set(range(len(labels))) and len(labels) == 4
    assert set(ids["sales_28d"].tolist()) == {0, 1, 2, 3}


# ---------------------------------------------------------------- real checkpoints on tiny data


@pytest.fixture(scope="module")
def sworld(world, cfg, tmp_path_factory):  # noqa: F811
    base = tmp_path_factory.mktemp("slices")
    counts = world["counts"].filter(~pl.col("article_id").is_in(["0000000000", "0000000001"]))
    extra_rows = [("0000000000", DATA_START + timedelta(days=k), 4) for k in range(0, (LAST_VISIBLE - DATA_START).days + 1, 3)]
    extra_rows += [("0000000001", date(2020, 5, 25) + timedelta(days=k), 2) for k in range(0, 60, 4)]
    extra = pl.DataFrame(extra_rows, schema=counts.schema, orient="row")
    counts = pl.concat([counts, extra])
    cm = base / "c.json"
    cm.write_text('{"file": "x"}')
    origins = ds.select_origins(cfg, "validation", 4)
    val_dir = base / "validation"
    ds.build_dataset(counts, cfg, "validation", origins, val_dir, cm, every=4, check_origins=ds.sample_origins(origins, 2))
    train_origins = ds.select_origins(cfg, "train", 100)
    train_dir = base / "train"
    ds.build_dataset(counts, cfg, "train", train_origins, train_dir, cm, every=100, check_origins=ds.sample_origins(train_origins, 2))
    dirs = {"attributes": world["attrs"], "embeddings": world["emb"]}
    split_dirs = {"train": train_dir, "validation": val_dir}
    models = base / "models"
    for use_text, prefix in ((False, "nt"), (True, "tx")):
        for seed in (0, 1):
            name = f"{prefix}{seed}"
            tc = tr.TrainConfig(use_text=use_text, epochs=2, batch_size=16, eval_batch_size=64, hidden=16, lr=5e-3, seed=seed)
            out = tr.train_run(cfg, tc, dirs, split_dirs, models / name, log=lambda *_: None)
            tr.write_report(models / name, tc, out, None, tr.run_checks(out, tc), cfg)
    return {"cfg": cfg, "dirs": dirs, "val_dir": val_dir, "models": models}


def load(sworld, name):
    return sa.load_best_model(sworld["models"], name, sworld["cfg"], sworld["dirs"], sworld["val_dir"])


def test_buckets_partition_the_rows_and_add_up_to_the_saved_score(sworld):
    model, loader, info = load(sworld, "nt0")
    res = sa.score_slices(model, loader)
    for s, labels in sa.BUCKETS.items():
        assert res[s]["unassigned_rows"] == 0
        assert sum(b["n_rows"] for b in res[s]["buckets"].values() if b) == loader.n_rows * 7
        assert all(res[s]["buckets"][lab] is not None for lab in labels), (s, [k for k, v in res[s]["buckets"].items() if v is None])
        assert sa.overall_from_buckets(res[s]) == pytest.approx(info["report"]["validation_best_rounded"]["mean_pinball"], rel=1e-9)
        assert sa.overall_from_buckets(res[s], "wql") != 0


def test_bucket_scores_match_a_separate_calculation(sworld):
    model, loader, _ = load(sworld, "tx1")
    res = sa.score_slices(model, loader)
    tau = np.array(mt_levels())
    got = {k: [] for k in range(4)}
    model.eval()
    with torch.no_grad():
        for b in loader.iter_epoch(0):
            q = np.rint(model(ld.to_torch(b)).numpy().astype(np.float64))
            ids = sa.assign_buckets(b.features, loader.feature_names)["sales_28d"]
            d = b.target.astype(np.float64)[..., None] - q
            pin = np.maximum(tau * d, (tau - 1) * d).mean(axis=(1, 2))  # per row, over days and levels
            for k in range(4):
                got[k] += pin[ids == k].tolist()
    for k, lab in enumerate(sa.BUCKETS["sales_28d"]):
        assert res["sales_28d"]["buckets"][lab]["mean_pinball"] == pytest.approx(np.mean(got[k]), rel=1e-9)
        assert res["sales_28d"]["buckets"][lab]["n_rows"] == 7 * len(got[k])


def mt_levels():
    from hm_forecast.evaluation import metrics as mt

    return mt.QUANTILE_LEVELS


def test_loaded_model_uses_text_only_when_it_was_trained_with_it(sworld):
    for name, use_text in (("nt0", False), ("tx0", True)):
        model, loader, info = load(sworld, name)
        assert loader.with_text is use_text and info["use_text"] is use_text and (model.text_dim is not None) is use_text
        assert info["epoch"] == info["report"]["best_epoch"] and info["seed"] == int(name[-1])


def test_a_checkpoint_from_another_split_definition_is_refused(sworld, tmp_path):
    import shutil

    shutil.copytree(sworld["models"] / "nt0", tmp_path / "nt0")
    ck = torch.load(tmp_path / "nt0" / "best.pt", weights_only=False)
    ck["meta"]["split_definition_sha256"] = "0" * 64
    torch.save(ck, tmp_path / "nt0" / "best.pt")
    with pytest.raises(sa.SliceError, match="another split definition"):
        sa.load_best_model(tmp_path, "nt0", sworld["cfg"], sworld["dirs"], sworld["val_dir"])
    with pytest.raises(sa.SliceError, match="cannot read run"):
        sa.load_best_model(tmp_path, "missing", sworld["cfg"], sworld["dirs"], sworld["val_dir"])


def test_a_checkpoint_with_other_features_is_refused(sworld, tmp_path):
    import shutil

    shutil.copytree(sworld["models"] / "nt0", tmp_path / "nt0")
    ck = torch.load(tmp_path / "nt0" / "best.pt", weights_only=False)
    ck["meta"]["feature_names"] = ck["meta"]["feature_names"][::-1]
    torch.save(ck, tmp_path / "nt0" / "best.pt")
    with pytest.raises(sa.SliceError, match="differ from the ones the model was trained on"):
        sa.load_best_model(tmp_path, "nt0", sworld["cfg"], sworld["dirs"], sworld["val_dir"])


def test_full_pipeline_on_the_tiny_runs(sworld, tmp_path):
    groups = {"no text": [], "text": []}
    for label, prefix in (("no text", "nt"), ("text", "tx")):
        for seed in (0, 1):
            model, loader, info = load(sworld, f"{prefix}{seed}")
            info["slices"] = sa.score_slices(model, loader)
            groups[label].append(info)
    agg = sa.aggregate(groups)
    paths = [tmp_path / "slices.md", tmp_path / "slices.json", tmp_path / "fig_slices.png"]
    paths[0].write_text(sa.format_tables(agg))
    paths[1].write_text(json.dumps(agg))
    pytest.importorskip("matplotlib")
    sa.fig_slices(agg, paths[2])
    checks = sa.run_checks(groups, loader.n_rows, paths)
    assert all(c["ok"] for c in checks), [c for c in checks if not c["ok"]]
    assert abs(sum(e["share_of_rows"] for e in agg["slices"]["sales_28d"]) - 1) < 1e-12


# ---------------------------------------------------------------- aggregation by hand


def fake_run(seed, use_text, pins, rows=(10, 20, 30, 40), epoch=2, report_pin=None):
    slices = {}
    pins = {**pins, "article_age": pins["sales_28d"]}
    for s, labels in sa.BUCKETS.items():
        slices[s] = {"unassigned_rows": 0, "buckets": {lab: {"n_rows": 7 * n, "mean_pinball": pins[s][i], "wql": 0.5}
                                                      for i, (lab, n) in enumerate(zip(labels, rows))}}
    overall = sum(7 * n * p for n, p in zip(rows, pins["sales_28d"])) / (7 * sum(rows))
    return {"seed": seed, "use_text": use_text, "epoch": epoch, "name": f"r{seed}", "slices": slices,
            "report": {"best_epoch": epoch, "validation_best_rounded": {"mean_pinball": overall if report_pin is None else report_pin}}}


PINS_A = {0: {"sales_28d": [0.50, 0.60, 0.40, 0.30], "article_age": "same"},
          1: {"sales_28d": [0.52, 0.58, 0.42, 0.28], "article_age": "same"},
          2: {"sales_28d": [0.48, 0.62, 0.38, 0.32], "article_age": "same"}}
PINS_B = {0: {"sales_28d": [0.47, 0.60, 0.40, 0.30], "article_age": "same"},
          1: {"sales_28d": [0.50, 0.58, 0.42, 0.28], "article_age": "same"},
          2: {"sales_28d": [0.44, 0.62, 0.38, 0.32], "article_age": "same"}}


def fake_groups():
    return {"no text": [fake_run(s, False, PINS_A[s]) for s in range(3)], "text": [fake_run(s, True, PINS_B[s]) for s in range(3)]}


def test_aggregate_by_hand():
    agg = sa.aggregate(fake_groups())
    first = agg["slices"]["sales_28d"][0]
    assert first["bucket"] == "1-2" and first["groups"]["no text"]["mean"] == pytest.approx(0.50)
    assert first["groups"]["text"]["values"] == pytest.approx([0.47, 0.50, 0.44])
    p = first["paired"]
    assert p["diffs"] == pytest.approx([-0.03, -0.02, -0.04]) and p["mean"] == pytest.approx(-0.03)
    assert p["sd"] == pytest.approx(0.01) and p["ci95"] == pytest.approx([-0.03 - 4.303 * 0.01 / math.sqrt(3), -0.03 + 4.303 * 0.01 / math.sqrt(3)])
    assert p["ci_excludes_zero"] is True and p["relative"] == pytest.approx(-0.03 / 0.50)
    second = agg["slices"]["sales_28d"][1]["paired"]
    assert second["diffs"] == pytest.approx([0, 0, 0]) and second["ci_excludes_zero"] is False
    assert [e["share_of_rows"] for e in agg["slices"]["sales_28d"]] == pytest.approx([0.1, 0.2, 0.3, 0.4])
    assert agg["slices"]["sales_28d"][3]["n_article_days"] == 7 * 40


def test_an_empty_bucket_gives_no_numbers_instead_of_a_crash():
    groups = fake_groups()
    for runs in groups.values():
        for r in runs:
            r["slices"]["article_age"]["buckets"]["unknown"] = None
    agg = sa.aggregate(groups)
    e = agg["slices"]["article_age"][3]
    assert e["groups"]["no text"] is None and "paired" not in e and e["n_article_days"] is None
    assert "n/a" in sa.format_tables(agg)


def test_overall_from_buckets_is_the_row_weighted_mean():
    r = fake_run(0, False, PINS_A[0])["slices"]["sales_28d"]
    assert sa.overall_from_buckets(r) == pytest.approx((10 * 0.50 + 20 * 0.60 + 30 * 0.40 + 40 * 0.30) / 100)


def test_tables_text():
    t = sa.format_tables(sa.aggregate(fake_groups()))
    assert "## By events in the last 28 days" in t and "## By days since first sale" in t
    assert "| 1-2 | 10.0% | 0.5000 ± 0.0200 | 0.4700 ± 0.0300 | -0.0300 | [-0.0548, -0.0052] | yes | -6.00% |" in t
    assert "| 3-9 | 20.0% |" in t and "text minus no text" in t and "no" in t


def test_figure_is_drawn(tmp_path):
    pytest.importorskip("matplotlib")
    from matplotlib import image as mimg

    sa.fig_slices(sa.aggregate(fake_groups()), tmp_path / "f.png")
    img = mimg.imread(tmp_path / "f.png")[..., :3]
    blue = np.array([0x25, 0x7D, 0xE0]) / 255
    assert img.shape[1] > 400 and (np.abs(img - blue).max(axis=2) < 0.04).sum() > 20
    with pytest.raises(sa.SliceError, match="two groups"):
        sa.fig_slices(sa.aggregate({"only": fake_groups()["text"]}), tmp_path / "g.png")


# ---------------------------------------------------------------- checks catch problems


def failed(checks):
    return {c["name"] for c in checks if not c["ok"]}


@pytest.fixture()
def files(tmp_path):
    out = []
    for n in ("a.md", "b.json", "c.png"):
        p = tmp_path / n
        p.write_bytes(b"x")
        out.append(p)
    return out


def test_checks_pass_and_catch_each_problem(files):
    ok = lambda g: sa.run_checks(g, 100, files)  # noqa: E731
    assert failed(ok(fake_groups())) == set()
    g = fake_groups()
    g["text"][0]["report"]["validation_best_rounded"]["mean_pinball"] += 1e-6
    assert "buckets_add_up_to_the_saved_score" in failed(ok(g))
    g = fake_groups()
    g["text"][1]["slices"]["sales_28d"]["unassigned_rows"] = 3
    assert "every_row_in_exactly_one_bucket" in failed(ok(g))
    g = fake_groups()
    g["no text"][2]["slices"]["article_age"]["buckets"]["90+ d"]["n_rows"] += 7
    assert {"every_row_in_exactly_one_bucket", "same_buckets_in_every_run"} <= failed(ok(g))
    g = fake_groups()
    for r in g["text"]:
        r["slices"]["article_age"]["buckets"]["unknown"] = None
    assert "no_empty_bucket" in failed(ok(g))
    g = fake_groups()
    g["text"][2]["seed"] = 9
    assert "groups_share_seeds" in failed(ok(g))
    g = fake_groups()
    g["text"][0]["use_text"] = False
    assert "text_flag_matches_group" in failed(ok(g))
    g = fake_groups()
    g["no text"][0]["epoch"] = 1
    assert "best_epoch_matches_report" in failed(ok(g))
    files[0].write_bytes(b"")
    assert "files_written" in failed(ok(fake_groups()))
    assert "runs_found" in failed(sa.run_checks({"a": []}, 100, files))


# ---------------------------------------------------------------- CLI


def test_cli_could_not_run(tmp_path, capsys):
    assert sa.main(["--config", str(tmp_path / "nope.yaml")]) == 2
    assert sa.main(["--config", str(tmp_path / "nope.yaml"), "--group", "bad"]) == 2
    assert "could not run" in capsys.readouterr().err


def test_pairing_is_by_seed_not_by_position():
    g = fake_groups()
    g["text"] = [g["text"][2], g["text"][0], g["text"][1]]  # same seeds, other order
    g["no text"] = [g["no text"][1], g["no text"][2], g["no text"][0]]
    p = sa.aggregate(g)["slices"]["sales_28d"][0]["paired"]
    assert p["diffs"] == pytest.approx([-0.03, -0.02, -0.04]) and p["mean"] == pytest.approx(-0.03)


def test_cli_exit_codes_follow_the_checks(tmp_path, monkeypatch, capsys):
    pytest.importorskip("matplotlib")
    by_name = {}
    for label, text in (("a", False), ("b", True)):
        for s in range(3):
            by_name[f"{label}{s}"] = fake_run(s, text, (PINS_A if not text else PINS_B)[s])
    monkeypatch.setattr(sa.yaml, "safe_load", lambda *_: {})
    monkeypatch.setattr(sa.splits, "settings", lambda *_: {})
    monkeypatch.setattr(sa.ds, "default_output_dir", lambda *_: tmp_path)
    cfgf = tmp_path / "d.yaml"
    cfgf.write_text("x: 1")

    class L:
        n_rows = 100

    def fake_load(models_dir, name, cfg, dirs, val_dir):
        return None, L(), {k: v for k, v in by_name[name].items() if k != "slices"}

    monkeypatch.setattr(sa, "load_best_model", fake_load)
    monkeypatch.setattr(sa, "score_slices", lambda *_: None)
    # score_slices returns the fake slices for the run being loaded
    order = iter(by_name)
    current = {}
    monkeypatch.setattr(sa, "load_best_model", lambda m, name, c, d, v: (current.update(n=name), (None, L(), {k: x for k, x in by_name[name].items() if k != "slices"}))[1])
    monkeypatch.setattr(sa, "score_slices", lambda *_: by_name[current["n"]]["slices"])
    args = ["--config", str(cfgf), "--out-dir", str(tmp_path / "out"), "--group", "no text=a0,a1,a2", "--group", "text=b0,b1,b2"]
    assert sa.main(args) == 0
    assert (tmp_path / "out" / "fig_slices.png").is_file() and "RESULT" not in capsys.readouterr().err
    by_name["b1"]["epoch"] = 1  # no longer the epoch the report names
    assert sa.main(args) == 1
    assert "[FAIL] best_epoch_matches_report" in capsys.readouterr().out
