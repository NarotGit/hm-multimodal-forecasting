"""Tests for hm_forecast.evaluation.report_figures (hand-made run files; no training needed)."""

from __future__ import annotations

import json
import math
from datetime import date

import pytest
import yaml

from hm_forecast.data import splits
from hm_forecast.evaluation import metrics as mt
from hm_forecast.evaluation import report_figures as rf

REAL_SPLITS = {
    "horizon_days": 7, "lookback_days": 28, "origin_step_days": 1, "train_first_origin": date(2018, 10, 17),
    "validation_target_start": date(2020, 6, 3), "test_target_start": date(2020, 7, 29), "target_end": date(2020, 9, 22),
}
LEVELS = list(mt.QUANTILE_LEVELS)
N_ROWS = 7000


@pytest.fixture(scope="module")
def cfg():
    return splits.settings({"splits": dict(REAL_SPLITS)})


def result(pin, wql=0.5, mae=1.0, c80=0.9, c90=0.95, step0=None, below0=0.3, n=N_ROWS):
    step0 = pin if step0 is None else step0
    return {"n_rows": n, "mean_y": 1.6, "zero_share": 0.65, "mean_pinball": pin, "wql": wql, "mae_p50": mae, "coverage_80": c80, "coverage_90": c90,
            "pinball_by_level": [pin] * 19, "pinball_by_step": [step0 + 0.01 * d for d in range(7)],
            "below_rate": [below0 + 0.035 * i for i in range(19)], "crossing_rate": 0.0, "levels": LEVELS}


def baselines_json(cfg, n=N_ROWS):
    return {"split": "validation", "split_definition_sha256": splits.definition_sha256(cfg),
            "results": {"zero": result(0.82, 1.0, 1.64, 0.656, 0.656, n=n), "empirical_7": result(0.46, 0.56, 1.15, 0.907, 0.907, n=n),
                        "weekday_28": result(0.53, 0.65, 1.21, 0.854, 0.854, n=n)}}


def write_run(models, name, seed, use_text, raw_pin, cfg, epochs=3, comparable=True, n=N_ROWS, sha=None, best_epoch=None):
    d = models / name
    d.mkdir(parents=True, exist_ok=True)
    hist = []
    for e in range(1, epochs + 1):
        hist.append({"epoch": e, "train_loss": 0.4 - 0.01 * e, "seconds": 1.0,
                     "val": result(raw_pin + 0.02 * (epochs - e), c80=0.3, n=n), "val_rounded": result(raw_pin - 0.002 + 0.02 * (epochs - e), c80=0.92, n=n)})
    be = best_epoch or epochs
    rec = hist[be - 1]
    (d / "history.json").write_text(json.dumps(hist))
    (d / "report.json").write_text(json.dumps({
        "settings": {"seed": seed, "use_text": use_text, "epochs": epochs}, "split_definition_sha256": sha or splits.definition_sha256(cfg),
        "best_epoch": be, "validation_best": rec["val"], "validation_best_rounded": rec["val_rounded"], "comparable_with_baselines": comparable,
        "baselines_validation": None, "parameters": 1, "checks_passed": True}))


# raw validation pinball per (group, seed)
NT = {0: 0.4136, 1: 0.4121, 2: 0.4120}
TX = {0: 0.4110, 1: 0.4129, 2: 0.4134}


@pytest.fixture()
def models(tmp_path, cfg):
    m = tmp_path / "models"
    for s in range(3):
        write_run(m, "nt" if s == 0 else f"nt_s{s}", s, False, NT[s], cfg)
        write_run(m, "tx" if s == 0 else f"tx_s{s}", s, True, TX[s], cfg)
    return m


GROUPS = {"no text": ["nt", "nt_s1", "nt_s2"], "text": ["tx", "tx_s1", "tx_s2"]}


def loaded(models):
    return rf.load_groups(models, GROUPS)


# ---------------------------------------------------------------- numbers by hand


def test_mean_sd_by_hand():
    assert rf.mean_sd([1.0, 2.0, 3.0]) == (2.0, 1.0)
    assert rf.mean_sd([5.0]) == (5.0, None)
    assert rf.mean_sd([0.0, 4.0])[1] == pytest.approx(math.sqrt(8))
    with pytest.raises(rf.ReportError):
        rf.mean_sd([])


def test_paired_difference_by_hand():
    a, b = {0: 0.41, 1: 0.40, 2: 0.42}, {0: 0.40, 1: 0.41, 2: 0.43}
    d = rf.paired_difference(a, b)
    assert d["diffs"] == pytest.approx([-0.01, 0.01, 0.01]) and d["mean"] == pytest.approx(0.01 / 3)
    assert d["sd"] == pytest.approx(math.sqrt(1.3333333e-4), rel=1e-6)
    half = 4.303 * d["sd"] / math.sqrt(3)
    assert d["ci95"] == pytest.approx([d["mean"] - half, d["mean"] + half]) and d["ci_excludes_zero"] is False
    clear = rf.paired_difference({0: 1.0, 1: 1.0, 2: 1.0}, {0: 0.5, 1: 0.52, 2: 0.48})
    assert clear["ci_excludes_zero"] is True and clear["ci95"][1] < 0


def test_paired_difference_edge_cases():
    one = rf.paired_difference({0: 1.0}, {0: 0.9})
    assert one["sd"] is None and one["ci95"] is None and one["ci_excludes_zero"] is None and one["mean"] == pytest.approx(-0.1)
    with pytest.raises(rf.ReportError, match="same seeds"):
        rf.paired_difference({0: 1.0, 1: 1.0}, {0: 1.0, 2: 1.0})
    with pytest.raises(rf.ReportError, match="outside the supported range"):
        rf.paired_difference({i: 0.0 for i in range(22)}, {i: 1.0 for i in range(22)})


def test_summary_numbers_by_hand(models, cfg):
    s = rf.build_summary(loaded(models), baselines_json(cfg))
    nt_raw = [NT[i] for i in range(3)]
    assert s["groups"]["no text"]["raw"]["mean_pinball"]["mean"] == pytest.approx(sum(nt_raw) / 3)
    assert s["groups"]["no text"]["rounded"]["mean_pinball"]["values"] == pytest.approx([v - 0.002 for v in nt_raw])
    assert s["best_baseline"] == "empirical_7"
    want = sum(nt_raw) / 3 - 0.46
    assert s["vs_best_baseline"]["no text"]["raw"]["mean_diff"] == pytest.approx(want)
    assert s["vs_best_baseline"]["no text"]["raw"]["relative"] == pytest.approx(want / 0.46)
    p = s["paired"]["raw_mean_pinball"]
    assert p["diffs"] == pytest.approx([TX[i] - NT[i] for i in range(3)]) and s["paired"]["a"] == "no text" and s["paired"]["b"] == "text"
    assert s["groups"]["text"]["best_epochs"] == [3, 3, 3] and s["groups"]["text"]["seeds"] == [0, 1, 2]
    # by-day and by-level vectors are averaged across seeds
    assert s["groups"]["no text"]["rounded"]["pinball_by_step"]["mean"][0] == pytest.approx(sum(v - 0.002 for v in nt_raw) / 3)
    assert len(s["groups"]["text"]["rounded"]["below_rate"]["mean"]) == 19


def test_single_group_has_no_paired_section(models, cfg):
    g = rf.load_groups(models, {"only": ["nt"]})
    s = rf.build_summary(g, baselines_json(cfg))
    assert s["paired"] is None and s["groups"]["only"]["raw"]["mean_pinball"]["sd"] is None
    assert "Paired by seed" not in rf.format_tables(s) and "±" not in rf.format_tables(s).split("## Pinball by forecast day")[0].split("| only")[1]


# ---------------------------------------------------------------- tables


def test_tables_text(models, cfg):
    t = rf.format_tables(rf.build_summary(loaded(models), baselines_json(cfg)))
    assert "| baseline empirical_7 | 0.4600 | 0.5600 | 1.1500 | 0.9070 |" in t
    assert "| no text (whole events, 3 seeds) |" in t and "| text (raw, 3 seeds) |" in t and " ± " in t
    assert "## Paired by seed: text minus no text" in t and "s0: -0.0026" in t and "s2: +0.0014" in t
    assert "Best baseline: empirical_7" in t and "| no text | 0 | " not in t
    assert "| text | tx_s2 | 2 | 3 | 0.4134 |" in t
    assert "d1 | d2 | d3 | d4 | d5 | d6 | d7" in t


# ---------------------------------------------------------------- loading refuses bad input


def test_missing_run_and_old_report(models, cfg):
    with pytest.raises(rf.ReportError, match="cannot read"):
        rf.load_run(models, "nope")
    rep = json.loads((models / "nt" / "report.json").read_text())
    del rep["validation_best_rounded"]
    (models / "nt" / "report.json").write_text(json.dumps(rep))
    with pytest.raises(rf.ReportError, match="lacks 'validation_best_rounded'"):
        rf.load_run(models, "nt")


def test_baselines_must_match_the_split_definition(tmp_path, cfg):
    p = tmp_path / "b.json"
    good = baselines_json(cfg)
    p.write_text(json.dumps(good))
    assert rf.load_baselines(p, cfg)["results"]["zero"]["mean_pinball"] == 0.82
    for bad in ({**good, "split": "train"}, {**good, "split_definition_sha256": "0" * 64}):
        p.write_text(json.dumps(bad))
        with pytest.raises(rf.ReportError, match="another split"):
            rf.load_baselines(p, cfg)


def test_parse_group():
    assert rf.parse_group("text = a, b ,c") == ("text", ["a", "b", "c"])
    for bad in ("nolabel", "=a", "x="):
        with pytest.raises(rf.ReportError):
            rf.parse_group(bad)


# ---------------------------------------------------------------- checks


def failed(checks):
    return {c["name"] for c in checks if not c["ok"]}


@pytest.fixture()
def made_files(tmp_path):
    names = ["tables.md", "summary.json", "a.png", "b.png"]
    out = []
    for n in names:
        p = tmp_path / n
        p.write_bytes(b"\x89PNG\r\n\x1a\nxx" if n.endswith(".png") else b"x")
        out.append(p)
    return out


def test_checks_pass_on_good_input(models, cfg, made_files):
    checks = rf.run_checks(loaded(models), baselines_json(cfg), cfg, made_files)
    assert all(c["ok"] for c in checks), [c for c in checks if not c["ok"]]


def test_checks_catch_each_kind_of_problem(models, cfg, made_files, tmp_path):
    base = baselines_json(cfg)
    ok = lambda g=None, b=None, p=None: rf.run_checks(g if g is not None else loaded(models), b or base, cfg, p or made_files)  # noqa: E731

    write_run(models, "tx_s2", 2, True, 0.4134, cfg, comparable=False)
    assert "all_runs_scored_on_every_validation_origin" in failed(ok())
    write_run(models, "tx_s2", 2, True, 0.4134, cfg, sha="0" * 64)
    assert "same_split_definition" in failed(ok())
    write_run(models, "tx_s2", 2, True, 0.4134, cfg, n=N_ROWS + 7)
    assert "same_article_days_as_baselines" in failed(ok())
    write_run(models, "tx_s2", 2, True, 0.4134, cfg, epochs=4)
    assert "same_epoch_count" in failed(ok())
    write_run(models, "tx_s2", 2, False, 0.4134, cfg)  # a "text" group member trained without text
    assert "text_flag_matches_group" in failed(ok())
    write_run(models, "tx_s2", 5, True, 0.4134, cfg)  # seed 5 instead of 2
    assert "groups_share_seeds" in failed(ok())
    write_run(models, "tx_s2", 1, True, 0.4134, cfg)  # seed 1 twice
    assert "seeds_distinct_within_group" in failed(ok())
    write_run(models, "tx_s2", 2, True, 0.4134, cfg)
    h = json.loads((models / "tx_s2" / "history.json").read_text())
    h[2]["val"]["mean_pinball"] += 0.5
    (models / "tx_s2" / "history.json").write_text(json.dumps(h))
    assert "history_agrees_with_report" in failed(ok())
    write_run(models, "tx_s2", 2, True, 0.4134, cfg)
    assert failed(ok()) == set()
    made_files[2].write_bytes(b"not a png")
    assert "files_written" in failed(ok())
    made_files[2].write_bytes(b"")
    assert "files_written" in failed(ok())
    assert "runs_found" in failed(rf.run_checks({"a": []}, base, cfg, made_files))


# ---------------------------------------------------------------- figures


def test_figures_are_drawn_with_the_right_colours(models, cfg, tmp_path):
    mpl = pytest.importorskip("matplotlib")
    import numpy as np
    from matplotlib import image as mimg

    groups = loaded(models)
    summary = rf.build_summary(groups, baselines_json(cfg))
    paths = rf.write_all(groups, summary, tmp_path / "out")
    assert [p.name for p in paths] == ["tables.md", "summary.json", "fig_main_comparison.png", "fig_by_horizon.png", "fig_calibration.png", "fig_learning_curves.png"]
    assert json.loads(paths[1].read_text())["best_baseline"] == "empirical_7"
    blue, orange = np.array([0x25, 0x7D, 0xE0]) / 255, np.array([0xF4, 0x72, 0x30]) / 255
    for p in paths[2:]:
        img = mimg.imread(p)[..., :3]
        assert img.shape[0] > 300 and img.shape[1] > 400 and (img < 0.99).any(), p.name  # not blank
        near = lambda c: (np.abs(img - c).max(axis=2) < 0.04).sum()  # noqa: E731
        assert near(blue) > 20 and near(orange) > 20, p.name  # both model groups are on the page
    checks = rf.run_checks(groups, baselines_json(cfg), cfg, paths)
    assert all(c["ok"] for c in checks), [c for c in checks if not c["ok"]]


# ---------------------------------------------------------------- CLI


def write_setup(tmp_path, cfg, models_dir):
    conf = tmp_path / "data.yaml"
    conf.write_text(yaml.safe_dump({"splits": dict(REAL_SPLITS)}))
    bdir = tmp_path / "baselines"
    bdir.mkdir()
    (bdir / "baselines_validation.json").write_text(json.dumps(baselines_json(cfg)))
    return ["--config", str(conf), "--models-dir", str(models_dir), "--baselines-dir", str(bdir), "--out-dir", str(tmp_path / "figs")]


def test_cli_end_to_end(models, cfg, tmp_path, capsys):
    pytest.importorskip("matplotlib")
    args = write_setup(tmp_path, cfg, models)
    rc = rf.main(args + ["--group", "no text=nt,nt_s1,nt_s2", "--group", "text=tx,tx_s1,tx_s2"])
    out = capsys.readouterr().out
    assert rc == 0 and "RESULT: all checks passed" in out and "Paired by seed" in out
    assert (tmp_path / "figs" / "fig_calibration.png").is_file()


def test_cli_could_not_run(models, cfg, tmp_path, capsys):
    args = write_setup(tmp_path, cfg, models)
    assert rf.main(args) == 2  # default run names (nt_e4 ...) do not exist here
    assert rf.main(args + ["--group", "bad"]) == 2
    (tmp_path / "baselines" / "baselines_validation.json").unlink()
    assert rf.main(args + ["--group", "a=nt"]) == 2
    assert "could not run" in capsys.readouterr().err
