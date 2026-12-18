"""Tests for hm_forecast.training.train (synthetic data; fixtures come from test_training_loader.py)."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from test_training_loader import DIM, cfg, world  # noqa: E402,F401  (fixtures)

from hm_forecast.data import splits  # noqa: E402
from hm_forecast.evaluation import metrics as mt  # noqa: E402
from hm_forecast.features import origin_dataset as ds  # noqa: E402
from hm_forecast.training import loader as ld  # noqa: E402
from hm_forecast.training import model as md  # noqa: E402
from hm_forecast.training import train as tr  # noqa: E402


@pytest.fixture(scope="module")
def env(world, cfg, tmp_path_factory):  # noqa: F811
    base = tmp_path_factory.mktemp("trainenv")
    counts_manifest = base / "c.json"
    counts_manifest.write_text('{"file": "x"}')
    origins = ds.select_origins(cfg, "validation", 25)
    val_dir = base / "validation"
    ds.build_dataset(world["counts"], cfg, "validation", origins, val_dir, counts_manifest, every=25, check_origins=ds.sample_origins(origins, 2))
    return {"cfg": cfg, "dirs": {"attributes": world["attrs"], "embeddings": world["emb"]},
            "split_dirs": {"train": world["train"], "validation": val_dir}, "base": base}


def tcfg(**kw):
    args = dict(epochs=2, batch_size=16, eval_batch_size=64, hidden=16, lr=5e-3)
    args.update(kw)
    return tr.TrainConfig(**args)


def go(env, tmp_path, name="run", resume=False, overwrite=False, stop_after=None, **kw):
    return tr.train_run(env["cfg"], tcfg(**kw), env["dirs"], env["split_dirs"], tmp_path / name, resume=resume, overwrite=overwrite,
                        stop_after=stop_after, log=lambda *_: None)


def weights(path):
    return torch.load(path, map_location="cpu", weights_only=False)["model"]


# ---------------------------------------------------------------- small pieces


def test_cosine_factor_by_hand():
    assert tr.cosine_factor(0, 100) == pytest.approx(1.0)
    assert tr.cosine_factor(50, 100) == pytest.approx(0.05 + 0.95 * 0.5)
    assert tr.cosine_factor(100, 100) == pytest.approx(0.05)
    assert tr.cosine_factor(500, 100) == pytest.approx(0.05) and tr.cosine_factor(-3, 100) == pytest.approx(1.0)


def test_bad_settings_are_refused():
    for kw in ({"epochs": 0}, {"batch_size": True}, {"train_every": 0}, {"lr": 0.0}, {"lr": float("nan")}, {"weight_decay": -1.0},
               {"grad_clip": 0.0}, {"dropout": 1.0}):
        with pytest.raises(tr.TrainError):
            tr.TrainConfig(**kw)
    assert tr.TrainConfig().comparable_with_baselines and not tr.TrainConfig(val_every=7).comparable_with_baselines


# ---------------------------------------------------------------- training


def test_a_run_writes_its_files_and_passes_the_checks(env, tmp_path):
    out = go(env, tmp_path)
    d = tmp_path / "run"
    assert {p.name for p in d.iterdir()} == {"last.pt", "best.pt", "history.json"}
    hist = json.loads((d / "history.json").read_text())
    assert [h["epoch"] for h in hist] == [1, 2] and out["history"][1]["val"]["n_rows"] == out["val_loader"].n_rows * 7
    checks = tr.run_checks(out, tcfg()) + [tr.reload_check(d, out, tcfg())]
    assert all(c["ok"] for c in checks), [c for c in checks if not c["ok"]]


def test_training_actually_learns(env, tmp_path):
    out = go(env, tmp_path, epochs=4, lr=1e-2)
    h = out["history"]
    assert h[-1]["train_loss"] < h[0]["train_loss"]


def test_training_rows_are_shuffled_and_validation_rows_are_not(env, tmp_path):
    out = go(env, tmp_path)
    assert out["train_loader"].shuffle is True and out["val_loader"].shuffle is False
    assert out["train_loader"].split == "train" and out["val_loader"].split == "validation"
    assert out["train_loader"].batch_size == 16 and out["val_loader"].batch_size == 64


def test_the_text_model_trains_too(env, tmp_path):
    out = go(env, tmp_path, use_text=True)
    assert out["train_loader"].with_text and out["model_params"] > go(env, tmp_path, name="plain")["model_params"]


def test_same_settings_give_identical_models_and_other_seeds_do_not(env, tmp_path):
    go(env, tmp_path, name="a")
    go(env, tmp_path, name="b")
    go(env, tmp_path, name="c", seed=1)
    a, b, c = (weights(tmp_path / n / "last.pt") for n in "abc")
    assert all(torch.equal(a[k], b[k]) for k in a) and not all(torch.equal(a[k], c[k]) for k in a)


def test_resume_gives_exactly_the_uninterrupted_run(env, tmp_path):
    full = go(env, tmp_path, name="full", epochs=3)
    go(env, tmp_path, name="cut", epochs=3, stop_after=1)
    part = torch.load(tmp_path / "cut" / "last.pt", weights_only=False)
    assert part["epoch"] == 1
    cont = go(env, tmp_path, name="cut", epochs=3, resume=True)
    a, b = weights(tmp_path / "full" / "last.pt"), weights(tmp_path / "cut" / "last.pt")
    assert all(torch.equal(a[k], b[k]) for k in a)
    assert [h["train_loss"] for h in full["history"]] == [h["train_loss"] for h in cont["history"]]
    assert [h["val"]["mean_pinball"] for h in full["history"]] == [h["val"]["mean_pinball"] for h in cont["history"]]


def test_an_existing_run_is_not_overwritten_by_accident(env, tmp_path):
    go(env, tmp_path)
    with pytest.raises(tr.TrainError, match="already holds a run"):
        go(env, tmp_path)
    go(env, tmp_path, overwrite=True)
    with pytest.raises(tr.TrainError, match="settings differ"):
        go(env, tmp_path, resume=True, lr=1e-3)


def test_a_nonfinite_loss_stops_the_run(env, tmp_path, monkeypatch):
    monkeypatch.setattr(md, "pinball_loss", lambda pred, target, levels: pred.sum() * float("nan"))
    with pytest.raises(tr.TrainError, match="training loss became"):
        go(env, tmp_path)


def test_best_checkpoint_is_the_lowest_validation_epoch(env, tmp_path, monkeypatch):
    real = tr.evaluate_pair
    calls = {"n": 0}

    def rising(model, loader):
        r, rounded = real(model, loader)
        calls["n"] += 1
        r["mean_pinball"] = 1.0 + calls["n"]  # epoch 1 is the best
        return r, rounded

    monkeypatch.setattr(tr, "evaluate_pair", rising)
    out = go(env, tmp_path, epochs=3)
    assert out["best"]["epoch"] == 1
    assert torch.load(tmp_path / "run" / "best.pt", weights_only=False)["epoch"] == 1
    assert torch.load(tmp_path / "run" / "last.pt", weights_only=False)["epoch"] == 3


def test_learning_rate_follows_the_cosine_to_its_floor(env, tmp_path):
    out = go(env, tmp_path, epochs=3, lr=4e-3)
    assert out["history"][-1]["lr_end"] == pytest.approx(4e-3 * 0.05, rel=1e-6)
    assert out["history"][0]["lr_end"] > out["history"][1]["lr_end"] > out["history"][2]["lr_end"]


def test_settings_reach_the_optimizer_and_the_loader(env, tmp_path, monkeypatch):
    go(env, tmp_path, name="base")
    go(env, tmp_path, name="lr", lr=1e-3)
    go(env, tmp_path, name="wd", weight_decay=1.0)
    base, lr, wd = (weights(tmp_path / n / "last.pt") for n in ("base", "lr", "wd"))
    assert not all(torch.equal(base[k], lr[k]) for k in base) and not all(torch.equal(base[k], wd[k]) for k in base)
    seen = []
    real = torch.nn.utils.clip_grad_norm_
    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", lambda params, max_norm, *a, **k: (seen.append(max_norm), real(params, max_norm, *a, **k))[1])
    go(env, tmp_path, name="clip", grad_clip=0.37)
    assert seen and set(seen) == {0.37}


def test_training_uses_train_mode_evaluation_uses_eval_mode_and_epochs_reshuffle(env, tmp_path, monkeypatch):
    modes, epochs = [], []
    real_forward = md.QuantileNet.forward
    monkeypatch.setattr(md.QuantileNet, "forward", lambda self, batch: (modes.append(self.training), real_forward(self, batch))[1])
    real_iter = ld.OriginLoader.iter_epoch
    monkeypatch.setattr(ld.OriginLoader, "iter_epoch", lambda self, epoch=0, skip_batches=0: (epochs.append((self.split, epoch)), real_iter(self, epoch, skip_batches))[1])
    out = go(env, tmp_path, epochs=2)
    n_train = out["train_loader"].batches_per_epoch(0)
    n_val = out["val_loader"].batches_per_epoch(0)
    assert modes == ([True] * n_train + [False] * n_val) * 2
    assert epochs == [("train", 0), ("validation", 0), ("train", 1), ("validation", 0)]


# ---------------------------------------------------------------- scoring


def test_evaluate_agrees_with_a_separate_calculation(env, tmp_path):
    out = go(env, tmp_path)
    train_loader, val_loader = out["train_loader"], out["val_loader"]
    model = md.build_model(train_loader, False, hidden=16)
    model.load_state_dict(weights(tmp_path / "run" / "last.pt"))
    res = tr.evaluate(model, val_loader)
    model.eval()
    tau = np.array(mt.QUANTILE_LEVELS)
    total, n, y_sum = 0.0, 0, 0.0
    with torch.no_grad():
        for b in val_loader.iter_epoch(0):
            q = model(ld.to_torch(b)).numpy().astype(np.float64)
            d = b.target.astype(np.float64)[..., None] - q
            total += np.maximum(tau * d, (tau - 1) * d).sum()
            n += d.shape[0] * d.shape[1]
            y_sum += b.target.sum()
    assert res["n_rows"] == n and res["mean_pinball"] == pytest.approx(total / (n * len(tau)), rel=1e-9)
    assert res["wql"] == pytest.approx(2 * total / (len(tau) * y_sum), rel=1e-9)


# ---------------------------------------------------------------- comparison and baselines file


class ConstantForecast(torch.nn.Module):
    """Always forecasts ``value`` events at every level (default 0.3: close to 0 but never exactly 0, like the real network)."""

    def __init__(self, value=0.3):
        super().__init__()
        self.value = value

    def forward(self, batch):
        return torch.full((len(batch["target"]), 7, 19), self.value)


def test_rounding_goes_to_the_nearest_whole_event(env, tmp_path):
    loader = go(env, tmp_path)["val_loader"]
    y = np.concatenate([b.target for b in loader.iter_epoch(0)]).astype(np.float64)
    tau = np.array(mt.QUANTILE_LEVELS)
    for value, snapped_to in ((0.7, 1.0), (1.4, 1.0), (1.6, 2.0)):
        _, snapped = tr.evaluate_pair(ConstantForecast(value), loader)
        d = y[..., None] - snapped_to
        assert snapped["mean_pinball"] == pytest.approx(np.mean(np.maximum(tau * d, (tau - 1) * d)), rel=1e-9), value


def test_rounding_lets_forecasts_say_exactly_zero(env, tmp_path):
    out = go(env, tmp_path)
    loader = out["val_loader"]
    raw, snapped = tr.evaluate_pair(ConstantForecast(), loader)
    y = np.concatenate([b.target for b in loader.iter_epoch(0)]).astype(np.float64)
    tau = np.array(mt.QUANTILE_LEVELS)
    f = float(np.float32(0.3))  # the network works in float32
    # raw: forecast 0.3 everywhere; rounded: forecast 0 everywhere
    want_raw = np.mean(np.maximum(tau * (y[..., None] - f), (tau - 1) * (y[..., None] - f)))
    want_rounded = y.mean() * tau.mean()
    assert raw["mean_pinball"] == pytest.approx(want_raw, rel=1e-9)
    assert snapped["mean_pinball"] == pytest.approx(want_rounded, rel=1e-9)
    zero_share = float((y == 0).mean())
    assert 0 < zero_share < 1
    assert raw["coverage_80"] == 0.0  # a whole-number target never lies on 0.3: nothing is covered
    assert snapped["coverage_80"] == pytest.approx(zero_share)  # exactly the zero days are covered
    assert raw["n_rows"] == snapped["n_rows"] == y.size


def test_evaluate_pair_raw_equals_evaluate(env, tmp_path):
    out = go(env, tmp_path)
    model = md.build_model(out["train_loader"], False, hidden=16)
    model.load_state_dict(weights(tmp_path / "run" / "last.pt"))
    assert tr.evaluate_pair(model, out["val_loader"])[0] == tr.evaluate(model, out["val_loader"])
    assert out["history"][-1]["val_rounded"]["n_rows"] == out["history"][-1]["val"]["n_rows"]


def result(pin, wql=0.5, cov=0.8, n=100):
    return {"mean_pinball": pin, "wql": wql, "coverage_80": cov, "mae_p50": 1.0, "n_rows": n}


def test_compare_table_verdicts_by_hand():
    base = {"results": {"zero": result(0.82), "empirical_7": result(0.46), "empirical_28": result(0.47)}}
    lines = tr.compare_table(result(0.40), base, True)
    assert any("vs best baseline (empirical_7)" in l and "-0.0600" in l and "-13.0%" in l for l in lines)
    assert any("model (best epoch)" in l for l in lines) and sum(l.startswith("  baseline ") for l in lines) == 3
    assert any("+0.0400" in l and "+8.7%" in l for l in tr.compare_table(result(0.50), base, True))
    both = tr.compare_table(result(0.40), base, True, rounded=result(0.45))
    assert any("model, whole events vs best baseline (empirical_7)" in l and "-0.0100" in l for l in both)
    assert any("model (best epoch) vs best baseline" in l and "-0.0600" in l for l in both)
    assert any(l.startswith("  model, whole events") for l in both)
    assert any("NOT COMPARABLE" in l and "thinned" in l for l in tr.compare_table(result(0.40), base, False))
    assert any("NOT COMPARABLE" in l and "different number" in l for l in tr.compare_table(result(0.40, n=99), base, True))
    assert any("no saved baselines" in l for l in tr.compare_table(result(0.40), None, True))


def test_load_baselines(env, tmp_path):
    cfg_ = env["cfg"]
    assert tr.load_baselines(tmp_path / "none.json", cfg_) is None
    good = {"split": "validation", "split_definition_sha256": splits.definition_sha256(cfg_), "results": {"zero": result(0.8)}}
    p = tmp_path / "b.json"
    p.write_text(json.dumps(good))
    assert tr.load_baselines(p, cfg_)["results"]["zero"]["mean_pinball"] == 0.8
    for bad in ({**good, "split": "train"}, {**good, "split_definition_sha256": "0" * 64}):
        p.write_text(json.dumps(bad))
        with pytest.raises(tr.TrainError, match="another split"):
            tr.load_baselines(p, cfg_)


def test_report_content(env, tmp_path):
    out = go(env, tmp_path)
    checks = tr.run_checks(out, tcfg())
    path = tr.write_report(tmp_path / "run", tcfg(), out, None, checks, env["cfg"])
    rep = json.loads(path.read_text())
    assert rep["best_epoch"] == out["best"]["epoch"] and rep["settings"]["epochs"] == 2 and rep["checks_passed"] is True
    assert rep["comparable_with_baselines"] is True and rep["baselines_validation"] is None
    assert rep["validation_best_rounded"] == out["history"][out["best"]["epoch"] - 1]["val_rounded"]


# ---------------------------------------------------------------- the checks catch damage


def failed(checks):
    return {c["name"] for c in checks if not c["ok"]}


def test_run_checks_catch_bad_histories(env, tmp_path):
    out = go(env, tmp_path)
    tc = tcfg()
    assert failed(tr.run_checks({**out, "history": out["history"][:1]}, tc)) >= {"epochs_recorded"}
    bad = json.loads(json.dumps(out["history"]))
    bad[1]["val"]["mean_pinball"] = float("nan")
    assert "losses_finite" in failed(tr.run_checks({**out, "history": bad}, tc))
    bad = json.loads(json.dumps(out["history"]))
    bad[0]["val_rounded"]["crossing_rate"] = 0.1
    assert "rounded_scores_present_and_noncrossing" in failed(tr.run_checks({**out, "history": bad}, tc))
    bad = json.loads(json.dumps(out["history"]))
    bad[1]["val_rounded"]["n_rows"] += 1
    assert "rounded_scores_present_and_noncrossing" in failed(tr.run_checks({**out, "history": bad}, tc))
    bad = json.loads(json.dumps(out["history"]))
    del bad[1]["val_rounded"]
    assert "rounded_scores_present_and_noncrossing" in failed(tr.run_checks({**out, "history": bad}, tc))
    bad = json.loads(json.dumps(out["history"]))
    bad[0]["val"]["crossing_rate"] = 0.1
    assert "no_crossing_in_validation" in failed(tr.run_checks({**out, "history": bad}, tc))
    assert "best_epoch_is_the_minimum" in failed(tr.run_checks({**out, "best": {"epoch": 2 if out["best"]["epoch"] == 1 else 1, "mean_pinball": 9.0}}, tc))
    bad = json.loads(json.dumps(out["history"]))
    bad[1]["val"]["n_rows"] += 7
    assert "validation_rows_constant" in failed(tr.run_checks({**out, "history": bad}, tc))
    bad = json.loads(json.dumps(out["history"]))
    for h in bad:
        h["val"]["n_rows"] += 7  # constant, but not the number of rows the validation loader holds
    assert "validation_rows_constant" in failed(tr.run_checks({**out, "history": bad}, tc))


def test_reload_check_catches_a_changed_checkpoint(env, tmp_path):
    out = go(env, tmp_path)
    d = tmp_path / "run"
    ck = torch.load(d / "best.pt", weights_only=False)
    ck["model"] = {k: v + 0.5 if v.dtype.is_floating_point else v for k, v in ck["model"].items()}
    torch.save(ck, d / "best.pt")
    assert tr.reload_check(d, out, tcfg())["ok"] is False


# ---------------------------------------------------------------- CLI


def test_cli_needs_a_name_and_a_config(tmp_path, capsys):
    with pytest.raises(SystemExit) as exc:
        tr.main([])
    assert exc.value.code == 2
    assert tr.main(["--name", "x", "--config", str(tmp_path / "nope.yaml")]) == 2
    assert "could not run" in capsys.readouterr().err


def test_cli_has_no_way_to_ask_for_the_test_split():
    with pytest.raises(SystemExit):
        tr.main(["--name", "x", "--split", "test"])
