"""Tests for hm_forecast.training.model (synthetic tensors only; the loader hook-up is tested in test_training_loader.py)."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from hm_forecast.evaluation import metrics as mt  # noqa: E402
from hm_forecast.training import model as md  # noqa: E402

LEVELS3 = (0.25, 0.5, 0.75)


def small(text_dim=None, **kw):
    args = dict(n_features=3, n_codes=[4, 5], text_dim=text_dim, horizon=2, levels=LEVELS3, cat_dim=2, calendar_dim=1,
                text_hidden=3, hidden=4, dropout=0.0)
    args.update(kw)
    torch.manual_seed(0)
    return md.QuantileNet(**args)


def make_batch(n=6, text_dim=None, horizon=2, seed=0):
    g = torch.Generator().manual_seed(seed)
    b = {
        "features": torch.randn(n, 3, generator=g),
        "cats": torch.stack([torch.randint(0, 4, (n,), generator=g), torch.randint(0, 5, (n,), generator=g)], dim=1),
        "calendar": torch.stack([torch.randint(1, 8, (n, horizon), generator=g), torch.randint(1, 29, (n, horizon), generator=g),
                                 torch.randint(1, 13, (n, horizon), generator=g), torch.randint(1, 54, (n, horizon), generator=g),
                                 torch.randint(0, 700, (n, horizon), generator=g)], dim=2),
        "target": torch.randint(0, 6, (n, horizon), generator=g).float(),
    }
    if text_dim:
        b["text"] = torch.randn(n, text_dim, generator=g)
    return b


# ---------------------------------------------------------------- loss


def test_pinball_by_hand():
    pred = torch.tensor([[[1.0, 3.0]]])
    assert md.pinball_loss(pred, torch.tensor([[2.0]]), (0.25, 0.75)).item() == pytest.approx(0.25)
    # target 4 above a forecast of 0 at level 0.9 costs 0.9 * 4; the same forecast above a target of 0 costs 0.1 * 4
    assert md.pinball_loss(torch.zeros(1, 1, 1), torch.tensor([[4.0]]), (0.9,)).item() == pytest.approx(3.6)
    assert md.pinball_loss(torch.full((1, 1, 1), 4.0), torch.zeros(1, 1), (0.9,)).item() == pytest.approx(0.4)
    assert md.pinball_loss(torch.full((1, 1, 1), 4.0), torch.tensor([[4.0]]), (0.9,)).item() == 0.0


def test_pinball_is_the_mean_over_rows_days_and_levels():
    pred = torch.tensor([[[0.0, 0.0], [0.0, 0.0]], [[2.0, 2.0], [2.0, 2.0]]])  # 2 rows, 2 days, 2 levels
    target = torch.tensor([[1.0, 1.0], [1.0, 1.0]])
    levels = (0.5, 0.5 + 1e-9)
    # row 0: under-forecast by 1 -> 0.5 each; row 1: over-forecast by 1 -> 0.5 each
    assert md.pinball_loss(pred, target, levels).item() == pytest.approx(0.5)


def test_pinball_agrees_with_the_evaluation_module():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 9, (50, 7)).astype(np.float64)
    q = np.sort(rng.uniform(0, 9, (50, 7, 19)), axis=-1)
    ref = mt.pinball_loss(y, q, np.array(mt.QUANTILE_LEVELS)).mean()
    got = md.pinball_loss(torch.from_numpy(q), torch.from_numpy(y), mt.QUANTILE_LEVELS).item()
    assert got == pytest.approx(ref, rel=1e-9)


def test_pinball_refuses_shapes_that_do_not_fit():
    with pytest.raises(md.ModelError):
        md.pinball_loss(torch.zeros(2, 3, 4), torch.zeros(2, 3), (0.5,) * 3)
    with pytest.raises(md.ModelError):
        md.pinball_loss(torch.zeros(2, 3, 3), torch.zeros(2, 2), LEVELS3)
    with pytest.raises(md.ModelError):
        md.pinball_loss(torch.zeros(2, 3), torch.zeros(2, 3), LEVELS3)


# ---------------------------------------------------------------- the network


def test_parameter_count_by_hand():
    # embeddings 4*2 + 5*2 = 18, weekday 8, month 13; input width 3 + 2*2 + 2*1*2 = 11
    # trunk 11*4+4 = 48 and 4*4+4 = 20; head 4*(2*3)+6 = 30
    assert small().n_parameters() == 18 + 8 + 13 + 48 + 20 + 30 == 137
    # text adds Linear(5 -> 3) = 18 and widens the first trunk layer by 3 inputs = 12
    assert small(text_dim=5).n_parameters() == 137 + 18 + 12 == 167


def test_output_shape_nonnegative_and_noncrossing():
    net = small(text_dim=5).eval()
    out = net(make_batch(text_dim=5))
    assert out.shape == (6, 2, 3) and torch.isfinite(out).all() and (out >= 0).all()
    assert (out[..., 1:] >= out[..., :-1]).all()


def test_noncrossing_holds_for_wild_weights():
    for seed in range(5):
        net = small(text_dim=5).eval()
        g = torch.Generator().manual_seed(seed)
        with torch.no_grad():
            for p in net.parameters():
                p.copy_(torch.randn(p.shape, generator=g) * 5)
        out = net(make_batch(text_dim=5, seed=seed))
        assert torch.isfinite(out).all() and (out >= 0).all() and (out[..., 1:] >= out[..., :-1]).all()


def test_the_output_is_capped():
    net = small().eval()
    with torch.no_grad():
        net.head.bias.fill_(50.0)
    out = net(make_batch())
    assert torch.isfinite(out).all() and out.max().item() == pytest.approx(float(np.expm1(md.Z_MAX)), rel=1e-5)


def test_untrained_forecast_is_a_narrow_band_near_zero():
    out = small().eval()(make_batch())
    assert out.max().item() < 1.0  # the head bias keeps the starting point sane (not exp(13))


def test_text_is_used_only_by_the_text_model():
    plain, with_text = small().eval(), small(text_dim=5).eval()
    a, b = make_batch(text_dim=5), make_batch(text_dim=5)
    b["text"] = b["text"] + 1.0
    assert torch.equal(plain(a), plain(b))  # a no-text model ignores a text entry
    assert not torch.equal(with_text(a), with_text(b))
    del a["text"]
    with pytest.raises(md.ModelError, match="no 'text'"):
        with_text(a)


def test_features_codes_and_calendar_all_matter():
    net = small().eval()
    # random weights everywhere so that no input is shut off by the starting bias
    g = torch.Generator().manual_seed(3)
    with torch.no_grad():
        for p in net.parameters():
            p.copy_(torch.randn(p.shape, generator=g))
    base = make_batch()
    ref = net(base)
    for key, change in (("features", lambda t: t + 1.0), ("cats", lambda t: (t + 1) % 4), ("calendar", lambda t: t.clone())):
        other = dict(base)
        if key == "calendar":
            t = base["calendar"].clone()
            t[:, :, 0] = (t[:, :, 0] % 7) + 1  # weekday
            other[key] = t
        else:
            other[key] = change(base[key])
        assert not torch.equal(net(other), ref), key
    month = base["calendar"].clone()
    month[:, :, 2] = (month[:, :, 2] % 12) + 1
    assert not torch.equal(net({**base, "calendar": month}), ref)
    unused = base["calendar"].clone()
    unused[:, :, 4] += 100  # days_since_data_start is deliberately not an input (no trend extrapolation)
    assert torch.equal(net({**base, "calendar": unused}), ref)


def test_rows_are_independent():
    net = small(text_dim=5).eval()
    b = make_batch(text_dim=5)
    whole = net(b)
    for i in range(len(whole)):
        row = {k: v[i : i + 1] for k, v in b.items()}
        assert torch.allclose(net(row), whole[i : i + 1], atol=1e-6)


def test_seed_and_dropout():
    assert torch.equal(small().eval()(make_batch()), small().eval()(make_batch()))
    torch.manual_seed(1)
    other = md.QuantileNet(3, [4, 5], None, 2, LEVELS3, 2, 1, 3, 4, 0.0).eval()
    assert not torch.equal(other(make_batch()), small().eval()(make_batch()))
    net = small(dropout=0.5)
    b = make_batch(n=32)
    net.train()
    assert not torch.equal(net(b), net(b))
    net.eval()
    assert torch.equal(net(b), net(b))


def test_gradient_reaches_every_parameter():
    net = small(text_dim=5)
    g = torch.Generator().manual_seed(2)
    with torch.no_grad():
        for p in net.parameters():
            p.copy_(torch.randn(p.shape, generator=g) * 0.5)
    b = make_batch(n=64, text_dim=5)
    b["cats"] = torch.stack([torch.arange(64) % 4, torch.arange(64) % 5], dim=1)  # every code is used
    b["calendar"][:, :, 0] = torch.arange(64)[:, None] % 7 + 1
    b["calendar"][:, :, 2] = torch.arange(64)[:, None] % 12 + 1
    md.pinball_loss(net(b), b["target"], LEVELS3).backward()
    for name, p in net.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name
    dead = [n for n, p in net.named_parameters() if p.grad.abs().sum() == 0 and not n.endswith(("weekday.weight", "month.weight", "0.weight"))]
    assert not dead, dead
    assert net.text_proj[0].weight.grad.abs().sum() > 0 and net.head.weight.grad.abs().sum() > 0


def test_it_learns_the_distribution_of_a_target_that_ignores_the_inputs():
    torch.manual_seed(0)
    n = 3000
    b = make_batch(n=n, horizon=1, seed=1)
    b["target"] = torch.rand(n, 1) * 10.0  # uniform(0, 10): the true quantile at level tau is 10 * tau
    net = md.QuantileNet(3, [4, 5], None, 1, mt.QUANTILE_LEVELS, 2, 1, 3, 16, 0.0)
    opt = torch.optim.Adam(net.parameters(), lr=1e-2)
    for _ in range(600):
        opt.zero_grad()
        md.pinball_loss(net(b), b["target"], mt.QUANTILE_LEVELS).backward()
        opt.step()
    net.eval()
    with torch.no_grad():
        q = net(b).mean(dim=0)[0].numpy()
    want = 10 * np.array(mt.QUANTILE_LEVELS)
    assert np.abs(q - want).max() < 0.8, (q, want)


def test_bad_settings_are_refused():
    for kw in ({"n_features": 0}, {"n_codes": []}, {"n_codes": [1, 3]}, {"text_dim": 0}, {"dropout": 1.0}, {"hidden": True},
               {"levels": (0.5,)}, {"levels": (0.5, 0.4)}, {"levels": (0.0, 0.5)}):
        with pytest.raises(md.ModelError):
            small(**kw)


def test_wrong_input_shapes_are_refused():
    net = small().eval()
    b = make_batch()
    for key, bad in (("features", b["features"][:, :2]), ("cats", b["cats"][:, :1]), ("calendar", b["calendar"][:, :1])):
        with pytest.raises(md.ModelError):
            net({**b, key: bad})


# ---------------------------------------------------------------- CLI


def test_cli_refuses_the_test_split():
    with pytest.raises(SystemExit) as exc:
        md.main(["--split", "test"])
    assert exc.value.code == 2


def test_cli_reports_a_missing_config(tmp_path, capsys):
    assert md.main(["--split", "validation", "--config", str(tmp_path / "nope.yaml")]) == 2
    assert "could not run" in capsys.readouterr().err
