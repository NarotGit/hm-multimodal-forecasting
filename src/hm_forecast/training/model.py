"""Quantile network and pinball loss (Stage 6, step 5).

``QuantileNet`` reads one batch from ``loader.to_torch`` and returns, for each article-origin row, 19 quantiles of
the daily purchase-event count for each of the 7 forecast days: a tensor of shape (B, 7, 19).

Design (decision D-018, proposed):
  * inputs: the 16 history features, one small embedding per attribute code (code 0 = unknown), the weekday and
    month of each forecast day, and - only when ``text_dim`` is given - the sentence vector squeezed to a few numbers;
  * the same network without ``text_dim`` is the "no text" model, so the two differ only by the text input;
  * the output is built so that quantiles never cross and are never negative: the head produces 19 positive steps
    (softplus), their running sum is a non-decreasing value z >= 0 on the log1p scale, and the forecast is
    expm1(z). Every row, day and level is therefore >= 0 and non-decreasing in the level;
  * the loss is the pinball loss on the raw counts, averaged over rows, days and levels (D-016).

Run ``python -m hm_forecast.training.model --split validation --every 7`` to check it on real batches.
Exit codes: 0 = all checks passed, 1 = a check failed, 2 = could not run.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch import nn

from hm_forecast.data import splits
from hm_forecast.evaluation import metrics as mt
from hm_forecast.features import article_attributes as aa
from hm_forecast.features import origin_dataset as ds
from hm_forecast.text import embed_texts as et
from hm_forecast.training import loader as ld

Z_MAX = 12.0  # expm1(12) is about 160,000 events: far above any real count, keeps exp() finite
OVERFIT_MAX_RATIO = 0.85  # exact memorisation is impossible: expm1(softplus-sums) can only approach 0 asymptotically
HEAD_BIAS = -4.0  # softplus(-4) = 0.018: the untrained forecast is a narrow band near zero, not exp(13)
WEEKDAYS, MONTHS = 8, 13  # calendar values are 1..7 and 1..12; index 0 is never used


class ModelError(Exception):
    """The model could not be built or was given inputs it does not accept."""


def pinball_loss(pred: torch.Tensor, target: torch.Tensor, levels) -> torch.Tensor:
    """Mean pinball loss. pred (B, H, K), target (B, H), levels (K,). One number."""
    if pred.ndim != 3 or target.shape != pred.shape[:2] or pred.shape[2] != len(levels):
        raise ModelError(f"pred {tuple(pred.shape)}, target {tuple(target.shape)} and {len(levels)} levels do not fit together")
    tau = torch.as_tensor(levels, dtype=pred.dtype, device=pred.device)
    diff = target.unsqueeze(-1) - pred
    return torch.maximum(tau * diff, (tau - 1.0) * diff).mean()


class QuantileNet(nn.Module):
    def __init__(
        self,
        n_features: int,
        n_codes: list[int],
        text_dim: int | None = None,
        horizon: int = 7,
        levels: tuple[float, ...] = mt.QUANTILE_LEVELS,
        cat_dim: int = 8,
        calendar_dim: int = 4,
        text_hidden: int = 32,
        hidden: int = 128,
        dropout: float = 0.1,
    ):
        super().__init__()
        for name, v in (("n_features", n_features), ("horizon", horizon), ("cat_dim", cat_dim), ("calendar_dim", calendar_dim),
                        ("text_hidden", text_hidden), ("hidden", hidden)):
            if not isinstance(v, int) or isinstance(v, bool) or v < 1:
                raise ModelError(f"{name} must be a positive integer, got {v!r}")
        if not n_codes or any((not isinstance(n, int)) or n < 2 for n in n_codes):
            raise ModelError(f"n_codes must be a list of integers >= 2, got {n_codes!r}")
        if text_dim is not None and (not isinstance(text_dim, int) or text_dim < 1):
            raise ModelError(f"text_dim must be None or a positive integer, got {text_dim!r}")
        if not 0 <= dropout < 1:
            raise ModelError(f"dropout must be in [0, 1), got {dropout!r}")
        if len(levels) < 2 or any(b <= a for a, b in zip(levels, levels[1:])) or levels[0] <= 0 or levels[-1] >= 1:
            raise ModelError("levels must be increasing and inside (0, 1)")
        self.n_features, self.n_codes, self.text_dim, self.horizon = n_features, list(n_codes), text_dim, horizon
        self.levels = tuple(levels)
        self.cat_embeddings = nn.ModuleList(nn.Embedding(n, cat_dim) for n in n_codes)
        self.weekday = nn.Embedding(WEEKDAYS, calendar_dim)
        self.month = nn.Embedding(MONTHS, calendar_dim)
        self.text_proj = nn.Sequential(nn.Linear(text_dim, text_hidden), nn.ReLU()) if text_dim else None
        width = n_features + cat_dim * len(n_codes) + 2 * calendar_dim * horizon + (text_hidden if text_dim else 0)
        self.trunk = nn.Sequential(nn.Linear(width, hidden), nn.ReLU(), nn.Dropout(dropout),
                                   nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(dropout))
        self.head = nn.Linear(hidden, horizon * len(levels))
        nn.init.constant_(self.head.bias, HEAD_BIAS)

    def forward(self, batch: dict) -> torch.Tensor:
        feats, cats, cal = batch["features"], batch["cats"], batch["calendar"]
        if feats.ndim != 2 or feats.shape[1] != self.n_features:
            raise ModelError(f"features must have shape (B, {self.n_features}), got {tuple(feats.shape)}")
        if cats.ndim != 2 or cats.shape[1] != len(self.n_codes):
            raise ModelError(f"cats must have shape (B, {len(self.n_codes)}), got {tuple(cats.shape)}")
        if cal.ndim != 3 or cal.shape[1] != self.horizon or cal.shape[2] < 3:
            raise ModelError(f"calendar must have shape (B, {self.horizon}, >=3), got {tuple(cal.shape)}")
        parts = [feats]
        parts += [emb(cats[:, j]) for j, emb in enumerate(self.cat_embeddings)]
        parts.append(self.weekday(cal[:, :, 0]).flatten(1))
        parts.append(self.month(cal[:, :, 2]).flatten(1))
        if self.text_proj is not None:
            if "text" not in batch:
                raise ModelError("this model uses text but the batch has no 'text' (loader built with with_text=False?)")
            parts.append(self.text_proj(batch["text"]))
        h = self.trunk(torch.cat(parts, dim=1))
        steps = nn.functional.softplus(self.head(h).view(-1, self.horizon, len(self.levels)))
        z = torch.cumsum(steps, dim=-1).clamp(max=Z_MAX)
        return torch.expm1(z)

    def n_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


def build_model(loader: ld.OriginLoader, use_text: bool, **kw) -> QuantileNet:
    """A model sized for this loader's features, code tables, horizon and (optionally) text vectors."""
    if use_text and not loader.with_text:
        raise ModelError("use_text=True needs a loader built with with_text=True")
    return QuantileNet(len(loader.feature_names), loader.n_codes, loader.text_dim if use_text else None, loader.horizon, **kw)


# ---------------------------------------------------------------------------------------------
# checks on real batches
# ---------------------------------------------------------------------------------------------


def _fresh(loader: ld.OriginLoader, use_text: bool, seed: int, **kw) -> QuantileNet:
    torch.manual_seed(seed)
    return build_model(loader, use_text, **kw)


def run_checks(loader: ld.OriginLoader, rows: int = 256, steps: int = 600, lr: float = 1e-2, seed: int = 0, timing_batches: int = 10):
    """Checks on the first ``rows`` rows of an epoch and a timing run on full batches. Returns (checks, info)."""
    checks: list[dict] = []
    info: dict = {}

    def add(name: str, ok: bool, detail: str) -> None:
        checks.append({"name": name, "ok": bool(ok), "detail": detail})

    first = next(iter(loader.iter_epoch(0)))
    parts = {k: v[:rows] for k, v in first.arrays().items()}
    parts.setdefault("text", None)
    sub = ld.Batch(**parts)
    batch = ld.to_torch(sub)
    levels = mt.QUANTILE_LEVELS
    for use_text in ([False, True] if loader.with_text else [False]):
        tag = "text" if use_text else "no_text"
        model = _fresh(loader, use_text, seed)
        model.eval()
        with torch.no_grad():
            pred = model(batch)
        b, h, k = len(sub), loader.horizon, len(levels)
        add(f"{tag}_output_shape", tuple(pred.shape) == (b, h, k), f"{tuple(pred.shape)} = (rows, days, levels)")
        add(f"{tag}_finite_nonnegative_noncrossing",
            bool(torch.isfinite(pred).all() and (pred >= 0).all() and (pred[..., 1:] >= pred[..., :-1]).all()),
            f"min {pred.min().item():.4f}, max {pred.max().item():.4f}; no NaN, no negative value, no crossing")
        loss = pinball_loss(pred, batch["target"], levels).item()
        ref = mt.pinball_loss(sub.target.astype(np.float64), pred.numpy().astype(np.float64), np.array(levels)).mean()
        add(f"{tag}_loss_matches_metrics_module", abs(loss - ref) <= 1e-5 * max(1.0, abs(ref)),
            f"torch loss {loss:.6f}, evaluation-module pinball {ref:.6f}")
        twin = _fresh(loader, use_text, seed)
        twin.eval()
        with torch.no_grad():
            same = torch.equal(twin(batch), pred)
        add(f"{tag}_same_seed_same_model", same, "two models built with the same seed give identical output")

        # memorising needs dropout off (it is noise by design) and a step size big enough for the head to reach large counts
        fit = _fresh(loader, use_text, seed, dropout=0.0)
        fit.train()
        opt = torch.optim.AdamW(fit.parameters(), lr=lr, weight_decay=0.0)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: 1.0 - i / steps)  # step size shrinks to 0: no late oscillation
        curve = []
        for i in range(steps):
            opt.zero_grad()
            l = pinball_loss(fit(batch), batch["target"], levels)
            l.backward()
            opt.step()
            sched.step()
            if i == 0 or (i + 1) % max(1, steps // 4) == 0:
                curve.append(l.item())
        start = curve[0]
        fit.eval()
        with torch.no_grad():
            end = pinball_loss(fit(batch), batch["target"], levels).item()
        falling = all(b <= a * 1.02 for a, b in zip(curve, curve[1:]))
        add(f"{tag}_can_overfit_one_batch", end < OVERFIT_MAX_RATIO * start and falling,
            f"{rows} rows, {steps} steps, lr {lr:g} falling to 0, no dropout: loss {start:.4f} -> {end:.4f} ({end / start:.0%} of the start; needs < {OVERFIT_MAX_RATIO:.0%} and a falling curve); "
            f"curve {' > '.join(f'{c:.3f}' for c in curve)}")
        info[tag] = {"parameters": model.n_parameters(), "overfit_start": start, "overfit_end": end}

    # timing: full training steps on real batches (reading the files is included)
    for use_text in ([False, True] if loader.with_text else [False]):
        tag = "text" if use_text else "no_text"
        model = _fresh(loader, use_text, seed)
        model.train()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        n = rows_done = 0
        t0 = time.perf_counter()
        for b_ in loader.iter_epoch(0):
            tb = ld.to_torch(b_)
            opt.zero_grad()
            l = pinball_loss(model(tb), tb["target"], levels)
            l.backward()
            opt.step()
            n += 1
            rows_done += len(b_)
            if n >= timing_batches:
                break
        secs = max(time.perf_counter() - t0, 1e-9)
        info[tag].update({"train_rows_per_second": rows_done / secs, "train_batches_timed": n})
        add(f"{tag}_training_speed", rows_done > 0 and np.isfinite(l.item()),
            f"{n} steps of up to {loader.batch_size:,} rows in {secs:.1f} s = {rows_done / secs:,.0f} rows/s "
            f"(about {loader.n_rows / (rows_done / secs) / 60:.1f} min per epoch of this loader); last loss {l.item():.4f}")
    return checks, info


def format_report(loader, checks, info) -> str:
    lines = [f"===== quantile model check: {loader.split} =====",
             f"loader          : {len(loader.origins)} origins, {loader.n_rows:,} article-origins, batch size {loader.batch_size:,}",
             f"output          : {loader.horizon} days x {len(mt.QUANTILE_LEVELS)} quantiles per row, non-crossing, >= 0"]
    for tag, d in info.items():
        lines.append(f"parameters {tag:<8}: {d['parameters']:,}")
    lines += ["", "checks:", *ld.format_checks(checks)]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Check the quantile network on real batches of the train or validation split (the locked test split "
        "cannot be requested). Exit 0 = all checks passed, 1 = a check failed, 2 = could not run."
    )
    parser.add_argument("--config", type=Path, default=splits.DEFAULT_DATA_CONFIG)
    parser.add_argument("--split", choices=ld.ALLOWED_SPLITS, required=True)
    parser.add_argument("--every", type=int, default=7)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--rows", type=int, default=256, help="Rows of the one batch used for the overfit check.")
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--lr", type=float, default=1e-2, help="Step size for the one-batch overfit check.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--attributes-dir", type=Path, default=aa.DEFAULT_OUTPUT_DIR)
    parser.add_argument("--embeddings-dir", type=Path, default=et.DEFAULT_OUTPUT_DIR)
    args = parser.parse_args(argv)
    try:
        config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
        cfg = splits.settings(config)
        loader = ld.OriginLoader(cfg, ds.default_output_dir(config, args.split), args.attributes_dir, args.embeddings_dir, args.split,
                                 every=args.every, batch_size=args.batch_size, seed=args.seed)
        checks, info = run_checks(loader, rows=args.rows, steps=args.steps, lr=args.lr, seed=args.seed)
        print(format_report(loader, checks, info))
        return 0 if all(c["ok"] for c in checks) else 1
    except (ModelError, ld.LoaderError, ds.DatasetError, aa.AttributesError, et.EmbedError, splits.SplitLockedError,
            OSError, ValueError, KeyError) as exc:
        print(f"could not run: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
