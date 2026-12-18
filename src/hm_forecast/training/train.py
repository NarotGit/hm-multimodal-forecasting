"""Training loop for the quantile network (Stage 6, step 6).

One run = one model (``--text`` or not) trained on the ``train`` split and scored on the ``validation`` split after
every epoch with the same metric code as the baselines (``evaluation/metrics.py``). The locked test split cannot be
requested. Outputs go to ``artifacts/models/<name>/``:

    last.pt          model + optimizer + schedule + random state after the latest epoch (``--resume`` continues from it)
    best.pt          the epoch with the lowest validation mean pinball
    history.json     per epoch: training loss, validation metrics, seconds
    report.json      settings, the best epoch, and the comparison with the saved baselines

Choosing the best epoch uses validation, so the validation score of the best epoch is slightly optimistic. The final,
honest number comes only from the test split, once, at the end (D-011).

If origins are thinned (``--train-every`` / ``--val-every`` above 1) the run is a trial: its validation score is not
comparable with the baselines and is marked as such. Exit codes: 0 = finished and all checks passed,
1 = a check failed, 2 = could not run.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import yaml

from hm_forecast.data import splits
from hm_forecast.evaluation import baselines as bl
from hm_forecast.evaluation import metrics as mt
from hm_forecast.features import article_attributes as aa
from hm_forecast.features import origin_dataset as ds
from hm_forecast.text import embed_texts as et
from hm_forecast.training import loader as ld
from hm_forecast.training import model as md

DEFAULT_MODELS_DIR = Path("artifacts") / "models"


class TrainError(Exception):
    """The run could not be set up or continued."""


@dataclass(frozen=True)
class TrainConfig:
    use_text: bool = False
    epochs: int = 3
    lr: float = 2e-3
    weight_decay: float = 1e-4
    batch_size: int = 1024
    eval_batch_size: int = 4096
    grad_clip: float = 1.0
    seed: int = 0
    train_every: int = 1
    val_every: int = 1
    origins_per_chunk: int = 4
    hidden: int = 128
    dropout: float = 0.1

    def __post_init__(self) -> None:
        for name in ("epochs", "batch_size", "eval_batch_size", "train_every", "val_every", "origins_per_chunk", "hidden"):
            v = getattr(self, name)
            if not isinstance(v, int) or isinstance(v, bool) or v < 1:
                raise TrainError(f"{name} must be a positive integer, got {v!r}")
        if not (self.lr > 0 and math.isfinite(self.lr)) or self.weight_decay < 0 or self.grad_clip <= 0:
            raise TrainError("lr and grad_clip must be positive and weight_decay not negative")
        if not 0 <= self.dropout < 1:
            raise TrainError(f"dropout must be in [0, 1), got {self.dropout!r}")

    @property
    def comparable_with_baselines(self) -> bool:
        return self.val_every == 1


# ---------------------------------------------------------------------------------------------
# scoring
# ---------------------------------------------------------------------------------------------


def evaluate_pair(model: md.QuantileNet, loader: ld.OriginLoader) -> tuple[dict, dict]:
    """(raw, rounded) metrics over one pass of ``loader`` (use an unshuffled validation loader). Same code as the baselines.

    "Rounded" snaps every forecast to the nearest whole event. Counts are whole numbers, so this loses nothing that
    matters, and it lets a forecast say "exactly 0" the way the empirical baselines do: the network's output is always a
    little above 0, which would otherwise count every zero day as outside the 80% / 90% interval.
    """
    raw = mt.MetricAccumulator(loader.horizon, mt.QUANTILE_LEVELS)
    snapped = mt.MetricAccumulator(loader.horizon, mt.QUANTILE_LEVELS)
    model.eval()
    with torch.no_grad():
        for b in loader.iter_epoch(0):
            q = model(ld.to_torch(b)).numpy().astype(np.float64)
            raw.update(b.target, q)
            snapped.update(b.target, np.rint(q))
    return raw.result(), snapped.result()


def evaluate(model: md.QuantileNet, loader: ld.OriginLoader) -> dict:
    """Raw (unrounded) metrics only."""
    return evaluate_pair(model, loader)[0]


def cosine_factor(step: int, total: int, floor: float = 0.05) -> float:
    """Learning-rate multiplier: 1 at the start, falling along a cosine to ``floor`` at ``total`` steps."""
    t = min(max(step / max(total, 1), 0.0), 1.0)
    return floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * t))


# ---------------------------------------------------------------------------------------------
# the run
# ---------------------------------------------------------------------------------------------


def _loaders(cfg: dict, tc: TrainConfig, dirs: dict, split_dirs: dict) -> tuple[ld.OriginLoader, ld.OriginLoader]:
    common = dict(with_text=tc.use_text, origins_per_chunk=tc.origins_per_chunk, seed=tc.seed)
    train = ld.OriginLoader(cfg, split_dirs["train"], dirs["attributes"], dirs["embeddings"], "train",
                            every=tc.train_every, batch_size=tc.batch_size, shuffle=True, **common)
    val = ld.OriginLoader(cfg, split_dirs["validation"], dirs["attributes"], dirs["embeddings"], "validation",
                          every=tc.val_every, batch_size=tc.eval_batch_size, shuffle=False, **common)
    if train.feature_names != val.feature_names or train.n_codes != val.n_codes:
        raise TrainError("train and validation datasets disagree on the features or the code tables")
    return train, val


def train_run(cfg: dict, tc: TrainConfig, dirs: dict, split_dirs: dict, out_dir: Path, *, resume: bool = False,
              overwrite: bool = False, stop_after: int | None = None, log=print) -> dict:
    """Train for ``tc.epochs`` epochs (or stop after ``stop_after``, to be continued with ``resume``); see the module doc for the files written."""
    out_dir = Path(out_dir)
    last_path, best_path = out_dir / "last.pt", out_dir / "best.pt"
    if last_path.exists() and not (resume or overwrite):
        raise TrainError(f"{out_dir} already holds a run; use --resume to continue it or --overwrite to start again")
    out_dir.mkdir(parents=True, exist_ok=True)
    train_loader, val_loader = _loaders(cfg, tc, dirs, split_dirs)

    torch.manual_seed(tc.seed)
    model = md.build_model(train_loader, tc.use_text, hidden=tc.hidden, dropout=tc.dropout)
    opt = torch.optim.AdamW(model.parameters(), lr=tc.lr, weight_decay=tc.weight_decay)
    per_epoch = train_loader.batches_per_epoch(0)
    total_steps = per_epoch * tc.epochs
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: cosine_factor(s, total_steps))
    history: list[dict] = []
    best = {"epoch": 0, "mean_pinball": math.inf}
    start_epoch = 0

    if resume and last_path.exists():
        ck = torch.load(last_path, map_location="cpu", weights_only=False)
        if ck["config"] != asdict(tc):
            raise TrainError("the settings differ from those of the run being resumed; start a new run or restore the settings")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        sched.load_state_dict(ck["scheduler"])
        torch.set_rng_state(ck["rng_state"])
        history, best, start_epoch = ck["history"], ck["best"], ck["epoch"]
        log(f"resuming after epoch {start_epoch} of {tc.epochs}")

    log(f"training {'WITH' if tc.use_text else 'without'} text: {len(train_loader.origins)} train origins, {train_loader.n_rows:,} rows, "
        f"{per_epoch:,} batches/epoch; validation {len(val_loader.origins)} origins, {val_loader.n_rows:,} rows; "
        f"{model.n_parameters():,} parameters")
    for epoch in range(start_epoch + 1, tc.epochs + 1):
        if stop_after is not None and epoch > stop_after:
            break
        t0 = time.perf_counter()
        model.train()
        loss_sum = rows = 0.0
        beat = max(1, per_epoch // 5)
        for i, b in enumerate(train_loader.iter_epoch(epoch - 1), 1):
            tb = ld.to_torch(b)
            opt.zero_grad()
            loss = md.pinball_loss(model(tb), tb["target"], mt.QUANTILE_LEVELS)
            if not torch.isfinite(loss):
                raise TrainError(f"the training loss became {loss.item()} in epoch {epoch}, batch {i}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), tc.grad_clip)
            opt.step()
            sched.step()
            loss_sum += loss.item() * len(b)
            rows += len(b)
            if i % beat == 0 and i < per_epoch:
                log(f"  epoch {epoch}: {i:,}/{per_epoch:,} batches, running train loss {loss_sum / rows:.4f}, {time.perf_counter() - t0:.0f} s")
        val, val_rounded = evaluate_pair(model, val_loader)
        rec = {"epoch": epoch, "train_loss": loss_sum / rows, "val": val, "val_rounded": val_rounded, "seconds": time.perf_counter() - t0,
               "lr_end": sched.get_last_lr()[0]}
        history.append(rec)
        improved = val["mean_pinball"] < best["mean_pinball"]
        if improved:
            best = {"epoch": epoch, "mean_pinball": val["mean_pinball"]}
        ck = {"model": model.state_dict(), "optimizer": opt.state_dict(), "scheduler": sched.state_dict(), "rng_state": torch.get_rng_state(),
              "config": asdict(tc), "epoch": epoch, "history": history, "best": best,
              "meta": {"feature_names": train_loader.feature_names, "n_codes": train_loader.n_codes, "text_dim": train_loader.text_dim,
                       "split_definition_sha256": splits.definition_sha256(cfg)}}
        torch.save(ck, last_path)
        if improved:
            torch.save(ck, best_path)
        (out_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        log(f"epoch {epoch}/{tc.epochs}: train {rec['train_loss']:.4f}  val pinball {val['mean_pinball']:.4f}  wQL {val['wql']:.4f}  "
            f"cover80 {val['coverage_80']:.3f}  | rounded: pinball {val_rounded['mean_pinball']:.4f} cover80 {val_rounded['coverage_80']:.3f}  "
            f"{'(best)' if improved else ''} {rec['seconds']:.0f} s")
    return {"history": history, "best": best, "train_loader": train_loader, "val_loader": val_loader, "model_params": model.n_parameters()}


# ---------------------------------------------------------------------------------------------
# comparison, checks, report
# ---------------------------------------------------------------------------------------------


def load_baselines(path: Path, cfg: dict) -> dict | None:
    """The saved validation baselines, or None if not saved. Refuses a file made with another split definition."""
    if not Path(path).is_file():
        return None
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("split") != "validation" or data.get("split_definition_sha256") != splits.definition_sha256(cfg):
        raise TrainError(f"{path} was made for another split or split definition; re-run the baselines with --save")
    return data


def compare_table(model_result: dict, base: dict | None, comparable: bool, rounded: dict | None = None) -> list[str]:
    cols = ("mean_pinball", "wql", "coverage_80", "mae_p50")
    mine = [("model (best epoch)", model_result)]
    if rounded is not None:
        mine.append(("model, whole events", rounded))
    rows = list(mine)
    if base:
        rows += [(f"baseline {n}", r) for n, r in base["results"].items()]
    lines = [f"  {'':<26}" + "".join(f"{c:>14}" for c in cols)]
    for name, r in rows:
        lines.append(f"  {name:<26}" + "".join(f"{(r[c] if r[c] is not None else float('nan')):>14.4f}" for c in cols))
    if not base:
        lines.append("  (no saved baselines found: run python -m hm_forecast.evaluation.baselines --split validation --save)")
    elif not comparable:
        lines.append("  NOT COMPARABLE: this trial scored thinned validation origins, the baselines scored all of them.")
    elif model_result["n_rows"] != next(iter(base["results"].values()))["n_rows"]:
        lines.append("  NOT COMPARABLE: the model and the baselines scored a different number of article-days.")
    else:
        best_name, best_r = min(base["results"].items(), key=lambda kv: kv[1]["mean_pinball"])
        for name, r in mine:
            d = r["mean_pinball"] - best_r["mean_pinball"]
            lines.append(f"  {name} vs best baseline ({best_name}): mean pinball {d:+.4f} ({d / best_r['mean_pinball']:+.1%}); lower is better")
    return lines


def run_checks(out: dict, tc: TrainConfig) -> list[dict]:
    checks: list[dict] = []

    def add(name: str, ok: bool, detail: str) -> None:
        checks.append({"name": name, "ok": bool(ok), "detail": detail})

    hist, best = out["history"], out["best"]
    add("epochs_recorded", [h["epoch"] for h in hist] == list(range(1, tc.epochs + 1)), f"{len(hist)} epochs recorded for {tc.epochs} requested")
    add("losses_finite", all(math.isfinite(h["train_loss"]) and math.isfinite(h["val"]["mean_pinball"]) for h in hist), "training and validation losses are finite")
    add("no_crossing_in_validation", all(h["val"]["crossing_rate"] == 0 for h in hist), "crossing rate 0 in every epoch")
    add("validation_rows_constant", len({h["val"]["n_rows"] for h in hist}) == 1 and hist[0]["val"]["n_rows"] == out["val_loader"].n_rows * out["val_loader"].horizon,
        f"{hist[0]['val']['n_rows']:,} article-days scored every epoch = rows x {out['val_loader'].horizon}")
    add("rounded_scores_present_and_noncrossing", all("val_rounded" in h and h["val_rounded"]["crossing_rate"] == 0
                                                    and h["val_rounded"]["n_rows"] == h["val"]["n_rows"] for h in hist),
        "every epoch has a whole-event score over the same article-days, with no crossing")
    pinballs = [h["val"]["mean_pinball"] for h in hist]
    add("best_epoch_is_the_minimum", best["epoch"] == 1 + int(np.argmin(pinballs)) and abs(best["mean_pinball"] - min(pinballs)) < 1e-12,
        f"best epoch {best['epoch']} (validation pinball {best['mean_pinball']:.4f})")
    return checks


def reload_check(out_dir: Path, out: dict, tc: TrainConfig) -> dict:
    """best.pt, loaded into a fresh model, must reproduce the recorded validation score exactly."""
    ck = torch.load(Path(out_dir) / "best.pt", map_location="cpu", weights_only=False)
    model = md.build_model(out["train_loader"], tc.use_text, hidden=tc.hidden, dropout=tc.dropout)
    model.load_state_dict(ck["model"])
    again = evaluate(model, out["val_loader"])["mean_pinball"]
    rec = next(h for h in out["history"] if h["epoch"] == ck["epoch"])["val"]["mean_pinball"]
    return {"name": "best_checkpoint_reproduces_its_score", "ok": abs(again - rec) < 1e-9,
            "detail": f"epoch {ck['epoch']}: recorded {rec:.6f}, reloaded {again:.6f}"}


def write_report(out_dir: Path, tc: TrainConfig, out: dict, base: dict | None, checks: list[dict], cfg: dict) -> Path:
    best_rec = next(h for h in out["history"] if h["epoch"] == out["best"]["epoch"])
    payload = {"settings": asdict(tc), "split_definition_sha256": splits.definition_sha256(cfg), "best_epoch": out["best"]["epoch"],
               "validation_best": best_rec["val"], "validation_best_rounded": best_rec["val_rounded"], "comparable_with_baselines": tc.comparable_with_baselines,
               "baselines_validation": None if base is None else base["results"], "parameters": out["model_params"],
               "checks_passed": all(c["ok"] for c in checks)}
    path = Path(out_dir) / "report.json"
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Train the quantile network on the train split and score it on validation after every epoch "
                                "(the locked test split cannot be requested). Exit 0 = ok, 1 = a check failed, 2 = could not run.")
    p.add_argument("--config", type=Path, default=splits.DEFAULT_DATA_CONFIG)
    p.add_argument("--name", required=True, help="Run name; files go to artifacts/models/<name>/.")
    p.add_argument("--text", action="store_true", help="Give the model the sentence vectors (default: no text).")
    p.add_argument("--epochs", type=int, default=TrainConfig.epochs)
    p.add_argument("--lr", type=float, default=TrainConfig.lr)
    p.add_argument("--weight-decay", type=float, default=TrainConfig.weight_decay)
    p.add_argument("--batch-size", type=int, default=TrainConfig.batch_size)
    p.add_argument("--hidden", type=int, default=TrainConfig.hidden)
    p.add_argument("--dropout", type=float, default=TrainConfig.dropout)
    p.add_argument("--seed", type=int, default=TrainConfig.seed)
    p.add_argument("--train-every", type=int, default=1, help="Train on every N-th origin (default 1 = all 588).")
    p.add_argument("--val-every", type=int, default=1, help="Score every N-th validation origin (default 1 = all 50; above 1 is a trial).")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR)
    p.add_argument("--baselines-dir", type=Path, default=bl.DEFAULT_OUTPUT_DIR)
    p.add_argument("--attributes-dir", type=Path, default=aa.DEFAULT_OUTPUT_DIR)
    p.add_argument("--embeddings-dir", type=Path, default=et.DEFAULT_OUTPUT_DIR)
    a = p.parse_args(argv)
    try:
        tc = TrainConfig(use_text=a.text, epochs=a.epochs, lr=a.lr, weight_decay=a.weight_decay, batch_size=a.batch_size, hidden=a.hidden,
                         dropout=a.dropout, seed=a.seed, train_every=a.train_every, val_every=a.val_every)
        config = yaml.safe_load(a.config.read_text(encoding="utf-8"))
        cfg = splits.settings(config)
        dirs = {"attributes": a.attributes_dir, "embeddings": a.embeddings_dir}
        split_dirs = {s: ds.default_output_dir(config, s) for s in ld.ALLOWED_SPLITS}
        out_dir = a.models_dir / a.name
        t0 = time.perf_counter()
        out = train_run(cfg, tc, dirs, split_dirs, out_dir, resume=a.resume, overwrite=a.overwrite)
        checks = run_checks(out, tc) + [reload_check(out_dir, out, tc)]
        base = load_baselines(a.baselines_dir / "baselines_validation.json", cfg)
        best_val = next(h for h in out["history"] if h["epoch"] == out["best"]["epoch"])["val"]
        print(f"\n===== run {a.name}: best epoch {out['best']['epoch']} of {tc.epochs}, {time.perf_counter() - t0:.0f} s =====")
        best_rec = next(h for h in out["history"] if h["epoch"] == out["best"]["epoch"])
        print("\n".join(compare_table(best_val, base, tc.comparable_with_baselines, best_rec["val_rounded"])))
        print("\nchecks:")
        print("\n".join(ld.format_checks(checks)))
        print(f"\nsaved: {write_report(out_dir, tc, out, base, checks, cfg)}")
        return 0 if all(c["ok"] for c in checks) else 1
    except (TrainError, md.ModelError, ld.LoaderError, ds.DatasetError, aa.AttributesError, et.EmbedError, splits.SplitLockedError,
            OSError, ValueError, KeyError) as exc:
        print(f"could not run: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
