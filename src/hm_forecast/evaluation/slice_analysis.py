"""Where does text help? Validation scores of the saved models, split by how much an article's history says (Stage 6, step 8).

The slices are fixed here in advance and use only what is known at the forecast origin (the history features), never
the target. Every validation article-origin falls in exactly one bucket of each slice:

    sales_28d    events in the 28 days before the origin:      1-2 | 3-9 | 10-29 | 30+
    article_age  days since the article's first sale:           under 28 | 28-89 | 90+ | unknown (first sale in the data's first 28 days,
                                                                so the true age is unknown: the oldest articles)

For every saved run the best checkpoint is reloaded and scored on all 50 validation origins with whole-event forecasts
(the same scoring as in training). Per bucket the script reports mean pinball for each group, and the difference
"second group minus first group" paired by seed with a 95% Student-t interval over seeds.

Eight buckets are looked at, so one "excludes 0" among them can happen by chance; treat a single hit as a lead, not a result.
Outputs: artifacts/figures/slices.md, slices.json, fig_slices.png. Exit codes: 0 = done and all checks passed,
1 = a check failed, 2 = could not run.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from hm_forecast.data import splits
from hm_forecast.evaluation import metrics as mt
from hm_forecast.evaluation import report_figures as rf
from hm_forecast.features import article_attributes as aa
from hm_forecast.features import origin_dataset as ds
from hm_forecast.text import embed_texts as et
from hm_forecast.training import loader as ld
from hm_forecast.training import model as md
from hm_forecast.training import train as tr

SLICE_TITLES = {"sales_28d": "events in the last 28 days", "article_age": "days since first sale"}
BUCKETS = {
    "sales_28d": ["1-2", "3-9", "10-29", "30+"],
    "article_age": ["under 28 d", "28-89 d", "90+ d", "unknown"],
}
SALES_EDGES = (3, 10, 30)  # lower edges of buckets 2..4
AGE_EDGES = (28, 90)


class SliceError(Exception):
    """A checkpoint or run could not be scored."""


def _raw_count(col: np.ndarray) -> np.ndarray:
    """Undo log1p of a transformed count feature."""
    return np.rint(np.expm1(col.astype(np.float64)))


def assign_buckets(features: np.ndarray, feature_names: list[str]) -> dict[str, np.ndarray]:
    """Bucket number per row for each slice (-1 = in none, which should never happen for an eligible article)."""
    col = {n: features[:, i] for i, n in enumerate(feature_names)}
    for needed in ("sum_28", "days_since_first_sale", "unknown_age"):
        if needed not in col:
            raise SliceError(f"the feature {needed!r} is needed for the slices but is not in the dataset")
    sales = _raw_count(col["sum_28"])
    b_sales = np.where(sales < 1, -1, np.searchsorted(SALES_EDGES, sales, side="right"))
    age = _raw_count(col["days_since_first_sale"])
    b_age = np.where(col["unknown_age"] > 0.5, 3, np.searchsorted(AGE_EDGES, age, side="right"))
    b_age = np.where((age < 0) & (col["unknown_age"] <= 0.5), -1, b_age)
    return {"sales_28d": b_sales.astype(np.int64), "article_age": b_age.astype(np.int64)}


def score_slices(model: md.QuantileNet, loader: ld.OriginLoader) -> dict:
    """{slice: {"buckets": {label: metrics or None}, "unassigned_rows": int}} over one pass of the (unshuffled) loader."""
    accs = {s: [mt.MetricAccumulator(loader.horizon, mt.QUANTILE_LEVELS) for _ in labels] for s, labels in BUCKETS.items()}
    used = {s: [False] * len(labels) for s, labels in BUCKETS.items()}
    unassigned = {s: 0 for s in BUCKETS}
    model.eval()
    with torch.no_grad():
        for b in loader.iter_epoch(0):
            q = np.rint(model(ld.to_torch(b)).numpy().astype(np.float64))
            for s, ids in assign_buckets(b.features, loader.feature_names).items():
                unassigned[s] += int((ids < 0).sum())
                for k in range(len(BUCKETS[s])):
                    m = ids == k
                    if m.any():
                        accs[s][k].update(b.target[m], q[m])
                        used[s][k] = True
    return {s: {"buckets": {lab: (accs[s][k].result() if used[s][k] else None) for k, lab in enumerate(BUCKETS[s])},
                "unassigned_rows": unassigned[s]} for s in BUCKETS}


def load_best_model(models_dir: Path, name: str, cfg: dict, dirs: dict, split_dir: Path) -> tuple[md.QuantileNet, ld.OriginLoader, dict]:
    """The best checkpoint of a run, a validation loader for it, and the run's report."""
    d = Path(models_dir) / name
    try:
        ck = torch.load(d / "best.pt", map_location="cpu", weights_only=False)
        report = json.loads((d / "report.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise SliceError(f"cannot read run {name}: {exc}") from exc
    if ck["meta"]["split_definition_sha256"] != splits.definition_sha256(cfg):
        raise SliceError(f"run {name} was trained under another split definition")
    tc = tr.TrainConfig(**ck["config"])
    loader = ld.OriginLoader(cfg, split_dir, dirs["attributes"], dirs["embeddings"], "validation", every=1, batch_size=tc.eval_batch_size,
                             shuffle=False, with_text=tc.use_text, origins_per_chunk=tc.origins_per_chunk, seed=tc.seed)
    if loader.feature_names != ck["meta"]["feature_names"] or loader.n_codes != ck["meta"]["n_codes"]:
        raise SliceError(f"run {name}: the dataset's features or code tables differ from the ones the model was trained on")
    model = md.build_model(loader, tc.use_text, hidden=tc.hidden, dropout=tc.dropout)
    model.load_state_dict(ck["model"])
    return model, loader, {"report": report, "seed": tc.seed, "use_text": tc.use_text, "epoch": ck["epoch"], "name": name}


# ---------------------------------------------------------------------------------------------
# aggregation
# ---------------------------------------------------------------------------------------------


def overall_from_buckets(slice_result: dict, key: str = "mean_pinball") -> float:
    """Row-weighted mean of a bucket metric = the overall metric over the same rows."""
    parts = [(r["n_rows"], r[key]) for r in slice_result["buckets"].values() if r is not None]
    return sum(n * v for n, v in parts) / sum(n for n, _ in parts)


def aggregate(groups: dict[str, list[dict]]) -> dict:
    """groups: {label: [run dict with 'slices': score_slices output]} -> per slice and bucket statistics and the paired difference."""
    labels = list(groups)
    out: dict = {"groups": labels, "slices": {}}
    for s, buckets in BUCKETS.items():
        rows = []
        for lab in buckets:
            entry: dict = {"bucket": lab, "groups": {}}
            for g, runs in groups.items():
                vals = [r["slices"][s]["buckets"][lab] for r in runs]
                if any(v is None for v in vals):
                    entry["groups"][g] = None
                    continue
                pins = [v["mean_pinball"] for v in vals]
                m, sd = rf.mean_sd(pins)
                entry["groups"][g] = {"mean": m, "sd": sd, "values": pins, "seeds": [r["seed"] for r in runs]}
            first = next((v for v in entry["groups"].values() if v is not None), None)
            entry["share_of_rows"] = None
            entry["n_article_days"] = None if first is None else groups[labels[0]][0]["slices"][s]["buckets"][lab]["n_rows"]
            if len(labels) >= 2 and all(entry["groups"][g] is not None for g in labels[:2]):
                a = dict(zip(entry["groups"][labels[0]]["seeds"], entry["groups"][labels[0]]["values"]))
                b = dict(zip(entry["groups"][labels[1]]["seeds"], entry["groups"][labels[1]]["values"]))
                p = rf.paired_difference(a, b)
                p["relative"] = p["mean"] / entry["groups"][labels[0]]["mean"]
                entry["paired"] = p
            rows.append(entry)
        total = sum(e["n_article_days"] or 0 for e in rows)
        for e in rows:
            e["share_of_rows"] = None if not total or e["n_article_days"] is None else e["n_article_days"] / total
        out["slices"][s] = rows
    return out


# ---------------------------------------------------------------------------------------------
# output
# ---------------------------------------------------------------------------------------------


def format_tables(agg: dict) -> str:
    g1, g2 = agg["groups"][:2] if len(agg["groups"]) >= 2 else (agg["groups"][0], None)
    lines = ["# Where does text help? Validation pinball by article slice (whole-event forecasts)", "",
             f"Difference = {g2} minus {g1}, paired by seed; negative means {g2} is better. 95% Student-t interval over seeds. "
             "Eight buckets are examined, so one 'yes' can be chance; treat a single hit as a lead.", ""]
    for s, rows in agg["slices"].items():
        lines += [f"## By {SLICE_TITLES[s]}", "", f"| bucket | share of article-days | {g1} | " + (f"{g2} | difference | 95% interval | excludes 0? | relative |" if g2 else ""),
                  "|---|---|---|" + ("---|---|---|---|---|" if g2 else "")]
        for e in rows:
            def cell(g):
                v = e["groups"].get(g)
                return "n/a" if v is None else rf._pm(v["mean"], v["sd"])

            share = "n/a" if e["share_of_rows"] is None else f"{e['share_of_rows']:.1%}"
            line = f"| {e['bucket']} | {share} | {cell(g1)} |"
            if g2:
                p = e.get("paired")
                if p is None:
                    line += f" {cell(g2)} | n/a | n/a | n/a | n/a |"
                else:
                    ci = "n/a (one seed)" if p["ci95"] is None else f"[{p['ci95'][0]:+.4f}, {p['ci95'][1]:+.4f}]"
                    ex = "n/a" if p["ci_excludes_zero"] is None else ("yes" if p["ci_excludes_zero"] else "no")
                    line += f" {cell(g2)} | {p['mean']:+.4f} | {ci} | {ex} | {p['relative']:+.2%} |"
            lines.append(line)
        lines.append("")
    return "\n".join(lines)


def _ticker():
    from matplotlib import ticker

    return ticker


def fig_slices(agg: dict, path: Path) -> None:
    plt = rf._mpl()
    if len(agg["groups"]) < 2:
        raise SliceError("the slice figure compares two groups")
    fig, axes = plt.subplots(len(agg["slices"]), 1, figsize=(8, 6.4), sharex=True)
    lo = hi = 0.0
    for ax, (s, rows) in zip(axes, agg["slices"].items()):
        ys = list(range(len(rows)))[::-1]
        for y, e in zip(ys, rows):
            p = e.get("paired")
            if p is None:
                continue
            ci = p["ci95"] or [p["mean"], p["mean"]]
            lo, hi = min(lo, ci[0]), max(hi, ci[1])
            ax.plot(ci, [y, y], color="#257de0", linewidth=2, solid_capstyle="round")
            ax.plot([p["mean"]], [y], marker="o", color="#257de0", markersize=6, markeredgecolor="white")
            share = "" if e["share_of_rows"] is None else f"  ({e['share_of_rows']:.0%} of rows)"
            ax.text(1.01, y, share.strip(), transform=ax.get_yaxis_transform(), va="center", fontsize=8, color=rf.INK_SOFT)
        ax.axvline(0, color=rf.INK_SOFT, linewidth=1, linestyle=":")
        ax.set_yticks(ys, [e["bucket"] for e in rows])
        ax.set_title(f"By {SLICE_TITLES[s]}", loc="left", fontsize=10)
        ax.grid(axis="y", visible=False)
    pad = 0.15 * (hi - lo or 0.01)
    axes[-1].set_xlim(lo - pad, hi + pad)
    for ax in axes:
        ax.xaxis.set_major_locator(_ticker().MaxNLocator(6))
        ax.xaxis.set_major_formatter(_ticker().FormatStrFormatter("%.3f"))
    axes[-1].set_xlabel(f"{agg['groups'][1]} minus {agg['groups'][0]}: validation mean pinball (negative = {agg['groups'][1]} better)\n"
                        "dot = mean over seeds, line = 95% interval")
    axes[-1].xaxis.label.set_size(8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def run_checks(groups: dict[str, list[dict]], dataset_rows: int, paths: list[Path]) -> list[dict]:
    checks: list[dict] = []

    def add(name: str, ok: bool, detail: str) -> None:
        checks.append({"name": name, "ok": bool(ok), "detail": detail})

    runs = [r for g in groups.values() for r in g]
    add("runs_found", len(runs) > 0 and all(groups.values()), f"{len(runs)} runs in {len(groups)} groups")
    report_ok = all(abs(overall_from_buckets(r["slices"][s]) - r["report"]["validation_best_rounded"]["mean_pinball"]) <= 1e-9 for r in runs for s in BUCKETS)
    add("buckets_add_up_to_the_saved_score", report_ok,
        "for every run and slice, the row-weighted bucket scores equal the whole-event validation pinball saved by training")
    add("every_row_in_exactly_one_bucket", all(r["slices"][s]["unassigned_rows"] == 0
                                              and sum(b["n_rows"] for b in r["slices"][s]["buckets"].values() if b) == dataset_rows * 7
                                              for r in runs for s in BUCKETS), f"each slice covers {dataset_rows:,} article-origins x 7 days, none unassigned")
    sizes = {tuple((s, lab, (b or {}).get("n_rows")) for s in BUCKETS for lab, b in r["slices"][s]["buckets"].items()) for r in runs}
    add("same_buckets_in_every_run", len(sizes) == 1, "every run puts the same rows in the same buckets")
    add("no_empty_bucket", all(b is not None for r in runs for s in BUCKETS for b in r["slices"][s]["buckets"].values()), "all buckets contain rows")
    seeds = [sorted(r["seed"] for r in g) for g in groups.values()]
    add("groups_share_seeds", all(s == seeds[0] for s in seeds), "; ".join(f"{k}={sorted(r['seed'] for r in v)}" for k, v in groups.items()))
    add("text_flag_matches_group", all(len({r["use_text"] for r in g}) == 1 for g in groups.values()), "each group is all text or all no-text")
    add("best_epoch_matches_report", all(r["epoch"] == r["report"]["best_epoch"] for r in runs), "the loaded checkpoint is the epoch the report names")
    add("files_written", all(p.is_file() and p.stat().st_size > 0 for p in paths), f"{len(paths)} files in {paths[0].parent}")
    return checks


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Score the saved models by article slice on validation. Exit 0 = ok, 1 = a check failed, 2 = could not run.")
    p.add_argument("--config", type=Path, default=splits.DEFAULT_DATA_CONFIG)
    p.add_argument("--models-dir", type=Path, default=rf.DEFAULT_MODELS_DIR)
    p.add_argument("--out-dir", type=Path, default=rf.DEFAULT_OUT_DIR)
    p.add_argument("--group", action="append", help="'label=run1,run2,...' (repeat). Default: the nt_e4 / tx_e4 runs.")
    p.add_argument("--attributes-dir", type=Path, default=aa.DEFAULT_OUTPUT_DIR)
    p.add_argument("--embeddings-dir", type=Path, default=et.DEFAULT_OUTPUT_DIR)
    a = p.parse_args(argv)
    try:
        config = yaml.safe_load(a.config.read_text(encoding="utf-8"))
        cfg = splits.settings(config)
        spec = dict(rf.parse_group(g) for g in a.group) if a.group else rf.DEFAULT_GROUPS
        dirs = {"attributes": a.attributes_dir, "embeddings": a.embeddings_dir}
        val_dir = ds.default_output_dir(config, "validation")
        groups: dict[str, list[dict]] = {}
        dataset_rows = 0
        t0 = time.perf_counter()
        for label, names in spec.items():
            groups[label] = []
            for name in names:
                model, loader, info = load_best_model(a.models_dir, name, cfg, dirs, val_dir)
                dataset_rows = loader.n_rows
                info["slices"] = score_slices(model, loader)
                groups[label].append(info)
                print(f"scored {name} (best epoch {info['epoch']}) in {time.perf_counter() - t0:.0f} s so far", flush=True)
        agg = aggregate(groups)
        a.out_dir.mkdir(parents=True, exist_ok=True)
        paths = [a.out_dir / "slices.md", a.out_dir / "slices.json", a.out_dir / "fig_slices.png"]
        paths[0].write_text(format_tables(agg), encoding="utf-8")
        paths[1].write_text(json.dumps(agg, indent=2), encoding="utf-8")
        fig_slices(agg, paths[2])
        checks = run_checks(groups, dataset_rows, paths)
        print("\n" + format_tables(agg))
        print("checks:")
        print("\n".join(ld.format_checks(checks)))
        print("\nwritten:\n" + "\n".join(f"  {x}" for x in paths))
        return 0 if all(c["ok"] for c in checks) else 1
    except (SliceError, rf.ReportError, tr.TrainError, md.ModelError, ld.LoaderError, ds.DatasetError, aa.AttributesError, et.EmbedError,
            splits.SplitLockedError, OSError, ValueError, KeyError, ImportError) as exc:
        print(f"could not run: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
