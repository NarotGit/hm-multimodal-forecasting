"""Tables and figures for the report, built only from saved run files (Stage 6, step 7).

Reads ``artifacts/models/<run>/report.json`` + ``history.json`` and the saved validation baselines, then writes to
``artifacts/figures/``:

    tables.md                    model vs baselines (mean +/- sd over seeds), paired text vs no-text, pinball by day
    summary.json                 the same numbers for the report text
    fig_main_comparison.png      mean pinball per baseline and per model group (dots = single seeds)
    fig_by_horizon.png           pinball for forecast day 1 .. 7
    fig_calibration.png          share of targets at or below each forecast quantile
    fig_learning_curves.png      validation pinball after every epoch, one line per run

Nothing is retrained or re-scored here. Only runs scored on all validation origins are accepted, and every file must
carry the current split definition. Exit codes: 0 = done and all checks passed, 1 = a check failed, 2 = could not run.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import yaml

from hm_forecast.data import splits

DEFAULT_MODELS_DIR = Path("artifacts") / "models"
DEFAULT_BASELINES_DIR = Path("artifacts") / "baselines"
DEFAULT_OUT_DIR = Path("artifacts") / "figures"
DEFAULT_GROUPS = {
    "no text": ["nt_e4", "nt_e4_s1", "nt_e4_s2"],
    "text": ["tx_e4", "tx_e4_s1", "tx_e4_s2"],
}
METRICS = ("mean_pinball", "wql", "mae_p50", "coverage_80", "coverage_90")
# two-sided 95% critical values of Student's t for 1..20 degrees of freedom
T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
       11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131, 16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086}
# colours: first two slots of the validated categorical palette; baselines in neutral greys
INK, INK_SOFT, GRID = "#191919", "#666666", "#e4e4e4"
GROUP_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]
GROUP_MARKERS = ["o", "s", "^", "D"]
BASE_BEST, BASE_OTHER = "#4d4d4d", "#9c9c9c"


class ReportError(Exception):
    """A run or baseline file is missing, incomplete or not comparable."""


# ---------------------------------------------------------------------------------------------
# loading
# ---------------------------------------------------------------------------------------------


def _read(path: Path) -> dict | list:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ReportError(f"cannot read {path}: {exc}") from exc


def load_baselines(path: Path, cfg: dict) -> dict:
    data = _read(path)
    if data.get("split") != "validation" or data.get("split_definition_sha256") != splits.definition_sha256(cfg):
        raise ReportError(f"{path} is for another split or split definition; re-run the baselines with --save")
    return data


def load_run(models_dir: Path, name: str) -> dict:
    d = Path(models_dir) / name
    report, history = _read(d / "report.json"), _read(d / "history.json")
    for key in ("settings", "best_epoch", "validation_best", "validation_best_rounded", "comparable_with_baselines", "split_definition_sha256"):
        if key not in report:
            raise ReportError(f"{d / 'report.json'} lacks '{key}' (run made before whole-event scoring? train it again under a new name)")
    return {"name": name, "report": report, "history": history, "seed": report["settings"]["seed"], "use_text": report["settings"]["use_text"]}


def load_groups(models_dir: Path, groups: dict[str, list[str]]) -> dict[str, list[dict]]:
    return {label: [load_run(models_dir, n) for n in names] for label, names in groups.items()}


# ---------------------------------------------------------------------------------------------
# numbers
# ---------------------------------------------------------------------------------------------


def mean_sd(values: list[float]) -> tuple[float, float | None]:
    """Mean and sample standard deviation (None for a single value)."""
    n = len(values)
    if n == 0:
        raise ReportError("no values to average")
    m = sum(values) / n
    if n == 1:
        return m, None
    return m, math.sqrt(sum((v - m) ** 2 for v in values) / (n - 1))


def paired_difference(a: dict[int, float], b: dict[int, float]) -> dict:
    """b - a over the seeds both have. 95% interval uses Student's t (needs 2+ seeds)."""
    if set(a) != set(b):
        raise ReportError(f"the two groups were not run with the same seeds: {sorted(a)} vs {sorted(b)}")
    seeds = sorted(a)
    diffs = [b[s] - a[s] for s in seeds]
    m, sd = mean_sd(diffs)
    n = len(diffs)
    half = None
    if sd is not None:
        if n - 1 not in T95:
            raise ReportError(f"{n} seeds is outside the supported range (2..21)")
        half = T95[n - 1] * sd / math.sqrt(n)
    return {"seeds": seeds, "diffs": diffs, "mean": m, "sd": sd, "n": n,
            "ci95": None if half is None else [m - half, m + half],
            "ci_excludes_zero": None if half is None else bool(m - half > 0 or m + half < 0)}


def group_stats(runs: list[dict]) -> dict:
    """Per metric: mean and sd over seeds, raw and whole-event; plus curves by day, by level, and best epochs."""
    out: dict = {"n": len(runs), "seeds": [r["seed"] for r in runs], "runs": [r["name"] for r in runs],
                 "best_epochs": [r["report"]["best_epoch"] for r in runs]}
    for kind, key in (("raw", "validation_best"), ("rounded", "validation_best_rounded")):
        stats = {}
        for m in METRICS:
            vals = [r["report"][key][m] for r in runs]
            stats[m] = {"mean": mean_sd(vals)[0], "sd": mean_sd(vals)[1], "values": vals}
        for vec in ("pinball_by_step", "below_rate", "pinball_by_level"):
            cols = list(zip(*[r["report"][key][vec] for r in runs]))
            stats[vec] = {"mean": [mean_sd(list(c))[0] for c in cols], "sd": [mean_sd(list(c))[1] for c in cols]}
        out[kind] = stats
    return out


def build_summary(groups: dict[str, list[dict]], base: dict) -> dict:
    stats = {label: group_stats(runs) for label, runs in groups.items()}
    best_name, best = min(base["results"].items(), key=lambda kv: kv[1]["mean_pinball"])
    summary = {"baselines": base["results"], "best_baseline": best_name, "groups": stats, "paired": None,
               "vs_best_baseline": {}}
    for label, g in stats.items():
        summary["vs_best_baseline"][label] = {kind: {"mean_diff": g[kind]["mean_pinball"]["mean"] - best["mean_pinball"],
                                                       "relative": (g[kind]["mean_pinball"]["mean"] - best["mean_pinball"]) / best["mean_pinball"]}
                                              for kind in ("raw", "rounded")}
    labels = list(groups)
    if len(labels) >= 2:
        a, b = labels[0], labels[1]
        summary["paired"] = {"a": a, "b": b}
        for kind, key in (("raw", "validation_best"), ("rounded", "validation_best_rounded")):
            for m in ("mean_pinball", "wql"):
                av = {r["seed"]: r["report"][key][m] for r in groups[a]}
                bv = {r["seed"]: r["report"][key][m] for r in groups[b]}
                summary["paired"][f"{kind}_{m}"] = paired_difference(av, bv)
    return summary


# ---------------------------------------------------------------------------------------------
# tables
# ---------------------------------------------------------------------------------------------


def _pm(mean: float, sd: float | None, digits: int = 4) -> str:
    return f"{mean:.{digits}f}" if sd is None else f"{mean:.{digits}f} ± {sd:.{digits}f}"


def format_tables(summary: dict) -> str:
    cols = ("mean_pinball", "wql", "mae_p50", "coverage_80")
    lines = ["# Validation results (all 50 validation origins; lower is better except coverage, nominal 0.80)", "",
             "## Model vs baselines", "", "| forecaster | mean pinball | wQL | MAE p50 | coverage 80% |", "|---|---|---|---|---|"]
    for name, r in summary["baselines"].items():
        lines.append(f"| baseline {name} | " + " | ".join(f"{r[c]:.4f}" for c in cols) + " |")
    for label, g in summary["groups"].items():
        for kind, tag in (("raw", "raw"), ("rounded", "whole events")):
            lines.append(f"| {label} ({tag}, {g['n']} seeds) | " + " | ".join(_pm(g[kind][c]["mean"], g[kind][c]["sd"]) for c in cols) + " |")
    lines += ["", f"Best baseline: {summary['best_baseline']}. Model groups are mean ± sample sd over seeds. 'Raw' coverage is low only because the "
              "network never forecasts exactly 0; 'whole events' rounds forecasts to integers.", "",
              "### Difference to the best baseline (mean pinball)", "", "| group | raw | whole events |", "|---|---|---|"]
    for label, v in summary["vs_best_baseline"].items():
        lines.append(f"| {label} | {v['raw']['mean_diff']:+.4f} ({v['raw']['relative']:+.1%}) | {v['rounded']['mean_diff']:+.4f} ({v['rounded']['relative']:+.1%}) |")
    p = summary["paired"]
    if p:
        lines += ["", f"## Paired by seed: {p['b']} minus {p['a']}", "",
                  "Negative = the second group is better. Each seed gives one difference; the interval is a 95% Student-t interval over seeds.", "",
                  "| score | per-seed differences | mean | sd | 95% interval | excludes 0? |", "|---|---|---|---|---|---|"]
        for key, d in p.items():
            if key in ("a", "b"):
                continue
            ci = "n/a (one seed)" if d["ci95"] is None else f"[{d['ci95'][0]:+.4f}, {d['ci95'][1]:+.4f}]"
            sd = "n/a" if d["sd"] is None else f"{d['sd']:.4f}"
            ex = "n/a" if d["ci_excludes_zero"] is None else ("yes" if d["ci_excludes_zero"] else "no")
            lines.append(f"| {key} | " + ", ".join(f"s{s}: {x:+.4f}" for s, x in zip(d["seeds"], d["diffs"])) + f" | {d['mean']:+.4f} | {sd} | {ci} | {ex} |")
    lines += ["", "## Pinball by forecast day (whole events)", "", "| forecaster | " + " | ".join(f"d{i}" for i in range(1, 8)) + " |", "|---|" + "---|" * 7]
    for name, r in summary["baselines"].items():
        lines.append(f"| baseline {name} | " + " | ".join(f"{v:.4f}" for v in r["pinball_by_step"]) + " |")
    for label, g in summary["groups"].items():
        lines.append(f"| {label} | " + " | ".join(f"{v:.4f}" for v in g["rounded"]["pinball_by_step"]["mean"]) + " |")
    lines += ["", "## Runs", "", "| group | run | seed | best epoch | validation pinball (raw) |", "|---|---|---|---|---|"]
    for label, g in summary["groups"].items():
        for name, seed, ep, v in zip(g["runs"], g["seeds"], g["best_epochs"], g["raw"]["mean_pinball"]["values"]):
            lines.append(f"| {label} | {name} | {seed} | {ep} | {v:.4f} |")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------------------------
# figures
# ---------------------------------------------------------------------------------------------


def _mpl():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK_SOFT, "axes.labelcolor": INK, "xtick.color": INK_SOFT, "ytick.color": INK_SOFT,
                         "text.color": INK, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
                         "grid.linewidth": 0.8, "axes.axisbelow": True, "legend.frameon": False, "figure.dpi": 150, "savefig.dpi": 150})
    return plt


def _base_style(i: int, is_best: bool) -> dict:
    return {"color": BASE_BEST if is_best else BASE_OTHER, "linestyle": "-" if is_best else (0, (4, 3)), "linewidth": 1.8 if is_best else 1.2}


def fig_main_comparison(summary: dict, path: Path) -> None:
    plt = _mpl()
    labels, vals, errs, colors, dots = [], [], [], [], []
    for name, r in summary["baselines"].items():
        labels.append(f"baseline {name}")
        vals.append(r["mean_pinball"])
        errs.append(0.0)
        colors.append(BASE_BEST if name == summary["best_baseline"] else BASE_OTHER)
        dots.append(None)
    for i, (label, g) in enumerate(summary["groups"].items()):
        labels.append(f"{label} (whole events)")
        vals.append(g["rounded"]["mean_pinball"]["mean"])
        errs.append(g["rounded"]["mean_pinball"]["sd"] or 0.0)
        colors.append(GROUP_COLORS[i % len(GROUP_COLORS)])
        dots.append(g["rounded"]["mean_pinball"]["values"])
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ypos = list(range(len(labels)))[::-1]
    ax.barh(ypos, vals, color=colors, height=0.62, edgecolor="white", linewidth=1.5)
    for y, v, e, d in zip(ypos, vals, errs, dots):
        if d:
            ax.scatter(d, [y] * len(d), color=INK, s=14, zorder=3)
            ax.errorbar([v], [y], xerr=[e], color=INK, capsize=3, linewidth=1, zorder=3)
        ax.text(max(v, max(d) if d else v) + 0.012, y, f"{v:.4f}", va="center", color=INK, fontsize=9)
    ax.set_yticks(ypos, labels)
    ax.set_xlabel("mean pinball on validation (lower is better)")
    ax.set_xlim(0, max(vals) * 1.15)
    ax.grid(axis="y", visible=False)
    ax.set_title("Validation pinball: baselines and models\n(dots = single seeds, bar = mean, whisker = sd)", loc="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_by_horizon(summary: dict, path: Path) -> None:
    plt = _mpl()
    fig, ax = plt.subplots(figsize=(8, 4.4))
    days = list(range(1, 8))
    for i, (name, r) in enumerate(summary["baselines"].items()):
        if name == "zero":
            continue
        st = _base_style(i, name == summary["best_baseline"])
        ax.plot(days, r["pinball_by_step"], label=f"baseline {name}", **st)
    for i, (label, g) in enumerate(summary["groups"].items()):
        c, mk = GROUP_COLORS[i % len(GROUP_COLORS)], GROUP_MARKERS[i % len(GROUP_MARKERS)]
        m = g["rounded"]["pinball_by_step"]["mean"]
        sd = [s or 0.0 for s in g["rounded"]["pinball_by_step"]["sd"]]
        ax.plot(days, m, color=c, marker=mk, markersize=5, linewidth=2, label=f"{label} (mean of {g['n']} seeds)")
        ax.fill_between(days, [a - b for a, b in zip(m, sd)], [a + b for a, b in zip(m, sd)], color=c, alpha=0.18, linewidth=0)
    ax.set_xlabel("forecast day (1 = day after the origin)")
    ax.set_ylabel("mean pinball (whole-event forecasts)")
    ax.set_xticks(days)
    ax.legend(loc="upper left", fontsize=9)
    ax.set_title("Validation pinball by forecast day", loc="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_calibration(summary: dict, path: Path, levels: list[float]) -> None:
    plt = _mpl()
    fig, ax = plt.subplots(figsize=(5.6, 5.2))
    ax.plot([0, 1], [0, 1], color=INK_SOFT, linewidth=1, linestyle=":", label="ideal (continuous targets)")
    best = summary["baselines"][summary["best_baseline"]]
    ax.plot(levels, best["below_rate"], label=f"baseline {summary['best_baseline']}", **_base_style(0, True))
    for i, (label, g) in enumerate(summary["groups"].items()):
        ax.plot(levels, g["rounded"]["below_rate"]["mean"], color=GROUP_COLORS[i % len(GROUP_COLORS)], marker=GROUP_MARKERS[i % len(GROUP_MARKERS)],
                markersize=4, linewidth=1.8, label=f"{label} (whole events)")
    ax.set_xlabel("quantile level of the forecast")
    ax.set_ylabel("share of targets at or below the forecast")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.legend(loc="lower right", fontsize=8)
    ax.set_title("Calibration on validation\n(whole-number counts with many zeros:\nthe curve starts above the diagonal)", loc="left", fontsize=9)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_learning_curves(groups: dict[str, list[dict]], summary: dict, path: Path) -> None:
    plt = _mpl()
    fig, ax = plt.subplots(figsize=(8, 4.4))
    best = summary["baselines"][summary["best_baseline"]]["mean_pinball"]
    ax.axhline(best, color=BASE_BEST, linestyle=(0, (4, 3)), linewidth=1.4, label=f"baseline {summary['best_baseline']}")
    for i, (label, runs) in enumerate(groups.items()):
        c, mk = GROUP_COLORS[i % len(GROUP_COLORS)], GROUP_MARKERS[i % len(GROUP_MARKERS)]
        for j, r in enumerate(runs):
            ep = [h["epoch"] for h in r["history"]]
            ax.plot(ep, [h["val_rounded"]["mean_pinball"] for h in r["history"]], color=c, marker=mk, markersize=4, linewidth=1.3, alpha=0.85,
                    label=label if j == 0 else None)
    ax.set_xlabel("epoch")
    ax.set_ylabel("validation mean pinball (whole events)")
    ax.legend(loc="upper right", fontsize=9)
    ax.set_title("Learning curves (one line per seed)", loc="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def write_all(groups: dict[str, list[dict]], summary: dict, out_dir: Path) -> list[Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    levels = next(iter(summary["baselines"].values()))["levels"]
    paths = [out_dir / n for n in ("tables.md", "summary.json", "fig_main_comparison.png", "fig_by_horizon.png", "fig_calibration.png", "fig_learning_curves.png")]
    paths[0].write_text(format_tables(summary), encoding="utf-8")
    paths[1].write_text(json.dumps(summary, indent=2), encoding="utf-8")
    fig_main_comparison(summary, paths[2])
    fig_by_horizon(summary, paths[3])
    fig_calibration(summary, paths[4], levels)
    fig_learning_curves(groups, summary, paths[5])
    return paths


# ---------------------------------------------------------------------------------------------
# checks
# ---------------------------------------------------------------------------------------------


def run_checks(groups: dict[str, list[dict]], base: dict, cfg: dict, paths: list[Path]) -> list[dict]:
    checks: list[dict] = []

    def add(name: str, ok: bool, detail: str) -> None:
        checks.append({"name": name, "ok": bool(ok), "detail": detail})

    runs = [r for g in groups.values() for r in g]
    sha = splits.definition_sha256(cfg)
    add("runs_found", len(runs) > 0 and all(len(g) > 0 for g in groups.values()), f"{len(runs)} runs in {len(groups)} groups: " + ", ".join(f"{k}={len(v)}" for k, v in groups.items()))
    add("same_split_definition", all(r["report"]["split_definition_sha256"] == sha for r in runs), "every run was trained under the current split definition")
    add("all_runs_scored_on_every_validation_origin", all(r["report"]["comparable_with_baselines"] for r in runs), "no thinned trials in the comparison")
    base_rows = next(iter(base["results"].values()))["n_rows"]
    add("same_article_days_as_baselines", all(r["report"]["validation_best"]["n_rows"] == base_rows == r["report"]["validation_best_rounded"]["n_rows"] for r in runs),
        f"{base_rows:,} article-days scored by every run and every baseline")
    add("seeds_distinct_within_group", all(len({r["seed"] for r in g}) == len(g) for g in groups.values()), "no seed is used twice in a group")
    seeds = [sorted(r["seed"] for r in g) for g in groups.values()]
    add("groups_share_seeds", all(s == seeds[0] for s in seeds), "seeds per group: " + "; ".join(f"{k}={sorted(r['seed'] for r in v)}" for k, v in groups.items()))
    add("text_flag_matches_group", all(len({r["use_text"] for r in g}) == 1 for g in groups.values()),
        "each group is all text or all no-text: " + ", ".join(f"{k}={'empty' if not v else ('text' if v[0]['use_text'] else 'no text')}" for k, v in groups.items()))
    add("history_agrees_with_report", all(next(h for h in r["history"] if h["epoch"] == r["report"]["best_epoch"])["val"]["mean_pinball"] == r["report"]["validation_best"]["mean_pinball"]
                                          and next(h for h in r["history"] if h["epoch"] == r["report"]["best_epoch"])["val_rounded"]["mean_pinball"] == r["report"]["validation_best_rounded"]["mean_pinball"]
                                          for r in runs), "each report's best-epoch scores equal the matching history entry")
    add("same_epoch_count", len({len(r["history"]) for r in runs}) == 1, f"epochs per run: {sorted({len(r['history']) for r in runs})}")
    add("files_written", all(p.is_file() and p.stat().st_size > 0 for p in paths) and all(p.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n" for p in paths if p.suffix == ".png"),
        f"{len(paths)} files in {paths[0].parent}")
    return checks


def format_checks(checks: list[dict]) -> list[str]:
    return [f"  [{'OK' if c['ok'] else 'FAIL'}] {c['name']}: {c['detail']}" for c in checks] + \
           ["", "RESULT: all checks passed" if all(c["ok"] for c in checks) else "RESULT: CHECKS FAILED"]


def parse_group(text: str) -> tuple[str, list[str]]:
    if "=" not in text:
        raise ReportError(f"--group must look like 'label=run1,run2', got {text!r}")
    label, runs = text.split("=", 1)
    names = [r.strip() for r in runs.split(",") if r.strip()]
    if not label.strip() or not names:
        raise ReportError(f"--group needs a label and at least one run, got {text!r}")
    return label.strip(), names


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Build the report tables and figures from saved runs. Exit 0 = ok, 1 = a check failed, 2 = could not run.")
    p.add_argument("--config", type=Path, default=splits.DEFAULT_DATA_CONFIG)
    p.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR)
    p.add_argument("--baselines-dir", type=Path, default=DEFAULT_BASELINES_DIR)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument("--group", action="append", help="'label=run1,run2,...' (repeat). Default: the nt_e4 / tx_e4 runs.")
    a = p.parse_args(argv)
    try:
        cfg = splits.settings(yaml.safe_load(a.config.read_text(encoding="utf-8")))
        groups_spec = dict(parse_group(g) for g in a.group) if a.group else DEFAULT_GROUPS
        base = load_baselines(a.baselines_dir / "baselines_validation.json", cfg)
        groups = load_groups(a.models_dir, groups_spec)
        summary = build_summary(groups, base)
        paths = write_all(groups, summary, a.out_dir)
        checks = run_checks(groups, base, cfg, paths)
        print(format_tables(summary))
        print("checks:")
        print("\n".join(format_checks(checks)))
        print("\nwritten:\n" + "\n".join(f"  {x}" for x in paths))
        return 0 if all(c["ok"] for c in checks) else 1
    except (ReportError, OSError, ValueError, KeyError, ImportError) as exc:
        print(f"could not run: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
