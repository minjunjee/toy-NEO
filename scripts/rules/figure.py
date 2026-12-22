#!/usr/bin/env python3
"""Figures and the summary table of the question "do new rules need fewer pairs as the known rules grow?" (docs/reports/
2026-12-22-fewer-pairs-design.md), from the fewshot.json and absorb_n*.json files under runs/rules.

  accuracy   one panel a kind of new rule: share of queries right from --n pairs against the number of known rules
  needed     one panel a kind of new rule: pairs needed for 90% (read off each seed's accuracy curve on a log scale of pairs) against the
             number of known rules; a run that never gets there is drawn on the "more than 100" line
Thin lines are seeds, thick lines their mean (geometric for pairs needed). The dashed line is the answerer that knows every part.

    python scripts/rules/figure.py --out docs/figures/2026-12-22-fewer-pairs
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

SURFACE, INK, SECONDARY, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
SERIES = [("split", "ladder", "where code + what code", "#2a78d6"), ("one_code", "ladder", "one code a rule", "#eb6834"), ("in_context", "in context", "reads the examples, no code", "#1baf7a")]
GROUPS = {"new pairing": "new pairing of known parts", "new what": "new what", "new where": "new where"}
NEVER = 200.0


def needed(curve: dict, goal: float = 90.0) -> float:
    """Pairs at which a {pairs: accuracy} curve first reaches the goal, between sizes on a log scale; NEVER when it does not."""
    points = sorted((int(n), a) for n, a in curve.items())
    if points[0][1] >= goal:
        return float(points[0][0])
    for (n0, a0), (n1, a1) in zip(points, points[1:]):
        if a1 >= goal:
            return float(np.exp(np.log(n0) + (goal - a0) / (a1 - a0) * (np.log(n1) - np.log(n0))))
    return NEVER


def collect(folder: Path):
    runs = defaultdict(dict)                                             # (kind, method) -> {(known rules, seed): {group: {pairs: accuracy}}}
    for f in sorted(folder.glob("*_r*_s*/fewshot.json")):
        d = json.loads(f.read_text())
        if not f.parent.name.startswith(d["kind"] + "_r"):               # runs with other settings carry another name
            continue
        for method, by_group in d["accuracy %"].items():
            runs[d["kind"], method][d["known rules"], d["seed"]] = by_group
    weights = defaultdict(dict)                                          # kind -> {(known rules, seed, pairs): {group: accuracy}}
    for f in sorted(folder.glob("*/absorb_n*.json")):
        d = json.loads(f.read_text())
        weights[d["kind"]][d["known rules"], d["seed"], d["n"]] = d["accuracy %"]
    return runs, weights


def frame(ax):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(axis="y", color=GRID, linewidth=0.8); ax.set_axisbelow(True); ax.tick_params(length=0)


def draw(runs, best, value, path: Path, title: str, ylabel: str, ceiling, needed_scale: bool):
    plt.rcParams.update({"font.size": 12.5, "font.family": "DejaVu Sans", "axes.edgecolor": AXIS, "axes.labelcolor": SECONDARY, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK})
    fig, axes = plt.subplots(3, 1, figsize=(6.6, 12.6), facecolor=SURFACE, sharex=True, gridspec_kw={"hspace": 0.26})
    for ax, (group, name) in zip(axes, GROUPS.items()):
        frame(ax)
        for kind, method, label, colour in SERIES:
            got = runs.get((kind, method), {})
            by_rules = defaultdict(list)
            for seed in sorted({s for _, s in got}):
                xs = sorted(r for r, s in got if s == seed)
                ys = [value(got[r, seed][group]) for r in xs]
                ax.plot(xs, ys, color=colour, linewidth=0.9, alpha=0.4)
                for r, y in zip(xs, ys):
                    by_rules[r].append(y)
            if by_rules:
                xs = sorted(by_rules)
                ys = [float(np.exp(np.mean(np.log(by_rules[r])))) if needed_scale else float(np.mean(by_rules[r])) for r in xs]
                ax.plot(xs, ys, color=colour, linewidth=2.2, marker="o", markersize=8, markeredgecolor=SURFACE, markeredgewidth=1.6, label=label)
        c = ceiling(best[group])
        ax.axhline(c, color=INK, linewidth=1.1, linestyle=(0, (4, 3)), label="knows every part")
        ax.set_xscale("log", base=2)
        ax.set_title(name, loc="left", fontsize=13, color=INK, pad=8)
        ax.set_ylabel(ylabel)
        if needed_scale:
            ax.set_yscale("log"); ax.set_ylim(1.4, 280)
            ax.set_yticks([2, 3, 5, 10, 30, 100, NEVER], ["2", "3", "5", "10", "30", "100", ">100"]); ax.minorticks_off()
        else:
            ax.set_ylim(0, 104)
    axes[-1].set_xticks([8, 32, 128, 512], ["8", "32", "128", "512"]); axes[-1].set_xlabel("rules known before")
    axes[0].legend(loc="lower left" if needed_scale else "center left", bbox_to_anchor=(0, 0) if needed_scale else (0, 0.66), frameon=False, fontsize=10.5, labelcolor=SECONDARY)
    fig.suptitle(title, x=0.125, y=0.935, ha="left", fontsize=14.5, color=INK)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180, facecolor=SURFACE, bbox_inches="tight"); plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=Path, default=Path("runs/rules"))
    parser.add_argument("--world", type=Path, default=Path("data/rules"))
    parser.add_argument("--n", type=int, default=3)
    parser.add_argument("--out", type=Path, required=True, help="path without ending")
    args = parser.parse_args()
    runs, weights = collect(args.runs)
    best = json.loads((args.world / "rules.json").read_text())["best possible"]
    draw(runs, best, lambda c: c[str(args.n)], args.out.with_name(args.out.name + "-accuracy.png"), f"New rules from {args.n} example pairs", "queries right (%)", lambda c: c[str(args.n)], False)
    draw(runs, best, needed, args.out.with_name(args.out.name + "-needed.png"), "Example pairs needed for 90%", "pairs", needed, True)
    table = {}
    for (kind, method), got in sorted(runs.items()):
        for r in sorted({r for r, _ in got}):
            seeds = sorted(s for q, s in got if q == r)
            table[f"{kind}, {method}, {r} known rules"] = {"seeds": len(seeds), **{g: {"accuracy % by pairs": {n: round(float(np.mean([got[r, s][g][n] for s in seeds])), 1) for n in got[r, seeds[0]][g]},
                                                                                       "pairs for 90%, a seed each": [round(needed(got[r, s][g]), 1) for s in seeds]} for g in GROUPS}}
    learned = {}
    for kind, got in sorted(weights.items()):
        for r, n in sorted({(r, n) for r, _, n in got}):
            seeds = sorted(s for q, s, m in got if (q, m) == (r, n))
            learned[f"{kind}, {r} known rules, {n} pairs"] = {"seeds": len(seeds), **{g: round(float(np.mean([got[r, s, n][g] for s in seeds])), 1) for g in GROUPS}}
    out = {"best possible %": best, "weights frozen": table, "weights learned": learned}
    args.out.with_name(args.out.name + ".json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
