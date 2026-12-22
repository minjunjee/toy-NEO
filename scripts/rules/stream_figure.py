#!/usr/bin/env python3
"""Figure and table of the streams (scripts/rules/stream.py): what a learner knows as it meets more rules.

`ARMS` names every version by its folder under runs/rules, one folder a seed. The figure shows four of them against the number of rules
met: the rules that came in with a stage, tried at its end, and all rules met so far. Thin lines are seeds, thick ones their mean. The table
holds every version whose stream is finished, with all seeds.

    python scripts/rules/stream_figure.py --out docs/figures/2026-12-23-stream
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

from figure import AXIS, INK, MUTED, SECONDARY, SURFACE, frame  # noqa: E402

ARMS = {"3 pairs a rule, sleep": "nodreams_three", "3 pairs a rule, other views": "stream_three_awake_views", "3 pairs a rule, other views and sleep": "nodreams_three_views",
        "100, 30, 10, 3 pairs, no sleep": "stream_shrinking_awake", "100, 30, 10, 3 pairs, sleep": "nodreams_shrinking", "100, 30, 10, 3 pairs, other views": "stream_shrinking_awake_views", "100, 30, 10, 3 pairs, other views and sleep": "nodreams_shrinking_views",
        "3 pairs a rule, no sleep": "stream_three_awake", "15 pairs a rule, sleep": "nodreams_flat", "15 pairs a rule, other views": "stream_flat_awake_views", "15 pairs a rule, other views and sleep": "nodreams_flat_views",
        "100, 30, 10, 3 pairs, sleep, all at once in four rounds": "nodreams_at_once4_shrinking",
        "own pairs added: 3 pairs a rule, sleep": "stream_three_sleep", "own pairs added: 3 pairs a rule, other views and sleep": "stream_three_sleep_views", "own pairs added: 100, 30, 10, 3 pairs, sleep": "stream_shrinking_sleep",
        "own pairs added: 100, 30, 10, 3 pairs, other views and sleep": "stream_shrinking_sleep_views", "own pairs added: 15 pairs a rule, sleep": "stream_flat_sleep", "own pairs added: 15 pairs a rule, other views and sleep": "stream_flat_sleep_views",
        "own pairs added: 100, 30, 10, 3 pairs, all at once, one sleep": "stream_shrinking_at_once", "own pairs added: 100, 30, 10, 3 pairs, all at once in four rounds": "stream_shrinking_at_once4",
        "from 32,768 pairs, 39,936 in all, other views and sleep": "grown39936", "from 8,192 pairs, 15,360 in all, other views and sleep": "grown15360",
        "78 pairs a rule from the first on, 39,936 in all, other views and sleep": "evenly39936", "30 pairs a rule from the first on, 15,360 in all, other views and sleep": "evenly15360"}
SHOWN = [("100, 30, 10, 3 pairs, other views and sleep", "#104281"), ("3 pairs a rule, other views and sleep", "#2a78d6"), ("3 pairs a rule, other views", "#1baf7a"), ("3 pairs a rule, sleep", "#eb6834")]
PANELS = [("new rules, at the end of the stage they came in", lambda r: r["rules by the stage they came in %"][-1]), ("all rules met so far", lambda r: r["all rules met %"])]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=Path, default=Path("runs/rules"))
    parser.add_argument("--out", type=Path, required=True, help="path without ending")
    args = parser.parse_args()
    got = defaultdict(dict)
    for name, stem in ARMS.items():
        for f in sorted(args.runs.glob(f"{stem}_s[0-9]/stream.json")):
            d = json.loads(f.read_text())
            if len(d["rows"]) == (d.get("rounds", 1) if d.get("at once") else len(d["pairs a new rule"])) + 1:      # finished
                got[name][d["seed"]] = d["rows"][1:]
    plt.rcParams.update({"font.size": 12.5, "font.family": "DejaVu Sans", "axes.edgecolor": AXIS, "axes.labelcolor": SECONDARY, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK})
    fig, axes = plt.subplots(2, 1, figsize=(6.6, 9.2), facecolor=SURFACE, sharex=True, gridspec_kw={"hspace": 0.2})
    for ax, (title, value) in zip(axes, PANELS):
        frame(ax)
        for name, colour in SHOWN:
            by_rules = defaultdict(list)
            for rows in got[name].values():
                xs, ys = [r["rules met"] for r in rows], [value(r) for r in rows]
                ax.plot(xs, ys, color=colour, linewidth=0.9, alpha=0.35)
                for x, y in zip(xs, ys):
                    by_rules[x].append(y)
            xs = sorted(by_rules)
            ax.plot(xs, [np.mean(by_rules[x]) for x in xs], color=colour, linewidth=2.2, marker="o", markersize=8, markeredgecolor=SURFACE, markeredgewidth=1.6, label=name)
        ax.set_xscale("log", base=2); ax.set_ylim(0, 104); ax.set_ylabel("queries right (%)"); ax.set_title(title, loc="left", fontsize=13, color=INK, pad=8)
    axes[1].set_xticks([64, 128, 256, 512], ["64", "128", "256", "512"]); axes[1].minorticks_off(); axes[1].set_xlabel("rules met, 32 of them before the stream")
    axes[0].legend(loc="lower left", frameon=False, fontsize=10.5, labelcolor=SECONDARY)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out.with_name(args.out.name + ".png"), dpi=180, facecolor=SURFACE, bbox_inches="tight")
    table = {}
    for name, runs in got.items():
        seeds = sorted(runs)
        each = lambda f: {"mean": round(float(np.mean([f(runs[s]) for s in seeds])), 1), "seeds": [round(f(runs[s]), 1) for s in seeds]}  # noqa: B023,E731
        table[name] = {"all 512 rules": each(lambda r: r[-1]["all rules met %"]), "the last 256 rules": each(lambda r: r[-1]["rules by the stage they came in %"][-1]),
                       "new rules at the end of each stage": [each(lambda r, i=i: r[i]["rules by the stage they came in %"][-1]) for i in range(len(runs[seeds[0]]))],
                       **{f"never met, {g}, 3 pairs": each(lambda r, g=g: r[-1]["test rules %"]["ladder"][g]["3"]) for g in ("new pairing", "new what", "new where")}}
    args.out.with_name(args.out.name + ".json").write_text(json.dumps(table, indent=1))
    for k, v in table.items():
        print(f"{k:70s} all {v['all 512 rules']}  last 256 {v['the last 256 rules']}")


if __name__ == "__main__":
    main()
