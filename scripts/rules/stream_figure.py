#!/usr/bin/env python3
"""Figure and table of the streams (scripts/rules/stream.py): what a learner knows as it meets more rules from fewer pairs each.

Three panels against the number of rules met: the rules that came in with a stage, tried at its end; all rules met so far; and rules of
known parts in a pairing never met, from three pairs. A line is a schedule of pairs, with sleep between the stages, or the shrinking
schedule without any. Thin lines are seeds, thick ones their mean. The square is the same rules with the same pairs as the shrinking
schedule, all in one stage and one sleep; the diamond the same met and slept on four times over, the updates in all being equal. The dashed line is the model trained at once on as many rules with 2,048 to 32,768 pairs each.

    python scripts/rules/stream_figure.py --out docs/figures/2026-12-22-stream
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

ARMS = [("shrinking", True, "100, 30, 10, 3 pairs, with sleep", "#2a78d6"), ("flat", True, "15 pairs each stage, with sleep", "#eb6834"), ("three", True, "3 pairs each stage, with sleep", "#1baf7a"),
        ("shrinking", False, "100, 30, 10, 3 pairs, no sleep", MUTED)]
PANELS = [("new rules of the stage, at its end", lambda r: r["rules by the stage they came in %"][-1]), ("all rules met so far", lambda r: r["all rules met %"]),
          ("never met: known parts in a new pairing, 3 pairs", lambda r: r["test rules %"]["ladder"]["new pairing"]["3"])]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=Path, default=Path("runs/rules"))
    parser.add_argument("--out", type=Path, required=True, help="path without ending")
    args = parser.parse_args()
    got, at_once = defaultdict(dict), {1: {}, 4: {}}
    for f in sorted(args.runs.glob("stream_*/stream.json")):
        d = json.loads(f.read_text())
        if d.get("at once"):
            at_once[d.get("rounds", 1)][d["seed"]] = d["rows"]
        else:
            got[d["schedule"] + (" in views" if d.get("views") else ""), d["sleep"]][d["seed"]] = d["rows"]
    seeds, joint = {s for runs in got.values() for s in runs}, defaultdict(list)
    for f in args.runs.glob("split_r*_s*/fewshot.json"):
        d = json.loads(f.read_text())
        if d["seed"] in seeds:                                                       # the same seeds as the streams: the start is the same model
            joint[d["known rules"]].append(d["accuracy %"]["ladder"]["new pairing"]["3"])
    plt.rcParams.update({"font.size": 12.5, "font.family": "DejaVu Sans", "axes.edgecolor": AXIS, "axes.labelcolor": SECONDARY, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK})
    fig, axes = plt.subplots(3, 1, figsize=(6.6, 12.6), facecolor=SURFACE, sharex=True, gridspec_kw={"hspace": 0.26})
    for p, (ax, (name, value)) in enumerate(zip(axes, PANELS)):
        frame(ax)
        for schedule, sleep, label, colour in ARMS:
            by_rules = defaultdict(list)
            for rows in got[schedule, sleep].values():
                xs, ys = [r["rules met"] for r in rows if r["stage"] or p == 2], [value(r) for r in rows if r["stage"] or p == 2]
                if len(got[schedule, sleep]) > 1:
                    ax.plot(xs, ys, color=colour, linewidth=0.9, alpha=0.4)
                for x, y in zip(xs, ys):
                    by_rules[x].append(y)
            if by_rules:
                xs = sorted(by_rules)
                ax.plot(xs, [np.mean(by_rules[x]) for x in xs], color=colour, linewidth=2.2, marker="o", markersize=8, markeredgecolor=SURFACE, markeredgewidth=1.6, label=label)
        for rounds, marker, name_ in ((1, "s", "the same pairs all at once, one long sleep"), (4, "D", "all at once, met and slept on four times")):
            last = [rows[rounds] for rows in at_once[rounds].values() if len(rows) > rounds]
            if last:
                ax.plot([last[0]["rules met"]], [np.mean([value(r) for r in last])], color=ARMS[0][3], marker=marker, markersize=8, markerfacecolor=SURFACE, markeredgewidth=2, linestyle="none", label=name_)
        if p == 2 and joint:
            xs = sorted(r for r in joint if r >= 32)
            ax.plot(xs, [np.mean(joint[r]) for r in xs], color=INK, linewidth=1.1, linestyle=(0, (4, 3)), label="trained at once, thousands of pairs a rule")
            ax.legend(handles=[ax.get_lines()[-1]], loc="upper left", frameon=False, fontsize=10.5, labelcolor=SECONDARY)
        ax.set_xscale("log", base=2); ax.set_ylim(0, 104); ax.set_ylabel("queries right (%)")
        ax.set_title(name, loc="left", fontsize=13, color=INK, pad=8)
    axes[-1].set_xticks([32, 64, 128, 256, 512], ["32", "64", "128", "256", "512"]); axes[-1].set_xlabel("rules met")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.11, 1.0), frameon=False, fontsize=10.5, labelcolor=SECONDARY, title="pairs a new rule comes with", title_fontsize=10.5, alignment="left")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out.with_name(args.out.name + ".png"), dpi=180, facecolor=SURFACE, bbox_inches="tight")
    table = {}
    for runs, sleep, label in [(got[schedule, sleep], sleep, label) for schedule, sleep, label, _ in ARMS] + [(got[schedule + " in views", sleep], sleep, label + ", known codes in other views") for schedule, sleep, label in (("shrinking", True, "100, 30, 10, 3 pairs, with sleep"), ("flat", True, "15 pairs each stage, with sleep"), ("three", True, "3 pairs each stage, with sleep"), ("three", False, "3 pairs each stage, no sleep"))] + [(at_once[1], True, "100, 30, 10, 3 pairs all at once, one long sleep"), (at_once[4], True, "100, 30, 10, 3 pairs all at once, four rounds")]:
        for i in range(1, max((len(r) for r in runs.values()), default=0)):
            rows = [r[i] for r in runs.values() if len(r) > i]
            mean = lambda f: [round(float(np.mean([f(r) for r in rows])), 1), [round(f(r), 1) for r in rows]]  # noqa: E731
            table[f"{label}, {rows[0]['rules met']} met" + (f", round {i}" if "rounds" in label else "")] = {
                "seeds": len(rows), "pairs a new rule": rows[0]["pairs a new rule"], "new rules by known codes alone": mean(lambda r: r["new rules by known codes alone %"]), "new rules after waking": mean(lambda r: r["new rules after waking %"]),
                **({"new rules after the sleep": mean(lambda r: r["new rules after the sleep %"]), "the last 256 rules": mean(lambda r: r["rules by the stage they came in %"][-1]), "sleeps kept": sum(r["sleep kept"] for r in rows)} if sleep else {}), "all rules met": mean(lambda r: r["all rules met %"]),
                **{f"never met, {g}, 3 pairs": mean(lambda r, g=g: r["test rules %"]["ladder"][g]["3"]) for g in ("new pairing", "new what", "new where")}}
    args.out.with_name(args.out.name + ".json").write_text(json.dumps(table, indent=1))
    for k, v in table.items():
        print(k, {a: (b[0] if isinstance(b, list) else b) for a, b in v.items()})


if __name__ == "__main__":
    main()
