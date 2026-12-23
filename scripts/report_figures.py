#!/usr/bin/env python3
"""Figures of the report that gathers every result (docs/reports/2026-12-23-all-results.html). Every panel is a file of its own, the width of a phone,
so that the page can stack them there and set them side by side on paper.

New results are read from the files the runs wrote. Older ones are typed in with the place they come from, since their runs are described
in the logs and not in one format. Labels are English, captions stand in the report.

    python scripts/report_figures.py --out docs/figures/report
"""
from __future__ import annotations

import argparse
import glob
import json
import re
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

INK, SECONDARY, MUTED, GRID, AXIS = "#14181d", "#4a525b", "#8a929b", "#e4e7ea", "#b9c0c7"
BLUE, LIGHT, GREEN, ORANGE, GREY = "#2a78d6", "#86b6ef", "#1baf7a", "#eb6834", "#a7afb8"
RAMP = LinearSegmentedColormap.from_list("blue", ["#f3f7fc", "#cde2fb", "#86b6ef", "#3987e5", "#184f95"])


def panel(title, width=3.65, height=2.7, grid="y"):
    fig, ax = plt.subplots(figsize=(width, height))
    ax.set_facecolor("white")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=SECONDARY, length=0, labelsize=8.6)
    ax.grid(axis=grid, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    if title:
        ax.set_title(title, loc="left", fontsize=9.6, color=INK, pad=8, fontweight="bold", x=-0.02)
    return fig, ax


def line(ax, x, y, colour, label, seeds=None):
    for s in seeds if seeds is not None else ():
        ax.plot(x[: len(s)], s, color=colour, linewidth=0.7, alpha=0.3)
    ax.plot(x, y, color=colour, linewidth=2, marker="o", markersize=5.5, markeredgecolor="white", markeredgewidth=1.1, label=label)


def words(ax, x="", y=""):
    ax.set_xlabel(x, fontsize=8.8, color=SECONDARY); ax.set_ylabel(y, fontsize=8.8, color=SECONDARY)


def doubling(ax, values):
    ax.set_xscale("log", base=2); ax.set_xticks(values, [str(v) for v in values]); ax.minorticks_off()


def legend(ax, **more):
    ax.legend(**{"frameon": False, "fontsize": 7.9, "labelcolor": SECONDARY, "handlelength": 1.5, "labelspacing": 0.35, "borderaxespad": 0.2, **more})


def scores():
    """Every score on ARC-AGI-1 evaluation tasks, two attempts: (label, %, colour, tasks and seeds)."""
    rows = [("Operations as codes, program searched", 5.2, BLUE, "210 tasks"), ("A codebook code a step, 16x16 model", 34.3, BLUE, "210 tasks"), ("One code a task, 30x30 model", 42.8, BLUE, "400 tasks"),
            ("One code a task, vote of 24 models", 49.1, BLUE, "400 tasks"), ("One vector a pair, light setting", 61.4, LIGHT, "2 seeds"), ("Public network, light setting", 66.4, GREY, "2 seeds"),
            ("One vector a pair, best setting", 73.3, LIGHT, "1 seed"), ("Public network, best setting", 80.5, GREY, "6 seeds"), ("Public network, vote of 6 models", 82.5, GREY, "400 tasks")]
    fig, ax = panel("", 3.75, 4.5, "x")
    for i, (label, value, colour, note) in enumerate(rows[::-1]):
        ax.barh(i, value, color=colour, height=0.36)
        ax.text(0, i + 0.27, label, va="bottom", fontsize=8.4, color=INK)
        ax.text(value + 1.5, i, f"{value:g}%", va="center", fontsize=8.6, color=INK, fontweight="bold")
        ax.text(100, i + 0.27, note, va="bottom", ha="right", fontsize=7.4, color=MUTED)
    ax.set_yticks([]); ax.spines["left"].set_visible(False); ax.set_xlim(0, 100); ax.set_ylim(-0.5, len(rows) - 0.25); ax.set_xticks(range(0, 101, 20)); words(ax, "evaluation tasks solved with two attempts (%)")
    from matplotlib.patches import Patch
    legend(ax, handles=[Patch(color=BLUE, label="our models"), Patch(color=LIGHT, label="public network with NEO's flow, no codebook"), Patch(color=GREY, label="public network as it is")], loc="upper left", bbox_to_anchor=(-0.01, -0.115))
    return [fig]


def vectors():
    """docs/reports/2026-12-21-arc-agi-1-base.md, entries of 22 December 15:13 to 23 December 01:58."""
    score, there = [62.38, 61.12, 64.25, 64.00, 66.12, 68.25], [73.25, 73.75, 74.50, 77.75, 78.88, 79.38]
    second = {0: (60.50, 70.62), 3: (60.50, 75.25), 5: (64.62, 77.25)}
    fig, ax = panel("", 3.75, 2.9)
    line(ax, range(6), there, GREEN, "answer among the candidates"); line(ax, range(6), score, BLUE, "solved with two attempts")
    for i, (a, b) in second.items():
        for v, c in ((a, BLUE), (b, GREEN)):
            ax.plot(i, v, "o", markersize=5, markerfacecolor="white", markeredgecolor=c)
    ax.set_xticks(range(6), ["1", "4", "16", "64", "all", "as\npublished"]); ax.set_ylim(55, 90); words(ax, "vectors a demonstration pair passes on", "evaluation tasks (%)"); legend(ax, loc="upper left")
    return [fig]


def few_pairs(data):
    known, met = [8, 32, 128, 512], [64, 128, 256, 512]
    one, a = panel("Never-met rules, three pairs each", height=3.0)
    for key, colour in (("codes, tried in other views", BLUE), ("codes", LIGHT), ("no code, trained in random views", GREEN), ("no code, reads the examples", "#8fd3b9")):
        line(a, known, [np.mean(data[key][str(k)]) for k in known], colour, key)
    doubling(a, known); a.set_ylim(0, 146); a.set_yticks(range(0, 101, 20)); words(a, "rules known before", "queries right (%)"); legend(a, loc="upper left")
    two, b = panel("Rules new to each stage, three pairs each", height=3.0)
    for key, label, colour in (("stream, both", "other views and sleep", BLUE), ("stream, other views", "other views", GREEN), ("stream, sleep", "sleep", ORANGE)):
        rows = np.array(data[key]); line(b, met, rows.mean(0), colour, label, rows)
    doubling(b, met); b.set_ylim(0, 146); b.set_yticks(range(0, 101, 20)); words(b, "rules met so far", "queries right (%)"); legend(b, loc="upper left")
    return [one, two]


def reach(data):
    """All weights learned on the pairs of the new rules beside a replay of the known ones."""
    names = ["new pairing", "new move", "new colour", "new where", "new what"]
    figs = []
    for k in (0, 32, 512):
        fig, ax = plt.subplots(figsize=(2.75, 2.15))
        cells = np.array(data[f"map, {k} known"])[::-1]
        ax.imshow(cells, cmap=RAMP, vmin=0, vmax=100, aspect="auto")
        for i in range(5):
            for j in range(4):
                ax.text(j, i, f"{cells[i, j]:.0f}", ha="center", va="center", fontsize=9, color="white" if cells[i, j] > 60 else INK)
        ax.set_xticks(range(4), ["3", "10", "30", "100"], fontsize=8.6, color=SECONDARY); ax.set_yticks(range(5), names[::-1], fontsize=8.2, color=SECONDARY); ax.tick_params(length=0)
        ax.set_xticks(np.arange(-.5, 4), minor=True); ax.set_yticks(np.arange(-.5, 5), minor=True); ax.grid(which="minor", color="white", linewidth=2); ax.tick_params(which="minor", length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(f"{k} rules known", fontsize=9.6, color=INK, loc="left", fontweight="bold"); ax.set_xlabel("pairs of the new rule", fontsize=8.8, color=SECONDARY)
        figs.append(fig)
    return figs


def depth(folder: Path):
    got = defaultdict(dict)
    for f in sorted(glob.glob(str(folder / "*_share*_s?.json"))):
        learner, share, seed = re.match(r".*/(\w+)_share(\d+)_s(\d)\.json", f).groups()
        got[int(share), learner][int(seed)] = json.loads(Path(f).read_text())

    def right(share, learner, k):
        key = "right after the sleep" if learner == "direct" else "right"
        return [100 * np.mean([r[key] for r in d["rows"] if r["group"] == str(k)]) for d in got[share, learner].values()]
    looks = (("note", "keeps solved programs", BLUE), ("fold", "sleeps them into one code", GREEN), ("more", "keeps nothing, searches more", ORANGE), ("forget", "keeps nothing", GREY), ("direct", "sleeps on the three pairs", "#7a6fd0"))
    one, a = panel("Every deeper rule holds one met before", height=3.0)
    two, b = panel("Rules of four steps", height=3.0)
    table = {}
    for learner, label, colour in looks:
        y = [np.mean(right(100, learner, k)) for k in (2, 3, 4)]
        line(a, [2, 3, 4], y, colour, label)
        shares = [s for s in (0, 25, 50, 100) if got.get((s, learner))]
        z = [np.mean(right(s, learner, 4)) for s in shares]
        line(b, shares, z, colour, label)
        table[learner] = {"100": [round(float(v), 1) for v in y], "four steps": {s: round(float(v), 1) for s, v in zip(shares, z)}, "seeds": {s: len(got[s, learner]) for s in shares}}
    a.set_xticks([2, 3, 4]); a.set_ylim(-3, 106); words(a, "steps of the rule", "queries right (%)")
    b.set_xticks([0, 25, 50, 100]); b.set_ylim(-3, 106); words(b, "deeper rules that hold one met before (%)", "queries right (%)"); legend(b, loc="upper left")
    return [one, two], table


def programs(growth):
    rows = [r for r in growth["table"] if r["a piece is in at least"] == (2 if r["known tasks"] else 1)]
    x = [r["known tasks"] for r in rows]
    one, a = panel("Known programs shorten new ones")
    line(a, x, [r["steps, mean"] for r in rows], BLUE, ""); a.set_ylim(0, 31); words(a, "ARC training tasks known", "steps of a new task's program, mean")
    two, b = panel("New tasks within reach")
    line(b, x, [r["at most 10 steps %"] for r in rows], BLUE, "at most 10 steps"); line(b, x, [r["at most 3 steps %"] for r in rows], GREEN, "at most 3 steps")
    b.set_ylim(0, 72); words(b, "ARC training tasks known", "new tasks (%)"); legend(b, loc="upper left")
    return [one, two]


def small_world():
    """docs/reports/2026-11-23-em and 2026-11-27-memory. With 64 kinds the usage price was never run to its end; 69.2 is without it."""
    one, a = panel("Four orientation rules, codes come apart", height=2.95)
    bars = [("one\npair", 17.1, GREY), ("two\npairs", 34.6, GREY), ("hard\nEM", 64.4, LIGHT), ("usage\nprice", 78.8, BLUE), ("52\nkinds", 98.5, BLUE), ("64 kinds,\nno price", 69.2, LIGHT)]
    for i, (n, v, c) in enumerate(bars):
        a.bar(i, v, color=c, width=0.64); a.text(i, v + 2, f"{v:g}", ha="center", fontsize=8.4, color=INK)
    a.axvline(3.5, color=AXIS, linewidth=0.8, linestyle=(0, (3, 3))); a.text(1.5, 107, "24 kinds of transformation", ha="center", fontsize=7.8, color=MUTED)
    a.set_xticks(range(6), [n for n, *_ in bars], fontsize=7.6); a.set_ylim(0, 116); a.set_yticks(range(0, 101, 20)); words(a, "", "new inputs right (%)")
    two, b = panel("Four rounds of memory and sleep", height=2.95)
    line(b, range(4), [50.5, 82.4, 83.0, 85.0], BLUE, "28 new kinds"); line(b, range(4), [24.1, 57.3, 60.2, 65.8], ORANGE, "9 a new code alone cannot learn")
    b.set_xticks(range(4), ["awake", "sleep 1", "sleep 2", "sleep 3"]); b.set_ylim(0, 116); b.set_yticks(range(0, 101, 20)); words(b, "", "tasks solved (%)"); legend(b, loc="upper left")
    return [one, two]


def stacking():
    """Older report, Figures 4 and 5, Tables 5 and 6."""
    one, a = panel("Four families of rules, 10x10 grids", height=2.95)
    x = [20, 50, 200, 2000]
    line(a, x, [33.8, 83.4, 96.3, 97.7], BLUE, "codes chosen anew, masks kept"); line(a, x, [6.0, 13.7, 57.2, 94.6], GREY, "DER++")
    a.set_xscale("log"); a.set_xticks(x, [str(v) for v in x]); a.minorticks_off(); a.set_ylim(0, 128); a.set_yticks(range(0, 101, 20)); words(a, "stored groups a rule", "right after four stages (%)"); legend(a, loc="upper left")
    two, b = panel("16 real ARC tasks, 100 stored pairs each", height=2.95, grid="x")
    rows = [("all at once", 95.2, GREEN), ("ours, memory\nturned and flipped", 84.0, BLUE), ("ours", 74.9, BLUE), ("codes chosen\nanew only", 69.4, LIGHT), ("DER++, masks kept", 57.6, GREY), ("DER++", 54.0, GREY), ("no memory", 23.7, GREY)]
    for i, (n, v, c) in enumerate(rows[::-1]):
        b.barh(i, v, color=c, height=0.62); b.text(v + 1.5, i, f"{v:g}", va="center", fontsize=8.4, color=INK)
    b.set_yticks(range(len(rows)), [r[0] for r in rows[::-1]], fontsize=7.9); b.set_xlim(0, 114); b.set_xticks(range(0, 101, 20)); words(b, "unseen pairs right after four stages (%)")
    return [one, two]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "svg.fonttype": "path", "svg.hashsalt": "report", "text.color": INK})
    read = lambda p: json.loads(Path(p).read_text())  # noqa: E731
    data = read("docs/figures/2026-12-23-panel.json")
    deep, table = depth(Path("runs/steps"))
    for name, figs in {"scores": scores(), "vectors": vectors(), "few-pairs": few_pairs(data), "reach": reach(data), "depth": deep, "programs": programs(read("docs/reports/2026-12-23-program-growth.json")),
                       "small-world": small_world(), "stacking": stacking()}.items():
        for i, fig in enumerate(figs, 1):
            fig.savefig(args.out / f"{name}-{i}.svg", bbox_inches="tight", pad_inches=0.04, metadata={"Date": None}, facecolor="white")
            plt.close(fig)
    (args.out / "depth.json").write_text(json.dumps(table, indent=1))
    print(json.dumps(table))


if __name__ == "__main__":
    main()
