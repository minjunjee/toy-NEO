#!/usr/bin/env python3
"""One wide figure of the single-rule world for a poster or a handout, from the results under runs/rules.

  left    62 rules no learner was trained on, three example pairs each, weights frozen, against the number of rules known before
  middle  a stream from 32 to 512 rules with three pairs a rule: the rules that came in with a stage, at its end
  right   which new rules are learned from how many pairs, the nearest to what is known at the bottom, for 0, 32 and 512 known rules
          (all weights trained on the pairs beside a replay of the known rules)

    python scripts/rules/panel_figure.py --out docs/figures/2026-12-23-panel
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

import world  # noqa: E402
from figure import AXIS, INK, MUTED, SECONDARY, SURFACE, frame  # noqa: E402

LEARNERS = [("codes, tried in other views", "split", "views", "ladder with views", "#2a78d6"), ("codes", "split", "fewshot", "ladder", "#86b6ef"),
            ("no code, trained in random views", "viewed_in_context", "fewshot", "in context", "#1baf7a"), ("no code, reads the examples", "in_context", "fewshot", "in context", "#a3dcc4")]
STREAMS = [("both", "nodreams_three_views", "#2a78d6"), ("other views", "stream_three_awake_views", "#1baf7a"), ("sleep", "nodreams_three", "#eb6834")]
KINDS = ["new pairing of\nknown parts", "new move or stretch", "new colour", "new where", "new computation"]
RAMP = LinearSegmentedColormap.from_list("blue", ["#f3f7fc", "#cde2fb", "#86b6ef", "#3987e5", "#184f95"])


def kind_of(kind: str, what: str) -> int:
    if kind == "new pairing":
        return 0
    if kind == "new where":
        return 3
    return 1 if what.startswith(("move", "extend")) else 2 if what.startswith(("recolour", "outline")) else 4


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=Path, default=Path("runs/rules"))
    parser.add_argument("--world", type=Path, default=Path("data/rules"))
    parser.add_argument("--out", type=Path, required=True, help="path without ending")
    args = parser.parse_args()
    read = lambda p: json.loads(p.read_text()) if p.exists() else None  # noqa: E731
    plt.rcParams.update({"font.size": 15, "font.family": "DejaVu Sans", "axes.edgecolor": AXIS, "axes.labelcolor": SECONDARY, "xtick.color": SECONDARY, "ytick.color": SECONDARY, "text.color": INK})
    fig = plt.figure(figsize=(21, 6.4), facecolor=SURFACE)
    outer = fig.add_gridspec(1, 4, width_ratios=[1, 1, 0.3, 1.55], wspace=0.17)
    numbers = {}

    ax = fig.add_subplot(outer[0]); frame(ax)
    for label, folder, name, method, colour in LEARNERS:
        rows = {r: [np.mean(d["per rule %"][method]["3"]) for s in range(3) if (d := read(args.runs / f"{folder}_r{r}_s{s}" / f"{name}.json"))] for r in (8, 32, 128, 512)}
        xs = [r for r in rows if rows[r]]
        ax.plot(xs, [np.mean(rows[r]) for r in xs], color=colour, linewidth=3, marker="o", markersize=10, markeredgecolor=SURFACE, markeredgewidth=1.8, label=label)
        numbers[label] = {r: [round(float(v), 1) for v in rows[r]] for r in xs}
    ax.set_xscale("log", base=2); ax.set_xticks([8, 32, 128, 512], ["8", "32", "128", "512"]); ax.minorticks_off(); ax.set_ylim(0, 132); ax.set_yticks(range(0, 101, 20))
    ax.set_xlabel("rules known before"); ax.set_ylabel("answers right (%)"); ax.set_title("A new rule from three examples", loc="left", fontsize=18, pad=12)
    ax.legend(loc="upper left", frameon=False, fontsize=12.5, labelcolor=SECONDARY)

    ax = fig.add_subplot(outer[1]); frame(ax)
    for label, stem, colour in STREAMS:
        runs = [d["rows"][1:] for s in range(3) if (d := read(args.runs / f"{stem}_s{s}" / "stream.json"))]
        ys = np.array([[r["rules by the stage they came in %"][-1] for r in rows] for rows in runs])
        ax.plot([64, 128, 256, 512], ys.mean(0), color=colour, linewidth=3, marker="o", markersize=10, markeredgecolor=SURFACE, markeredgewidth=1.8, label=label)
        numbers[f"stream, {label}"] = np.round(ys, 1).tolist()
    ax.set_xscale("log", base=2); ax.set_xticks([64, 128, 256, 512], ["64", "128", "256", "512"]); ax.minorticks_off(); ax.set_ylim(0, 132); ax.set_yticks(range(0, 101, 20))
    ax.set_xlabel("rules met so far"); ax.set_title("Meeting rules, three examples each", loc="left", fontsize=18, pad=12)
    ax.legend(loc="upper left", frameon=False, fontsize=12.5, labelcolor=SECONDARY, title="new rules after each stage, with", title_fontsize=12.5, alignment="left")

    info = json.loads((args.world / "rules.json").read_text())
    kinds = np.array([kind_of(k, world.WHAT[r[1]]) for k, rules in info["tests"].items() for r in rules])
    inner, sizes = outer[3].subgridspec(1, 3, wspace=0.08), (3, 10, 30, 100)
    for i, (known, folder) in enumerate(((0, "scratch_split_s{}"), (32, "split_r32_s{}"), (512, "split_r512_s{}"))):
        ax = fig.add_subplot(inner[i])
        cells = np.full((5, 4), np.nan)
        for c, n in enumerate(sizes):
            got = [d["per rule %"] for s in range(3) if (d := read(args.runs / folder.format(s) / f"absorb_n{n}.json"))]
            for k in range(5):
                cells[k, c] = np.mean([np.array(g)[kinds == k].mean() for g in got])
        ax.imshow(cells, origin="lower", cmap=RAMP, vmin=0, vmax=100, aspect="auto")
        for k in range(5):
            for c in range(4):
                ax.text(c, k, f"{cells[k, c]:.0f}", ha="center", va="center", fontsize=14.5, color="#ffffff" if cells[k, c] > 62 else INK)
        ax.set_xticks(range(4), [str(n) for n in sizes]); ax.set_yticks(range(5), KINDS if i == 0 else [""] * 5); ax.tick_params(length=0)
        for side in ax.spines.values():
            side.set_visible(False)
        ax.set_xticks(np.arange(-0.5, 4), minor=True); ax.set_yticks(np.arange(-0.5, 5), minor=True); ax.grid(which="minor", color=SURFACE, linewidth=3); ax.tick_params(which="minor", length=0)
        ax.set_title(f"{known} known", fontsize=14.5, color=SECONDARY, pad=8)
        ax.set_xlabel("examples a rule" if i == 1 else "")
        numbers[f"map, {known} known"] = np.round(cells, 1).tolist()
        if i == 0:
            ax.annotate("What can be learned from how little (answers right, %)", (0, 1), xytext=(-150, 38), xycoords="axes fraction", textcoords="offset points", fontsize=18, annotation_clip=False)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for ending in ("png", "pdf"):
        fig.savefig(args.out.with_name(f"{args.out.name}.{ending}"), dpi=170, facecolor=SURFACE, bbox_inches="tight")
    args.out.with_name(args.out.name + ".json").write_text(json.dumps(numbers, indent=1))
    print(json.dumps(numbers))


if __name__ == "__main__":
    main()
