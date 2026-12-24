#!/usr/bin/env python3
"""Per-task sleep results voted together, as a figure: accuracy as results are added, and accuracy by grid size.

Members are given in the order they are added, each as label=file (parts joined by +). Votes are shares of a member's
views, so a member that answers with more views has no louder voice.

    python scripts/arc/members_figure.py "first run 25k=runs/a/x.json+runs/a/y.json" "map=runs/b/z.json" --tasks data/arc/arc_evaluation_30.npz --out docs/reports/2026-11-28-arc/members.png
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def load(item: str) -> tuple[dict, int]:
    tasks, views = {}, 64
    for part in item.split("+"):
        result = json.loads(Path(part).read_text())
        views = result["votes"] * (result.get("copies", 1) if result.get("moved") else 1)
        tasks.update({task["index"]: task for task in result["per_task"]})
    return tasks, views


def voted(members: list[tuple[dict, int]], shared: list[int]) -> tuple[np.ndarray, np.ndarray]:
    """Per task, the share of tests solved by the most voted grid and by either of the two most voted."""

    one, two = [], []
    for index in shared:
        solved1, solved2 = [], []
        for test in range(len(members[0][0][index]["ballots"])):
            box: Counter = Counter()
            right = set()
            for tasks, views in members:
                for digest, count, is_answer in tasks[index]["ballots"][test]:
                    box[digest] += count / views
                    if is_answer:
                        right.add(digest)
            top = [digest for digest, _ in box.most_common(2)]
            solved1.append(bool(top) and top[0] in right)
            solved2.append(any(digest in right for digest in top))
        one.append(np.mean(solved1))
        two.append(np.mean(solved2))
    return np.array(one), np.array(two)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("members", nargs="+", help="label=file[+file...], in the order they are added")
    parser.add_argument("--tasks", type=Path, required=True, help="the evaluation task file, for the grid sizes")
    parser.add_argument("--reference", type=float, default=44.6)
    parser.add_argument("--reference-name", default="TRM, 44.6")
    parser.add_argument("--by-size", nargs="*", type=int, help="positions (from 0) of the members drawn in the grid-size panel; default the first and the last")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    labels = [item.split("=", 1)[0] for item in args.members]
    members = [load(item.split("=", 1)[1]) for item in args.members]
    shared = sorted(set.intersection(*(set(tasks) for tasks, _ in members)))

    with np.load(args.tasks) as f:
        side = np.zeros(len(f["names"]), dtype=int)
        for grids, owner in ((f["demo_inputs"], f["demo_task"]), (f["demo_outputs"], f["demo_task"]), (f["test_inputs"], f["test_task"]), (f["test_outputs"], f["test_task"])):
            for grid, task in zip(grids, owner):
                there = grid != 10
                side[task] = max(side[task], there.any(axis=1).sum(), there.any(axis=0).sum())
    side = side[shared]

    alone = [voted([member], shared) for member in members]
    grown = [voted(members[: k + 1], shared) for k in range(len(members))]
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8), gridspec_kw={"width_ratios": [1.25, 1]})
    ax = axes[0]
    xs = np.arange(1, len(members) + 1)
    ax.plot(xs, [100 * two.mean() for _, two in grown], marker="o", color="C0", label="voted together, two guesses")
    ax.plot(xs, [100 * one.mean() for one, _ in grown], marker="o", color="C0", alpha=0.45, label="voted together, one guess")
    ax.scatter(xs, [100 * two.mean() for _, two in alone], marker="s", color="C1", zorder=3, label="the added result alone, two guesses")
    ax.axhline(args.reference, color="0.35", linestyle="--", linewidth=1)
    ax.text(1, args.reference + 0.4, args.reference_name, color="0.35", fontsize=9)
    ax.set_ylim(top=args.reference + 2.5)
    ax.set_xticks(xs, [f"{k}\n{label}" for k, label in zip(xs, labels)], fontsize=6.8)
    ax.set_xlabel("results voted together, in the order they were added")
    ax.set_ylabel("evaluation tasks' tests solved, %")
    ax.set_title(f"all {len(shared)} evaluation tasks, 30x30", fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8.5, loc="lower right")

    ax = axes[1]
    bins = [(1, 10), (11, 15), (16, 20), (21, 30)]
    picked = args.by_size if args.by_size else [0, len(members) - 1]
    series = [(labels[k], alone[k][1]) for k in picked] + [(f"all {len(members)} voted together", grown[-1][1])]
    for number, (label, two) in enumerate(series):
        ax.plot(range(len(bins)), [100 * two[(side >= lo) & (side <= hi)].mean() for lo, hi in bins], marker="o", color=f"C{number}", label=label)
    ax.set_xticks(range(len(bins)), [f"{lo} to {hi}\n{int(((side >= lo) & (side <= hi)).sum())} tasks" for lo, hi in bins])
    ax.set_xlabel("largest side of the task's grids, cells")
    ax.set_title("two guesses, by grid size", fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8.5)
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=130)
    for k, label in enumerate(labels):
        print(f"{k + 1} {label}: alone {100 * alone[k][0].mean():.1f} / {100 * alone[k][1].mean():.1f}, together {100 * grown[k][0].mean():.1f} / {100 * grown[k][1].mean():.1f}")
    print(args.out)


if __name__ == "__main__":
    main()
