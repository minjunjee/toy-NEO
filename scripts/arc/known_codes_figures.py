"""Two figures of docs/reports/2026-12-25-new-tasks-plan.md: what joining known things could reach on the 400 ARC-AGI-1 evaluation tasks, and one task that is such a joining.
known_codes_figures.py <ARC data folder, with training/ and evaluation/> [output folder]"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

DOCS = Path(__file__).resolve().parents[2] / "docs"
INK, SOFT, GRID, AXIS, BLUE, ORANGE, REST = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#257de0", "#f47230", "#d9d9d9"
ARC = ["#111111", "#1e78d6", "#f93c31", "#4fcc30", "#ffdc00", "#999999", "#e53aa3", "#ff851b", "#87d8f1", "#921231"]
EMPTY = "#f1f1f1"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "text.color": INK, "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": INK})


def reach(kinds, out):
    """Tasks in rows by the way they can be joined from known things; the part that networks without codes already solve is filled."""
    names = [("one operation", "One known operation"), ("two operations", "Two known operations"), ("halves of known solutions", "Halves of training-task solutions, joined"),
             ("hand-written solver", "Up to three of 142 hand-written functions"), ("none", "None of these")]
    f, ax = plt.subplots(figsize=(10, 4.3))
    for y, (kind, _) in zip(range(len(names))[::-1], names):
        d = kinds[kind]
        done = d["tasks"] * d["no_codes_mean"] / 100
        ax.barh(y, done, height=0.52, color=BLUE, lw=0)
        ax.barh(y, d["tasks"] - done - 0.9, left=done + 0.9, height=0.52, color=REST, lw=0)
        ax.text(d["tasks"] + 3, y, f"{d['no_codes_mean']:.0f}% solved", va="center", color=INK)
    ax.set_yticks(range(len(names))[::-1], [label for _, label in names])
    ax.set_xlim(0, 262)
    ax.set_xticks(range(0, 251, 50))
    ax.set_xlabel("ARC-AGI-1 evaluation tasks (400 in all, each in the first row that fits)")
    ax.xaxis.grid(True, color=GRID, lw=1)
    ax.set_axisbelow(True)
    for s in ("top", "right", "bottom"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color(AXIS)
    ax.tick_params(length=0)
    ax.legend(handles=[Rectangle((0, 0), 1, 1, color=BLUE), Rectangle((0, 0), 1, 1, color=REST)], labels=["solved by the networks without codes, mean of six runs", "not solved"],
              loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncol=2, frameon=False, handlelength=1.6)
    f.suptitle("Tasks that can be joined from known pieces are the ones networks already solve", x=0.02, ha="left", fontsize=13.5, fontweight="bold")
    f.tight_layout(rect=(0, 0, 1, 0.99))
    f.savefig(out, dpi=200)
    plt.close(f)


def grid(ax, g, x, y, size, mark=False):
    """g drawn with its upper left corner at (x, y); size: width of a cell; -1 is a cell that was not chosen"""
    for r, row in enumerate(g):
        for c, v in enumerate(row):
            ax.add_patch(Rectangle((x + c * size, y - (r + 1) * size), size, size, facecolor=EMPTY if v < 0 else ARC[v], edgecolor="#ffffff" if mark else "#4a4a4a", lw=0.5))


def chip(ax, x, y, text, colour, w):
    ax.add_patch(FancyBboxPatch((x, y), w, 0.42, boxstyle="round,pad=0.02,rounding_size=0.1", facecolor=colour, edgecolor="none"))
    ax.text(x + w / 2, y + 0.2, text, color="#ffffff", ha="center", va="center", fontsize=10.5, fontweight="bold")


def arrow(ax, a, b):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=13, color=SOFT, lw=1.3))


def shut_in(g, r, c):
    """Is background cell (r, c) closed in: no way to the rim over background cells that touch by a side?"""
    todo, seen = [(r, c)], set()
    if g[r, c]:
        return False
    while todo:
        r, c = todo.pop()
        if (r, c) in seen:
            continue
        seen.add((r, c))
        if r in (0, len(g) - 1) or c in (0, len(g[0]) - 1):
            return False
        todo += [q for q in ((r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)) if not g[q]]
    return True


def between(g, chosen, colour):
    """Lines of `colour` between chosen cells that share a row or a column, over background that was not chosen"""
    out, cells = g.copy(), np.argwhere(chosen)
    for r, c in cells:
        for r2, c2 in cells:
            line = (r, slice(c + 1, c2)) if r == r2 and c2 > c else (slice(r + 1, r2), c) if c == c2 and r2 > r else None
            if line:
                out[line] = np.where((g[line] == 0) & ~chosen[line], colour, g[line])
    return out


def example(data, out):
    """A training task that teaches a choice, one that teaches an act, and an evaluation task that is the two joined."""
    def pairs(split, task):
        d = json.loads((Path(data) / split / f"{task}.json").read_text())
        return [(np.array(p["input"]), np.array(p["output"])) for p in d["train"] + d["test"]]
    choice, act, new = pairs("training", "a5313dff"), pairs("training", "ded97339"), pairs("evaluation", "60a26a3e")
    gaps = lambda g: np.array([[shut_in(g, r, c) for c in range(len(g[0]))] for r in range(len(g))])  # noqa: E731
    assert all((np.where(gaps(x), 1, x) == y).all() for x, y in choice)               # closed gaps, filled with blue
    assert all((between(x, x > 0, 8) == y).all() for x, y in act)                      # lines between the cells, in their colour
    assert all((between(x, gaps(x), 1) == y).all() for x, y in new)                    # lines between the closed gaps, in blue: tests too
    f, ax = plt.subplots(figsize=(12.6, 6.3))
    ax.set_xlim(0, 25.2)
    ax.set_ylim(0, 12.6)
    ax.axis("off")
    ax.text(0.3, 12.1, "What the exam looks for: a task never met, solved with pieces of two known tasks", fontsize=14.5, fontweight="bold")
    for x0, name, (text, colour, at, w), (x, y), s, step in ((0.3, "Known task a5313dff", ("CHOICE: the closed gaps", BLUE, 5.0, 4.6), choice[0], 0.36, 4.1),
                                                              (13.3, "Known task ded97339", ("ACT: lines between them", ORANGE, 18.1, 4.7), act[0], 0.30, 4.3)):
        ax.text(x0, 11.15, name, fontsize=11.5)
        chip(ax, at, 10.95, text, colour, w)
        grid(ax, x, x0, 10.6, s)
        grid(ax, y, x0 + step, 10.6, s)
        arrow(ax, (x0 + step - 1.0, 9.2), (x0 + step - 0.3, 9.2))
    ax.plot([0.3, 24.9], [6.95, 6.95], color=GRID, lw=1.2)
    ax.text(0.3, 6.25, "New task 60a26a3e, one of the evaluation tasks", fontsize=11.5)
    x, y = new[0]
    for at, g, mark, text in ((0.3, x, False, "input"), (9.1, np.where(gaps(x), x, -1), True, "the chosen cells (drawn for the reader)"), (17.9, y, False, "output")):
        grid(ax, g, at, 5.3, 0.42, mark)
        ax.text(at, 0.55, text, color=SOFT, fontsize=10.5)
    arrow(ax, (6.9, 3.2), (8.8, 3.2))
    arrow(ax, (15.7, 3.2), (17.6, 3.2))
    chip(ax, 7.05, 3.5, "CHOICE", BLUE, 1.6)
    chip(ax, 16.0, 3.5, "ACT", ORANGE, 1.2)
    f.subplots_adjust(0, 0, 1, 1)
    f.savefig(out, dpi=200)
    plt.close(f)


if __name__ == "__main__":
    folder = Path(sys.argv[2]) if len(sys.argv) > 2 else DOCS / "figures"
    reach(json.loads((DOCS / "reports/neo-on-arc/evaluation-tasks-from-known-pieces.json").read_text())["kinds"], folder / "2026-12-25-what-joining-reaches.png")
    example(sys.argv[1], folder / "2026-12-25-new-task-from-known-pieces.png")
