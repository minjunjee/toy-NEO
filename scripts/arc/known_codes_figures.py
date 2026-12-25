"""Figures of docs/reports/2026-12-25-new-tasks-plan.md: three training tasks that each do one operation and an evaluation task that is the three in a row, three tasks that NEO writes with the same six codes, which pieces
a run learned and what joining them costs, how many evaluation tasks known steps can write, and two small pieces that are practised apart and asked together.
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
INK, SOFT, GRID, AXIS, BLUE, ORANGE, GREEN, REST = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#257de0", "#f47230", "#1f9d76", "#d9d9d9"
ARC = ["#111111", "#1e78d6", "#f93c31", "#4fcc30", "#ffdc00", "#999999", "#e53aa3", "#ff851b", "#87d8f1", "#921231"]
EMPTY = "#f1f1f1"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "text.color": INK, "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": INK})


def grid(ax, g, x, y, size, mark=False):
    """g drawn with its upper left corner at (x, y); size: width of a cell; -1 is a cell that was not chosen"""
    for r, row in enumerate(g):
        for c, v in enumerate(row):
            ax.add_patch(Rectangle((x + c * size, y - (r + 1) * size), size, size, facecolor=EMPTY if v < 0 else ARC[v], edgecolor="#ffffff" if mark else "#4a4a4a", lw=0.5 if size > 0.2 else 0.25))


def chip(ax, x, y, text, colour, w):
    ax.add_patch(FancyBboxPatch((x, y), w, 0.62, boxstyle="round,pad=0.02,rounding_size=0.1", facecolor=colour, edgecolor="none"))
    ax.text(x + w / 2, y + 0.29, text, color="#ffffff", ha="center", va="center", fontsize=10.5, fontweight="bold")


def arrow(ax, a, b):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=13, color=SOFT, lw=1.3))


def more_than_one(g):
    """The cells of the things of one colour (cells that touch by a side) that have more than one cell; the commonest colour is the background"""
    left, mask = {(r, c) for r in range(len(g)) for c in range(len(g[0])) if g[r][c] != np.bincount(np.ravel(g)).argmax()}, np.zeros(np.shape(g), bool)
    while left:
        todo, seen = [left.pop()], set()
        while todo:
            r, c = todo.pop()
            seen.add((r, c))
            for q in ((r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)):
                if q in left and g[q[0]][q[1]] == g[r][c]:
                    left.discard(q)
                    todo.append(q)
        mask[tuple(zip(*seen))] = len(seen) > 1
    return mask


def down(g, mask):
    """The marked cells one step down, the background where they were"""
    out = np.where(mask, np.bincount(np.ravel(g)).argmax(), g)
    for r, c in zip(*np.nonzero(mask)):
        if r + 1 < len(g):
            out[r + 1, c] = g[r, c]
    return out


def example(data, out):
    """Two small pieces, each in several training tasks, and a question of the exam made of both (docs/reports/neo-on-arc/shared-pieces-practice.json: "short 93" and "short 15"). Checked here on the pairs of both tasks."""
    def pairs(task):
        d = json.loads((Path(data) / "training" / f"{task}.json").read_text())
        return [(np.array(p["input"]), np.array(p["output"])) for p in d["train"] + d["test"]]
    listed = json.loads((DOCS / "reports/neo-on-arc/shared-pieces-practice.json").read_text())
    exam, (side, n) = {(q["choice"], q["act"]): q["tasks"].split() for q in listed["exam"]}, listed["pictures"]["1f642eb9"].split()
    blocks, moves = pairs("7ddcd7ec"), pairs("25ff71a9")                        # 7ddcd7ec has one square of four cells and single cells at its corners
    assert "1f642eb9" in exam["short 93", "short 15"] and all(more_than_one(x).sum() == 4 for x, _ in blocks) and all((down(x, x > 0) == y).all() for x, y in moves)
    f, ax = plt.subplots(figsize=(9.0, 6.0))
    ax.set_xlim(0, 25.2)
    ax.set_ylim(0, 16.8)
    ax.axis("off")
    ax.text(0.3, 15.95, "Two pieces are practised apart, then asked together", fontsize=14, fontweight="bold")
    block = blocks[0][0]
    for x0, (text, colour, w), name, (x, y), mark in ((0.3, ("CHOICE", BLUE, 2.2), "more than one cell, from task 7ddcd7ec", (block, np.where(more_than_one(block), block, -1)), True),
                                                      (13.3, ("ACT", ORANGE, 1.4), "move them one step, from task 25ff71a9", moves[2], False)):
        chip(ax, x0, 14.25, text, colour, w)
        ax.text(x0 + w + 0.35, 14.45, name, fontsize=11)
        s = min(4.7 / len(x[0]), 5.2 / len(x))
        grid(ax, x, x0, 13.7, s)
        grid(ax, y, x0 + 6.4, 13.7, s, mark)
        arrow(ax, (x0 + 5.0, 13.7 - 2.35), (x0 + 6.1, 13.7 - 2.35))
    ax.plot([0.3, 24.9], [8.05, 8.05], color=GRID, lw=1.2)
    ax.text(0.3, 7.2, "A question of the exam. We found no training task with these two pieces in a row", fontsize=11.5)
    x = pairs("1f642eb9")[int(n)][side == "output"]                            # the picture of a third training task
    s = 4.9 / len(x)
    for at, g, mark, text in ((0.3, x, False, "input"), (9.6, np.where(more_than_one(x), x, -1), True, "drawn by the first step"), (18.9, down(x, more_than_one(x)), False, "output")):
        grid(ax, g, at, 6.5, s, mark)
        ax.text(at, 0.85, text, color=SOFT, fontsize=10.5)
    for at, (text, colour, w) in ((6.2, ("CHOICE", BLUE, 2.2)), (15.5, ("ACT", ORANGE, 1.4))):
        arrow(ax, (at, 3.95), (at + 2.35, 3.95))
        chip(ax, at + (2.35 - w) / 2, 4.3, text, colour, w)
    f.subplots_adjust(0, 0, 1, 1)
    f.savefig(out, dpi=200)
    plt.close(f)


def pieces(out):
    """Above: rules whose choice and act never came together, after 20 minutes of training: each step alone and both in a row, on the same 250 questions (section 10 of docs/reports/2026-12-25-parts-of-rules/DESIGN.md, the column
    "pairing never met"). Below: the pieces of rules that the choose-then-act run had learned by epoch 100, by the number of training tasks that have the piece (section 21 of docs/reports/2026-12-23-neo-on-arc-design.md)."""
    f, (b, a) = plt.subplots(2, 1, figsize=(6.4, 7.6), gridspec_kw={"height_ratios": [1, 1.12]})
    for y, colour, name, up in (((17, 37, 42, 62), BLUE, "choice", -7), ((30, 54, 88, 91), ORANGE, "act", 7)):
        a.plot(range(4), y, color=colour, lw=2, marker="o", ms=8, mec="#ffffff", mew=2, clip_on=False, zorder=3)
        a.text(0, y[0] + up, f"{y[0]}%", ha="center", va="center", color=INK)
        a.text(3.13, y[-1], f"{name} {y[-1]}%", va="center", color=INK, fontsize=12)
    a.set_xticks(range(4), ["1", "2", "3", "4 or more"])
    a.set_xlim(-0.25, 4.05)
    a.set_xlabel("Training tasks that have the piece")
    for y, (v, name, colour) in zip((3, 2, 0.8, -0.2), ((37, "the choice alone", BLUE), (46, "the act alone", ORANGE), (17, "both, if nothing\nis lost", REST), (18, "both, measured", "#4a4a4a"))):
        b.barh(y, v, height=0.56, color=colour, lw=0)
        b.text(v + 1.5, y, f"{v}%", va="center", color=INK)
        b.text(-1.5, y, name, va="center", ha="right", color=INK)
    b.set_xlim(0, 100)
    b.set_ylim(-0.75, 3.55)
    b.set_yticks([])
    b.set_xlabel("Questions right")
    for ax, axis in ((a, "y"), (b, "x")):
        getattr(ax, f"{axis}axis").grid(True, color=GRID, lw=1)
        getattr(ax, f"set_{axis}ticks")(range(0, 101, 25), [f"{v}%" for v in range(0, 101, 25)])
        ax.set_axisbelow(True)
        ax.tick_params(length=0, labelcolor=SOFT)
        for side in ("top", "right", "left", "bottom"):
            ax.spines[side].set_visible(False)
    a.set_ylim(0, 100)
    a.spines["bottom"].set_visible(True)
    a.spines["bottom"].set_color(AXIS)
    f.subplots_adjust(left=0.27, right=0.935, top=0.89, bottom=0.072, hspace=0.6)
    for y, head, where in ((0.962, "Run one after the other, two steps lose nothing", "a trial of 20 minutes, 250 questions, pairs never met"),
                           (0.492, "Pieces that more tasks have were learned better", "the long run that was stopped, epoch 100")):
        f.text(0.02, y, head, fontsize=13, fontweight="bold")
        f.text(0.02, y - 0.027, where, color=SOFT)
    f.savefig(out, dpi=200)
    plt.close(f)


def shared_program(data, out):
    """Three training tasks that the base run with practice of 22 kinds of operations writes as lists with one program in common, "cut out the figure", and what it gets right on 8 new grids of each in one go and by the list
    (docs/reports/neo-on-arc/lists-neo_on_arc_base_spliced_off_bank_all6_s42-all.json: `plain`, the better of its two one-piece programs, and `measure`)."""
    run = json.loads((DOCS / "reports/neo-on-arc/lists-neo_on_arc_base_spliced_off_bank_all6_s42-all.json").read_text())["tasks"]
    crop = lambda g: g[np.ix_(*(range(a.min(), a.max() + 1) for a in np.nonzero(g)))]  # noqa: E731
    acts = {"cut out": crop, "put beside": lambda g: np.hstack([g, g]), "enlarge": lambda g: g.repeat(2, 0).repeat(2, 1), "mirror": np.fliplr}
    shown, codes = (("28bf18c6", 1, ("cut out", "put beside")), ("f25fbde4", 0, ("cut out", "enlarge")), ("7468f01a", 0, ("mirror", "cut out"))), {}
    f, ax = plt.subplots(figsize=(9.0, 6.0))
    ax.set_xlim(0, 25.2)
    ax.set_ylim(-0.2, 16.6)
    ax.axis("off")
    ax.text(0.3, 15.75, "Three tasks share one program: cut out the figure", fontsize=14, fontweight="bold")
    ax.text(21.3, 14.55, "Right on 8\nnew grids", fontsize=10.5, color=SOFT, ha="left")
    for top, (task, n, names) in zip((14.4, 9.55, 4.7), shown):
        p = json.loads((Path(data) / "training" / f"{task}.json").read_text())["train"]
        best = run[task]["accepted"][0]
        for name, step in zip(names, best["steps"]):
            assert codes.setdefault(name, step[0][0]) == step[0][0]                    # the same six codes wherever the operation stands
        assert all((acts[names[1]](acts[names[0]](np.array(q["input"]))) == np.array(q["output"])).all() for q in p)
        x = np.array(p[n]["input"])
        gs = [x, acts[names[0]](x), np.array(p[n]["output"])]
        size = min(3.75 / max(len(x), len(x[0]) * 3.75 / 4.6), 0.42)                      # one size of cell in a row
        ax.text(0.3, top - 0.45, task, fontsize=11)
        for at, g in zip((0.3, 8.75, 17.1), gs):
            grid(ax, g, at, top - 0.8, size)
        for at, name in zip((5.3, 13.65), names):
            w = 3.0
            chip(ax, at, top - 2.0, name, BLUE if name == "cut out" else ORANGE, w)
            ax.text(at + w / 2, top - 2.42, " ".join(map(str, codes[name][:3])) + "\n" + " ".join(map(str, codes[name][3:])), fontsize=9.5, color=SOFT, ha="center", va="top")
            arrow(ax, (at, top - 1.05), (at + w, top - 1.05))
        ax.text(21.3, top - 1.75, f"in one go: {max(run[task]['plain'])}", fontsize=11)
        ax.text(21.3, top - 2.75, f"as a list: {best['measure']}", fontsize=11, fontweight="bold")
    f.subplots_adjust(0, 0, 1, 1)
    f.savefig(out, dpi=200)
    plt.close(f)


def regions(mask):
    """The parts of a mask whose cells touch by a side, each as a mask"""
    left, out = set(zip(*(map(int, a) for a in np.nonzero(mask)))), []
    while left:
        todo = [left.pop()]
        part = np.zeros(mask.shape, bool)
        while todo:
            r, c = todo.pop()
            part[r, c] = True
            for n in ((r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)):
                if n in left:
                    left.remove(n)
                    todo.append(n)
        out.append(part)
    return out


def holes(mask):
    """The cells outside a mask that are shut in by it"""
    return ~mask & ~regions(~np.pad(mask, 1))[0][1:-1, 1:-1] if len(outside := regions(~np.pad(mask, 1))) == 1 else ~mask & ~next(p for p in outside if p[0, 0])[1:-1, 1:-1]


def three_in_a_row(data, out):
    """Three training tasks that are one practised operation each, and an evaluation task that is the three in a row. Checked here on every demonstration and test of the four tasks."""
    def pairs(split, task):
        d = json.loads((Path(data) / split / f"{task}.json").read_text())
        return [(np.array(p["input"]), np.array(p["output"])) for p in d["train"] + d["test"]]
    ground = lambda g: np.bincount(g.ravel()).argmax()  # noqa: E731
    def shapes(g, colour):
        """every shape that has a hole, in this colour"""
        return np.where(np.any([p for p in regions(g != ground(g)) if holes(p).any()] or [np.zeros(g.shape, bool)], 0), colour, g)
    def fill(g, colour):
        return np.where(holes(g != ground(g)), colour, g)
    def ring(g, colour):
        m = np.pad(g != ground(g), 1)
        near = np.any([np.roll(m, (r, c), (0, 1)) for r in (-1, 0, 1) for c in (-1, 0, 1)], 0)
        return np.where(near[1:-1, 1:-1] & (g == ground(g)), colour, g)
    known = ((shapes, 3, "810b9b61", "colour holed shapes", BLUE), (fill, 4, "00d62c1b", "fill holes", ORANGE), (ring, 1, "4258a5f9", "draw a ring", GREEN))
    new, steps = pairs("evaluation", "aa4ec2a5"), ((shapes, 8), (fill, 6), (ring, 2))
    line = lambda x: [x, *(x := act(x, colour) for act, colour in steps)]  # noqa: E731
    assert all((act(x, colour) == y).all() for act, colour, task, *_ in known for x, y in pairs("training", task)) and all((line(x)[-1] == y).all() for x, y in new)
    f, ax = plt.subplots(figsize=(9.0, 6.4))
    ax.set_xlim(0, 25.2)
    ax.set_ylim(0, 17.92)
    ax.axis("off")
    ax.text(0.3, 17.05, "The aim: a new task solved with programs that known tasks use", fontsize=14, fontweight="bold")
    ax.text(0.3, 15.75, "Three training tasks, one operation each", fontsize=11.5)
    for at, (act, colour, task, name, chosen) in zip((0.3, 8.9, 17.5), known):
        x, y = min(pairs("training", task), key=lambda p: (abs(p[0].shape[0] - p[0].shape[1]), abs(p[0].size - 81)))
        s = 3.0 / max(x.shape)
        chip(ax, at, 14.45, name, chosen, 5.4)
        ax.text(at + 5.7, 14.6, task, fontsize=9, color=SOFT)
        grid(ax, x, at, 14.0, s)
        grid(ax, y, at + 4.4, 14.0, s)
        arrow(ax, (at + 3.15, 12.5), (at + 4.3, 12.5))
    ax.plot([0.3, 24.9], [9.95, 9.95], color=GRID, lw=1.2)
    ax.text(0.3, 8.9, "Evaluation task aa4ec2a5: the same three in other colours, in a row. No training task has all three", fontsize=11.5)
    x = min(new[:-1], key=lambda p: p[0].size)[0]
    s = 4.75 / max(x.shape)
    for k, g in enumerate(line(x)):
        at = 0.3 + 6.55 * k
        grid(ax, g, at, 6.9, s)
        if k:
            arrow(ax, (at - 1.75, 4.6), (at - 0.2, 4.6))
            chip(ax, at, 7.35, known[k - 1][3], known[k - 1][4], 4.95)
        else:
            ax.text(at, 7.5, "input", color=SOFT, fontsize=10.5)
    ax.text(19.95, 1.35, "the output", color=SOFT, fontsize=10.5)
    ax.text(0.3, 0.45, "Every step is one program of six codes. It writes a whole grid, and the next program starts from that grid.", color=SOFT, fontsize=10.5)
    f.subplots_adjust(0, 0, 1, 1)
    f.savefig(out, dpi=200)
    plt.close(f)


def reach(out, practised=DOCS / "reports/neo-on-arc/evaluation-tasks-by-practised-operations.json"):
    """How many of the 400 evaluation tasks perfect operations solve, by what is known: the practised kinds, up to three in a row, and every hand-written operation, up to two in a row, both with the commonest colour as the
    background (scripts/arc/lists_ceiling.py); and all of this together with an earlier search, the background black too, the halves of training solutions and a published solver that joins 142 functions, some of them taken from
    solutions of 100 evaluation tasks (evaluation-tasks-from-known-pieces.json)"""
    table = [r for r in json.loads(Path(practised).read_text())["table"] if r["tasks"] == "evaluation" and r["background"] == "commonest"]
    right = lambda what, longest: next(r["commonest answer right"] for r in table if r["operations"].startswith(what) and r["up to"] == longest)  # noqa: E731
    earlier = {t: v if isinstance(v, str) else v["kind"] for t, v in json.loads((DOCS / "reports/neo-on-arc/evaluation-tasks-from-known-pieces.json").read_text())["tasks"].items()}
    lists = {t for t, v in json.loads(Path(practised).read_text())["tasks"].items() if v.get("all operations", {}).get("right") == "commonest"}
    known = sum(v != "none" or t in lists for t, v in earlier.items())
    f, ax = plt.subplots(figsize=(8.4, 3.3))
    rows = (("27 practised kinds", "up to three in a row", right("27 kinds", 3)), ("7,004 operations", "up to two in a row", right("all", 2)), ("All known pieces", "with a public solver", known))
    for y, (name, how, n) in zip((2, 1, 0), rows):
        ax.barh(y, 400, height=0.5, color=GRID)
        ax.barh(y, n, height=0.5, color=BLUE)
        ax.text(n + 5, y, str(n), va="center", fontsize=13, fontweight="bold")
        ax.text(-8, y + 0.13, name, ha="right", va="center", fontsize=11)
        ax.text(-8, y - 0.17, how, ha="right", va="center", fontsize=9.5, color=SOFT)
    ax.text(392, 0, f"{len(earlier) - known} not solved by anything known", ha="right", va="center", fontsize=10.5, color=INK)
    ax.set_xlim(0, 402)
    ax.set_ylim(-0.5, 2.5)
    ax.set_yticks([])
    ax.set_xticks([0, 100, 200, 300, 400])
    ax.tick_params(length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    f.suptitle("Evaluation tasks that known steps can solve, of 400", x=0.02, y=0.975, ha="left", fontsize=14, fontweight="bold")
    f.subplots_adjust(0.265, 0.1, 0.97, 0.86)
    f.savefig(out, dpi=200)
    plt.close(f)


if __name__ == "__main__":
    folder = Path(sys.argv[2]) if len(sys.argv) > 2 else DOCS / "figures"
    shared_program(sys.argv[1], folder / "2026-12-25-one-program-in-three-tasks.png")
    pieces(folder / "2026-12-25-pieces-and-joining.png")
    example(sys.argv[1], folder / "2026-12-25-two-pieces-then-together.png")
    three_in_a_row(sys.argv[1], folder / "2026-12-25-three-operations-in-a-row.png")
    reach(folder / "2026-12-25-evaluation-tasks-by-lists.png")
