#!/usr/bin/env python3
"""Do ARC tasks share enough of each other's programs for a learner that keeps what it solved to come within reach of new ones?

RE-ARC's verifiers.py holds a program for each of the 400 ARC-AGI-1 training tasks, written in one language of 160 functions. The programs
are parsed, never run. A program is the tree of its return value. Some of the tasks are taken as known; a piece is a connected part of a
known program of 2 to --size calls, its open ends being whatever stood there, and it is kept when at least --seen known tasks hold it. A new
program is then written with as few steps as possible, a step being one call or one kept piece. Constants and the input cost nothing; a
part used twice is written once.

  steps     how many calls or pieces the new program takes
  reach     share of the new tasks that take at most 3, 5 or 10 steps
  bits      what it costs to say which calls and pieces they are, for a learner that has also learned how often each is used: the known
            programs are written with the kept pieces, the uses are counted, and the new program is written as cheaply as those counts
            allow (a few rounds, as pieces and counts depend on each other). `bits, calls alone` learns the counts of the calls and keeps
            no piece. With no known task every call costs the same.

    python scripts/arc/program_growth.py --programs /data/minjun_dev/toy-NEO/arc/re-arc/verifiers.py --out docs/reports/2026-12-23-program-growth.json
"""
from __future__ import annotations

import argparse
import ast
import json
import math
import random
from collections import Counter
from functools import lru_cache
from itertools import product
from multiprocessing import Pool
from pathlib import Path

import numpy as np

CAP = 4000                                                                 # pieces kept at one place of a program; larger ones are cut off first


def tree_of(function: ast.FunctionDef):
    """The return value with every name replaced by what it was assigned: ("call", f, args), with ("leaf", text) for constants and the
    input. A function handed to another one is a call without arguments: which function it is belongs to the program."""
    bound = {}

    def build(e):
        if isinstance(e, ast.Name):
            return bound[e.id] if e.id in bound else ("leaf", e.id) if e.id.isupper() else ("call", e.id, ())
        if isinstance(e, ast.Call):
            known = isinstance(e.func, ast.Name) and e.func.id not in bound
            return ("call", e.func.id if known else ("applied", build(e.func)), tuple(build(a) for a in e.args))
        if isinstance(e, ast.Constant):
            return ("leaf", repr(e.value))
        raise ValueError(ast.dump(e)[:80])

    for line in function.body:
        if isinstance(line, ast.Assign):
            bound[line.targets[0].id] = build(line.value)
        elif isinstance(line, ast.Return):
            return build(line.value)
    raise ValueError(function.name)


def parts(node) -> tuple:
    """The children of a call; the function itself is one when it was computed."""
    return ((node[1][1],) if isinstance(node[1], tuple) else ()) + node[2]


def nodes_of(tree) -> list:
    """The distinct calls of a program, a part before what holds it."""
    seen, order = set(), []

    def visit(t):
        if t[0] == "call" and t not in seen:
            seen.add(t)
            for c in parts(t):
                visit(c)
            order.append(t)
    visit(tree)
    return order


def pieces_at(node, size: int) -> list:
    """[(shape, calls, open ends)] of the pieces of at most `size` calls whose top is `node`. A shape writes an open end as _; an open end
    that holds a constant or the input is nothing to be filled in."""
    @lru_cache(maxsize=None)
    def at(t, budget):
        name = "<>" if isinstance(t[1], tuple) else t[1]
        choices = []
        for c in parts(t):
            if c[0] == "leaf":
                choices.append([("_", 0, ())])
            else:
                choices.append([("_", 0, (c,))] + (at(c, budget - 1) if budget > 1 else []))
        out = [(name + "(", 1, ())]
        for options in choices:
            out = [(a + b + ",", n + m, ends + more) for (a, n, ends), (b, m, more) in product(out, options) if n + m <= budget]
            if len(out) > CAP:
                out = sorted(out, key=lambda p: p[1])[:CAP]
        return [(a + ")", n, ends) for a, n, ends in out]
    return at(node, size)


def prepared(job):
    name, tree, size = job
    calls = nodes_of(tree)
    return name, calls, {i: [(s, n, tuple(calls.index(e) for e in dict.fromkeys(ends))) for s, n, ends in pieces_at(c, size)] for i, c in enumerate(calls)}


def written(calls, pieces, price) -> tuple[list, float]:
    """A whole program as cheaply as `price` (shape -> cost, None when it is not there to be used) allows: the shapes used and their cost.
    Parts are shared, so what counts is each distinct step from the top down with the choice at each call that is best for its own part
    (exact for trees, an upper bound where a part is shared)."""
    cost, choice = {}, {}
    for i in range(len(calls)):
        best = None
        for shape, _, ends in pieces[i]:
            w = price(shape)
            if w is not None:
                c = w + sum(cost[e] for e in ends)
                if best is None or c < best[0]:
                    best = (c, shape, ends)
        cost[i], choice[i] = best[0], best[1:]
    todo, used = [len(calls) - 1], {}
    while todo:
        i = todo.pop()
        if i not in used:
            used[i] = choice[i][0]
            todo += choice[i][1]
    return list(used.values()), sum(price(shape) for shape in used.values())


PROGRAMS: list = []


def learned_bits(known, new, kept: set, base: set, rounds: int = 6) -> list:
    """Bits of each new program for a learner that counted how the known ones are written with the calls in `base` and the pieces kept."""
    price = lambda shape: 1.0 if shape in base or shape in kept else None  # noqa: E731
    for _ in range(rounds if known else 0):
        count = Counter()
        for k in known:
            count.update(written(PROGRAMS[k][1], PROGRAMS[k][2], price)[0])
        total = sum(count.values()) + 0.5 * len(base)
        price = lambda shape, count=count, total=total: -math.log2((count[shape] + 0.5 * (shape in base)) / total) if count[shape] or shape in base else None  # noqa: E731
    if not known:
        price = lambda shape: math.log2(len(base)) if shape in base else None  # noqa: E731
    return [written(PROGRAMS[i][1], PROGRAMS[i][2], price)[1] for i in new]


def one(job):
    known, new, seen = job
    count = Counter()
    for k in known:
        count.update({s for at in PROGRAMS[k][2].values() for s, n, _ in at if n > 1})
    kept = {s for s, c in count.items() if c >= seen}
    base = {s for p in PROGRAMS for at in p[2].values() for s, n, _ in at if n == 1}
    alike = lambda shape: 1 if shape in base or shape in kept else None  # noqa: E731
    took = [len(written(PROGRAMS[i][1], PROGRAMS[i][2], alike)[0]) for i in new]
    return {"known": len(known), "seen": seen, "pieces": len(kept), "steps": took, "bits": learned_bits(known, new, kept, base), "bits, calls alone": learned_bits(known, new, set(), base)}


def figure(table: list, seen: int, path: Path) -> None:
    """Bits of a new program, and the share of new tasks within reach, against the number of known tasks."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, second, muted, grid, surface = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#fcfcfb"
    plt.rcParams.update({"font.size": 12.5, "axes.edgecolor": "#c3c2b7", "axes.labelcolor": second, "xtick.color": muted, "ytick.color": muted, "text.color": ink})
    first = table[0]
    rows = [first] + [r for r in table if r["known tasks"] and r["a piece is in at least"] == seen]
    at = [math.log2(max(5, r["known tasks"])) for r in rows]                   # no known task stands at the left end
    fig, axes = plt.subplots(2, 1, figsize=(6.6, 8.4), facecolor=surface, sharex=True, gridspec_kw={"hspace": 0.26})
    for ax in axes:
        ax.set_facecolor(surface); ax.grid(axis="y", color=grid, linewidth=0.8); ax.set_axisbelow(True); ax.tick_params(length=0)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    line = lambda ax, key, label, colour: ax.plot(at, [r[key] for r in rows], color=colour, linewidth=2.2, marker="o", markersize=8, markeredgecolor=surface, markeredgewidth=1.6, label=label)  # noqa: E731
    line(axes[0], "bits, calls alone, mean", "knows how often each call is used", muted)
    line(axes[0], "bits, mean", f"also keeps pieces seen in {seen} tasks or more", "#2a78d6")
    axes[0].set_ylim(0, 260); axes[0].set_ylabel("bits"); axes[0].set_title("to write down the program of a new ARC task", loc="left", fontsize=13, pad=8)
    for k, colour in ((10, "#86b6ef"), (5, "#2a78d6"), (3, "#184f95")):
        line(axes[1], f"at most {k} steps %", f"within {k} steps", colour)
    axes[1].set_ylim(0, 104); axes[1].set_ylabel("new tasks (%)"); axes[1].set_title("programs within reach", loc="left", fontsize=13, pad=8)
    axes[1].set_xticks(at, [str(r["known tasks"]) for r in rows]); axes[1].set_xlabel("tasks known before")
    axes[0].legend(loc="lower left", frameon=False, fontsize=10.5, labelcolor=second); axes[1].legend(loc="upper left", frameon=False, fontsize=10.5, labelcolor=second)
    fig.savefig(path, dpi=180, facecolor=surface, bbox_inches="tight")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--programs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--size", type=int, default=6, help="calls in a piece at most")
    parser.add_argument("--seen", type=int, nargs="+", default=[1, 2, 3], help="known tasks that must hold a piece")
    parser.add_argument("--known", type=int, nargs="+", default=[0, 10, 25, 50, 100, 200, 350])
    parser.add_argument("--splits", type=int, default=8)
    parser.add_argument("--new", type=int, default=50, help="new tasks of a split")
    parser.add_argument("--workers", type=int, default=64)
    parser.add_argument("--figure", type=Path)
    args = parser.parse_args()
    functions = [f for f in ast.parse(args.programs.read_text()).body if isinstance(f, ast.FunctionDef)]
    global PROGRAMS
    with Pool(args.workers) as pool:
        PROGRAMS = pool.map(prepared, [(f.name, tree_of(f), args.size) for f in functions], chunksize=1)
    length = [len(p[1]) for p in PROGRAMS]
    print(json.dumps({"programs": len(PROGRAMS), "calls in a program, quartiles": np.percentile(length, [0, 25, 50, 75, 100]).tolist()}), flush=True)
    jobs = []
    for split in range(args.splits):
        order = random.Random(split).sample(range(len(PROGRAMS)), len(PROGRAMS))
        jobs += [(order[args.new: args.new + n], order[: args.new], seen) for n in args.known for seen in args.seen if n or seen == args.seen[0]]
    with Pool(args.workers) as pool:
        got = pool.map(one, jobs, chunksize=1)
    table = []
    for n in args.known:
        for seen in args.seen:
            rows = [g for g in got if g["known"] == n and g["seen"] == seen]
            if rows:
                t = np.array([s for g in rows for s in g["steps"]])
                table.append({"known tasks": n, "a piece is in at least": seen, "pieces": round(float(np.mean([g["pieces"] for g in rows]))), "steps, median": float(np.median(t)), "steps, mean": round(float(t.mean()), 2),
                              **{f"at most {k} steps %": round(100 * float((t <= k).mean()), 1) for k in (3, 5, 10)}, **{f"{k}, mean": round(float(np.mean([b for g in rows for b in g[k]])), 1) for k in ("bits", "bits, calls alone")}})
                print(json.dumps(table[-1]), flush=True)
    args.out.write_text(json.dumps({"calls in a program, quartiles": np.percentile(length, [0, 25, 50, 75, 100]).tolist(), "size": args.size, "splits": args.splits, "new tasks a split": args.new, "table": table}, indent=1))
    if args.figure:
        figure(table, 2, args.figure)


if __name__ == "__main__":
    main()
