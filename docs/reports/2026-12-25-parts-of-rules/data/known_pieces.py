#!/usr/bin/env python3
"""ARC tasks met one after the other: how often is a new one made of pieces that earlier ones have shown?

The 400 solution programs of the ARC-AGI-1 training tasks (RE-ARC's verifiers.py), in random orders. For every number of known tasks, the share of the tasks after them that
need nothing new, for three ideas of a piece:

  functions              every function the program calls is called by a known program, whatever colours, numbers and directions it is given there
  functions with values  every function is called by a known program with the same fixed colours, numbers and directions at the same places
  two parts              the program can be cut in a front and a back (scripts/arc/joined_tasks.py) that known programs have both, the same but for colours, numbers and directions

Counted on the text of the programs, one program a task, nothing is trained. How the lines are wired is not counted, and a function handed to another function counts by its name. Whether
a learner that knows the pieces could find the program is another question.

    python scripts/arc/known_pieces.py --parts <parts.json of joined_tasks.py parts> --out docs/figures/2026-12-24-known-pieces.png
"""
from __future__ import annotations

import argparse
import ast
import collections
import json
import random
from pathlib import Path

RE_ARC = Path("/data/minjun_dev/toy-NEO/arc/re-arc")
KNOWN = (0, 10, 25, 50, 100, 150, 200, 250, 300, 350)
ORDERS, NEW = 200, 50                                                          # random orders, and tasks looked at after the known ones


def called(program: ast.FunctionDef, language: set) -> tuple:
    """The functions a program calls, and these with the values fixed in their calls: (function, ((place, value), ..))."""
    own = {n.id for n in ast.walk(program) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)} | {a.arg for a in program.args.args}
    names = {n.id for n in ast.walk(program) if isinstance(n, ast.Name) and n.id in language}
    valued = set(names)
    for call in ast.walk(program):
        if isinstance(call, ast.Call) and isinstance(call.func, ast.Name) and call.func.id in language:
            fixed = tuple((place, repr(a.value) if isinstance(a, ast.Constant) else a.id) for place, a in enumerate(call.args)
                          if isinstance(a, ast.Constant) or isinstance(a, ast.Name) and a.id not in own and a.id not in language)
            if fixed:
                valued.add((call.func.id, fixed))
    return names, valued


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--re-arc", type=Path, default=RE_ARC)
    parser.add_argument("--parts", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    language = {f.name for f in ast.parse((args.re_arc / "dsl.py").read_text()).body if isinstance(f, ast.FunctionDef)}
    calls = {f.name[len("verify_"):]: called(f, language) for f in ast.parse((args.re_arc / "verifiers.py").read_text()).body
             if isinstance(f, ast.FunctionDef) and f.name.startswith("verify_")}
    cuts = collections.defaultdict(list)
    for c in json.loads(args.parts.read_text())["cuts"]:
        cuts[c["task"]].append((c["front class"], c["back class"]))
    sizes = ("functions", "functions with values")
    share = {size: [] for size in (*sizes, "two parts")}
    for known in KNOWN:
        right = collections.Counter()
        for order in range(ORDERS):
            tasks = random.Random(order).sample(sorted(calls), len(calls))
            old, new = tasks[:known], tasks[known: known + NEW]
            for i, size in enumerate(sizes):
                have = set().union(*(calls[t][i] for t in old))
                right[size] += sum(calls[t][i] <= have for t in new)
            fronts, backs = ({c[side] for t in old for c in cuts[t]} for side in (0, 1))
            right["two parts"] += sum(any(f in fronts and b in backs for f, b in cuts[t]) for t in new)
        for size in share:
            share[size].append(round(100 * right[size] / (ORDERS * NEW), 1))
    print(json.dumps({"known": KNOWN, **share}))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = ["Inter", "DejaVu Sans"]
    fig, ax = plt.subplots(figsize=(7.4, 4.1))
    for size, colour, label, at in (("functions", "#2f7fd8", "every function is known by name", (150, 87.5)),
                                    ("functions with values", "#7a4fc0", "every function is known with its fixed values", (125, 53.5)),
                                    ("two parts", "#e07b00", "a known front and a known back suffice", (150, 14.5))):
        ax.plot(KNOWN, share[size], color=colour, linewidth=2.2, marker="o", markersize=4.5)
        ax.text(*at, label, color=colour, fontsize=11, fontweight="bold")
        ax.annotate(f"{share[size][-1]:.1f}%", (KNOWN[-1], share[size][-1]), xytext=(8, -4), textcoords="offset points", color=colour, fontsize=11, fontweight="bold")
    ax.set_xlim(0, 380), ax.set_ylim(0, 104)
    ax.set_xlabel("ARC training tasks known so far"), ax.set_ylabel("new tasks that need no new piece, %")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e6e8eb", linewidth=0.8), ax.set_axisbelow(True)
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=170, facecolor="white")


if __name__ == "__main__":
    main()
