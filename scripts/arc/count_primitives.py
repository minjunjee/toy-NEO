#!/usr/bin/env python3
"""How many primitives do the ARC-AGI-1 training tasks need? Counted in one hand-written language: the DSL of re-ARC.

re-ARC (Hodel, 2024) ships a verifier for each of the 400 training tasks: a straight-line program in a domain-specific language
(dsl.py) that maps a task's input to its output. This script reads those programs and counts:
  the primitives the DSL defines and the ones the 400 programs use;
  per task, the program length (statements) and the number of distinct primitives;
  per primitive, the number of tasks that use it;
  how the vocabulary grows as tasks are added (mean over random orders): the new primitives the n-th task brings;
  coverage: with the k most widely used primitives, the share of tasks whose whole program can be written.
Glue (functions that only combine other functions, such as compose or fork) is counted apart from primitives that touch grids.
This is one decomposition by one author, not the smallest possible, and it covers the training tasks only.

    python scripts/arc/count_primitives.py --source /data/minjun_dev/toy-NEO/arc/re-arc --out docs/reports/2026-12-11-stream
"""

from __future__ import annotations

import argparse
import ast
import json
from collections import Counter
from pathlib import Path

import numpy as np

GLUE = {"compose", "chain", "fork", "lbind", "rbind", "apply", "mapply", "rapply", "papply", "mpapply", "prapply", "matcher", "power", "branch", "identity",
        "extract", "sfilter", "mfilter", "argmax", "argmin", "valmax", "valmin", "order", "totuple", "initset", "astuple", "merge", "combine", "insert", "remove",
        "first", "last", "other", "equality", "contained", "flip", "both", "either", "greater", "even", "positive", "size", "interval", "pair", "product",
        "repeat", "dedupe", "increment", "decrement", "double", "halve", "add", "subtract", "multiply", "divide", "invert", "maximum", "minimum", "sign", "crement",
        "tojvec", "toivec", "difference", "intersection", "mostcommon", "leastcommon", "rbind", "lbind"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    defined = {node.name for node in ast.parse((args.source / "dsl.py").read_text()).body if isinstance(node, ast.FunctionDef)}
    programs = {}
    for node in ast.parse((args.source / "verifiers.py").read_text()).body:
        if isinstance(node, ast.FunctionDef) and node.name.startswith("verify_"):
            used = {n.id for n in ast.walk(node) if isinstance(n, ast.Name) and n.id in defined}
            steps = sum(isinstance(n, ast.Assign) for n in ast.walk(node))
            programs[node.name[len("verify_"):]] = (used, steps)
    tasks = len(programs)
    per_primitive = Counter(p for used, _ in programs.values() for p in used)
    everything = set(per_primitive)
    grid = everything - GLUE
    lengths = np.array([steps for _, steps in programs.values()])
    distinct = np.array([len(used) for used, _ in programs.values()])
    distinct_grid = np.array([len(used - GLUE) for used, _ in programs.values()])
    spread = np.array(sorted(per_primitive.values(), reverse=True))
    spread_grid = np.array(sorted((c for p, c in per_primitive.items() if p in grid), reverse=True))
    rng = np.random.default_rng(0)
    sets = [used for used, _ in programs.values()]
    growth = np.zeros(tasks)
    for _ in range(200):
        seen, row = set(), []
        for i in rng.permutation(tasks):
            seen |= sets[i]
            row.append(len(seen))
        growth += np.array(row)
    growth /= 200
    ranked = [p for p, _ in per_primitive.most_common()]
    cover = [float(np.mean([used <= set(ranked[:k]) for used in sets])) for k in range(len(ranked) + 1)]
    need = {share: next(k for k, c in enumerate(cover) if c >= share) for share in (0.25, 0.5, 0.8, 0.9, 1.0)}
    report = {"tasks": tasks, "primitives_defined": len(defined), "primitives_used": len(everything), "grid_primitives_used": len(grid), "glue_used": len(everything & GLUE),
              "program_statements": {"median": float(np.median(lengths)), "mean": float(lengths.mean()), "max": int(lengths.max()), "min": int(lengths.min())},
              "distinct_primitives_per_task": {"median": float(np.median(distinct)), "mean": float(distinct.mean()), "max": int(distinct.max())},
              "distinct_grid_primitives_per_task": {"median": float(np.median(distinct_grid)), "mean": float(distinct_grid.mean())},
              "tasks_per_primitive": {"median": float(np.median(spread)), "mean": float(spread.mean()), "used_by_one_task": int((spread == 1).sum()), "used_by_ten_or_more": int((spread >= 10).sum()),
                                      "used_by_forty_or_more": int((spread >= 40).sum())},
              "tasks_per_grid_primitive": {"median": float(np.median(spread_grid)), "used_by_one_task": int((spread_grid == 1).sum())},
              "vocabulary_after_tasks": {str(n): float(growth[n - 1]) for n in (1, 10, 25, 50, 100, 200, 300, 400)},
              "new_primitives_per_task_between": {"1-50": float((growth[49] - growth[0]) / 49), "50-100": float((growth[99] - growth[49]) / 50), "100-200": float((growth[199] - growth[99]) / 100),
                                                  "200-400": float((growth[399] - growth[199]) / 200)},
              "primitives_needed_to_write_share_of_tasks": {str(k): v for k, v in need.items()},
              "most_used": per_primitive.most_common(25)}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "primitives.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    axes[0].plot(np.arange(1, tasks + 1), growth, color="#1a73e8", lw=2)
    axes[0].set_title("Vocabulary as tasks are added", loc="left", fontsize=10)
    axes[0].set_xlabel("training tasks seen (random order, mean of 200)")
    axes[0].set_ylabel("distinct DSL primitives used so far")
    axes[1].bar(np.arange(len(spread)), spread, color="#1a73e8", width=1.0)
    axes[1].set_yscale("log")
    axes[1].set_title("Tasks that use each primitive", loc="left", fontsize=10)
    axes[1].set_xlabel("primitives, most used first")
    axes[1].set_ylabel("tasks (log scale)")
    axes[2].plot(np.arange(len(cover)), 100 * np.array(cover), color="#1a73e8", lw=2)
    axes[2].set_title("Tasks fully written with the k most used primitives", loc="left", fontsize=10)
    axes[2].set_xlabel("k")
    axes[2].set_ylabel("tasks (%)")
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#e6e6e6", lw=0.6)
    fig.tight_layout()
    fig.savefig(args.out / "primitives.png", dpi=170)


if __name__ == "__main__":
    main()
