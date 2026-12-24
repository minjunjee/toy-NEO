#!/usr/bin/env python3
"""Which cells change, and what they become: where a model that writes whole outputs goes wrong on the ARC-AGI-1 evaluation tasks whose
grids keep their size.

For every saved evaluation (candidates.json.gz of the Looped mdlARC runs) the two most voted answers of each test input are taken as in
mdl_stack.solved_tasks. A task counts when all its test inputs have, among the two,
  answer   the right output
  cells    an output that changes exactly the right cells, whatever it writes there
  cells, votes together   the same when the votes of all answers that change the same cells are summed first: the most this model knows
           about the cells with two attempts
  colours  among the tasks right on `cells`, the share also right on `answer`
  divided  the model says only which cells change, the demonstrations say what they become: votes are summed over the answers that change
           the same cells, and for the two sets of cells with the most votes the colours are written anew, by the one colour every changed
           cell of the demonstrations took, else by the map from old to new colour if the demonstrations agree on one and it covers these
           cells, else as the model wrote them. The rule was fixed before its first score was seen and has nothing to set.
The test outputs are read to score, as everywhere, and nothing is trained or chosen here.

    python scripts/arc/mdl_mask.py --evals name=folder ... --out docs/reports/x.json
"""
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

ASSETS = Path("/data/minjun_dev/toy-NEO/arc/external/mdl_work/twostage_base/assets")


def keeps_size(task: dict) -> bool:
    """By the demonstrations alone."""
    return all(np.shape(p["input"]) == np.shape(p["output"]) for p in task["train"])


def colours_of(task: dict):
    """What the changed cells of the demonstrations became: ("one", colour), ("map", {old: new}) or None."""
    pairs = [(np.array(p["input"]), np.array(p["output"])) for p in task["train"]]
    old, new = np.concatenate([x[x != y] for x, y in pairs]).tolist(), np.concatenate([y[x != y] for x, y in pairs]).tolist()
    if not new:
        return None
    if len(set(new)) == 1:
        return "one", new[0]
    table = {}
    return ("map", table) if all(table.setdefault(a, b) == b for a, b in zip(old, new)) else None


def divided(x, ranked: list, votes: list, what) -> list:
    """The two answers when the model's candidates only say which cells change."""
    groups = {}
    for g, v in zip(ranked, votes):
        if g.shape == x.shape:
            groups.setdefault((g != x).tobytes(), [0, g])[0] += v          # the first of a group is its most voted answer
    out = []
    for _, g in sorted(groups.values(), key=lambda p: -p[0])[:2]:
        cells, y = g != x, g.copy()
        if what and what[0] == "one":
            y[cells] = what[1]
        elif what and set(x[cells].tolist()) <= set(what[1]):
            y[cells] = [what[1][c] for c in x[cells].tolist()]
        out.append(y)
    return out


def judged(folder: Path, tasks: dict, solutions: dict) -> dict:
    """task -> (every test output right, every set of changed cells right, the answer among all candidates, the cells among all, every
    output right when the work is divided, the cells with the votes summed)."""
    with gzip.open(folder / "candidates.json.gz", "rt") as f:
        pairs = json.load(f)["pairs"]
    got = {}
    for pair in pairs:
        name, at = str(pair["task_id"]), int(pair["pair_index"])
        x, y = np.array(tasks[name]["test"][at]["input"]), np.array(solutions[name][at])
        order = sorted((c for c in pair["candidates"] if not c.get("input_copy")), key=lambda c: -c["count"])
        ranked, votes = [np.array(c["grid"]) for c in order], [c["count"] for c in order]
        answer = [g.shape == y.shape and bool((g == y).all()) for g in ranked]
        cells = [g.shape == x.shape == y.shape and bool(((g != x) == (y != x)).all()) for g in ranked]
        anew = divided(x, ranked, votes, colours_of(tasks[name])) if keeps_size(tasks[name]) else ranked[:2]
        right = lambda g: g.shape == x.shape == y.shape and bool(((g != x) == (y != x)).all())  # noqa: B023,E731
        got.setdefault(name, []).append((any(answer[:2]), any(cells[:2]), any(answer), any(cells), any(g.shape == y.shape and bool((g == y).all()) for g in anew), any(right(g) for g in divided(x, ranked, votes, None))))
    return {t: tuple(all(r[k] for r in rows) for k in range(6)) for t, rows in got.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--evals", nargs="+", required=True, help="name=folder")
    parser.add_argument("--assets", type=Path, default=ASSETS)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    tasks, solutions = (json.loads((args.assets / f"{n}.json").read_text()) for n in ("priv_challenges", "solutions"))
    same = {t for t, d in tasks.items() if keeps_size(d)}
    kinds = [w[0] if (w := colours_of(tasks[t])) else "neither" for t in same]
    print("the demonstrations' colours:", {k: kinds.count(k) for k in ("one", "map", "neither")}, flush=True)
    table = {}
    for entry in args.evals:
        name, folder = entry.split("=", 1)
        got = judged(Path(folder), tasks, solutions)
        rows = np.array([got.get(t, (False,) * 6) for t in sorted(same)], float)
        answer, cells = rows[:, 0].mean(), rows[:, 1].mean()
        table[name] = {"all 400 tasks, answer %": round(100 * float(np.mean([got.get(t, (False,))[0] for t in tasks])), 2), "tasks that keep the size": len(same), "answer %": round(100 * answer, 1), "divided %": round(100 * rows[:, 4].mean(), 1), "cells %": round(100 * cells, 1), "cells, votes together %": round(100 * rows[:, 5].mean(), 1),
                       "colours, given the cells %": round(100 * answer / cells, 1) if cells else None, "answer among all candidates %": round(100 * rows[:, 2].mean(), 1), "cells among all candidates %": round(100 * rows[:, 3].mean(), 1)}
        print(name, json.dumps(table[name]), flush=True)
    if args.out:
        args.out.write_text(json.dumps(table, indent=1))


if __name__ == "__main__":
    main()
