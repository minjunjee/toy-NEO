#!/usr/bin/env python3
"""The ARC-AGI-1 score when a model that only finds the changing cells (scripts/arc/mdl_cells.py) helps a model that writes whole outputs
to choose among its answers.

For a test input of a task whose demonstrations keep the grid size, every answer g of the whole-output model scores
    its share of that model's votes  +  the share of the cells model's votes for the cells that g changes
and the two best are given, ties by the first term. Input copies are dropped before, as in the plain votes. A task that changes size keeps
the whole-output model's two most voted answers. The rule was written down on 2026-12-23 at 14:10, before the cells model had finished
training; it has nothing to set.

The score is the author's: the mean over the 400 evaluation tasks of the share of a task's test outputs that are among the two answers.

    python scripts/arc/mdl_combine.py --whole name=folder ... --cells folder --out docs/reports/x.json
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mdl_mask import ASSETS, keeps_size  # noqa: E402


def votes(folder: Path) -> dict:
    """(task, test input) -> [(grid, share of the votes)], most voted first."""
    with gzip.open(folder / "candidates.json.gz", "rt") as f:
        pairs = json.load(f)["pairs"]
    out = {}
    for pair in pairs:
        ranked = sorted((c for c in pair["candidates"] if not c.get("input_copy")), key=lambda c: -c["count"])
        total = sum(c["count"] for c in ranked) or 1
        out[str(pair["task_id"]), int(pair["pair_index"])] = [(np.array(c["grid"]), c["count"] / total) for c in ranked]
    return out


def chosen(x, answers: list, cells: list | None) -> list:
    """The two answers given. `cells`: the cells model's grids of 0 and 1 with their shares, None when it was not asked."""
    if cells is None:
        return [g for g, _ in answers[:2]]
    said = {m.astype(bool).tobytes(): v for m, v in cells if m.shape == x.shape}
    score = lambda a: a[1] + (said.get((a[0] != x).tobytes(), 0.0) if a[0].shape == x.shape else 0.0)  # noqa: E731
    return [g for g, _ in sorted(answers, key=lambda a: (-score(a), -a[1]))[:2]]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--whole", nargs="+", required=True, help="name=folder of a saved evaluation")
    parser.add_argument("--cells", type=Path, required=True)
    parser.add_argument("--assets", type=Path, default=ASSETS)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    tasks, solutions = (json.loads((args.assets / f"{n}.json").read_text()) for n in ("priv_challenges", "solutions"))
    marks, table = votes(args.cells), {}
    for entry in args.whole:
        name, folder = entry.split("=", 1)
        written, got = votes(Path(folder)), {"alone": {}, "together": {}, "could": {}}
        for t in tasks:
            for i, y in enumerate(solutions[t]):
                x, y, answers = np.array(tasks[t]["test"][i]["input"]), np.array(y), written.get((t, i), [])
                right = lambda grids: any(g.shape == y.shape and bool((g == y).all()) for g in grids)  # noqa: B023,E731
                got["alone"].setdefault(t, []).append(right(chosen(x, answers, None)))
                got["together"].setdefault(t, []).append(right(chosen(x, answers, marks.get((t, i), []) if keeps_size(tasks[t]) else None)))
                got["could"].setdefault(t, []).append(right(g for g, _ in answers))
        mean = lambda d, part=tasks: round(100 * float(np.mean([np.mean(d[t]) for t in part])), 2)  # noqa: E731
        same = [t for t in tasks if keeps_size(tasks[t])]
        gained, lost = ([t for t in tasks if np.mean(got[a][t]) > np.mean(got[b][t])] for a, b in (("together", "alone"), ("alone", "together")))
        table[name] = {"score alone %": mean(got["alone"]), "score with the cells model %": mean(got["together"]), "answer among all candidates %": mean(got["could"]),
                       "270 tasks that keep their size, alone %": mean(got["alone"], same), "with the cells model %": mean(got["together"], same), "tasks gained": len(gained), "tasks lost": len(lost)}
        print(name, json.dumps(table[name]), flush=True)
    if args.out:
        args.out.write_text(json.dumps(table, indent=1))


if __name__ == "__main__":
    main()
