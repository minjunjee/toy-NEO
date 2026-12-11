#!/usr/bin/env python3
"""Labels of what each training task is made of, from the re-ARC programs: a teaching signal beyond the output grids.

re-ARC ships a program for each of the 400 ARC-AGI-1 training tasks (verifiers.py), written in a hand-made language of grid
primitives (dsl.py). For every task of a re-ARC train file this writes which primitive families its program uses. Families,
not primitives, so that a label does not change when the task is seen through a symmetry or a colour permutation: rot90, rot180,
rot270 and the four mirrors are one family "symmetry"; the horizontal and vertical forms of a primitive are one family (hconcat
and vconcat are "concat"); the four corners are "corner"; the halves are "half". Functions that only combine other functions or
handle numbers and sets are left out. No evaluation task has a program, so nothing about the evaluation tasks is used.

    python scripts/arc/primitive_labels.py --dsl /data/minjun_dev/toy-NEO/arc/re-arc --train data/arc/rearc_train_16.npz --out data/arc/primitive_labels_16.npz
"""

from __future__ import annotations

import argparse
import ast
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from count_primitives import GLUE  # noqa: E402

FAMILY = {
    "rot90": "symmetry", "rot180": "symmetry", "rot270": "symmetry", "hmirror": "symmetry", "vmirror": "symmetry", "dmirror": "symmetry", "cmirror": "symmetry",
    "hconcat": "concat", "vconcat": "concat", "hsplit": "split", "vsplit": "split", "hfrontier": "frontier", "vfrontier": "frontier", "frontiers": "frontier",
    "hline": "line", "vline": "line", "hupscale": "upscale", "vupscale": "upscale", "upscale": "upscale", "hmatching": "matching", "vmatching": "matching",
    "hperiod": "period", "vperiod": "period", "ulcorner": "corner", "urcorner": "corner", "llcorner": "corner", "lrcorner": "corner", "corners": "corner",
    "tophalf": "half", "bottomhalf": "half", "lefthalf": "half", "righthalf": "half", "uppermost": "extreme", "lowermost": "extreme", "leftmost": "extreme",
    "rightmost": "extreme", "height": "size", "width": "size", "shape": "size", "portrait": "size", "square": "size",
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dsl", type=Path, required=True)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    defined = {n.name for n in ast.parse((args.dsl / "dsl.py").read_text()).body if isinstance(n, ast.FunctionDef)}
    used = {}
    for node in ast.parse((args.dsl / "verifiers.py").read_text()).body:
        if isinstance(node, ast.FunctionDef) and node.name.startswith("verify_"):
            names = {n.id for n in ast.walk(node) if isinstance(n, ast.Name) and n.id in defined} - GLUE
            used[node.name[len("verify_"):]] = {FAMILY.get(p, p) for p in names}
    with np.load(args.train) as f:
        tasks = [str(n) for n in f["names"]]
    families = sorted(set().union(*(used[t] for t in tasks)))
    labels = np.zeros((len(tasks), len(families)), dtype=np.float32)
    for i, t in enumerate(tasks):
        for fam in used[t]:
            labels[i, families.index(fam)] = 1.0
    np.savez_compressed(args.out, labels=labels, families=np.asarray(families), names=np.asarray(tasks))
    per_task, per_family = labels.sum(1), labels.sum(0)
    print(f"{args.out}: {len(tasks)} tasks, {len(families)} families; families per task median {np.median(per_task):.0f}; "
          f"tasks per family median {np.median(per_family):.0f}, min {per_family.min():.0f}")


if __name__ == "__main__":
    main()
