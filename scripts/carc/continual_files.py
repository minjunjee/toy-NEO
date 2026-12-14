#!/usr/bin/env python3
"""Compositional-ARC met in phases: the pairs that show one transformation, sorted by the kind of the transformation.

A phase is a list of kinds (translation, rotation, mirror, grow, set_color). For phase k the script writes the tasks of its
kinds (`<name>_p<k>_new.npz`) and a memory of the earlier phases (`<name>_p<k>_replay.npz`: `--memory` tasks of every earlier
transformation, the first ones met), both in the format of the one-operation train file. The true transformation of a pair is
used here to build the stream, as a teacher would order a curriculum; the learner is never given it.

    python scripts/carc/continual_files.py --steps data/carc/carc1860_train_steps.npz --name data/carc/cont1860 --phases translation,grow mirror rotation set_color
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--steps", type=Path, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--phases", nargs="+", required=True, help="kinds of a phase joined by commas")
    parser.add_argument("--memory", type=int, default=2000)
    args = parser.parse_args()
    with np.load(args.steps) as f:
        data = {k: f[k] for k in f.files}
    kinds = np.array([str(n).split(":")[0] for n in data["primitives"]])
    task_kind = kinds[data["head"]]                              # the kind of every task
    def write(path: str, tasks: np.ndarray) -> None:
        keep = np.isin(data["task"], tasks)
        renumber = np.full(len(data["head"]), -1, dtype=np.int32)
        renumber[tasks] = np.arange(len(tasks), dtype=np.int32)
        np.savez(path, inputs=data["inputs"][keep], outputs=data["outputs"][keep], contexts=data["contexts"][keep], shapes=data["shapes"][keep],
                 context_shapes=data["context_shapes"][keep], task=renumber[data["task"][keep]], head=data["head"][tasks], primitives=data["primitives"])
        print(f"{path}: {len(tasks)} tasks, {int(keep.sum())} pairs")
    seen: list[str] = []
    for k, phase in enumerate(args.phases, 1):
        now = phase.split(",")
        write(f"{args.name}_p{k}_new.npz", np.flatnonzero(np.isin(task_kind, now)))
        if seen:
            old = np.concatenate([np.flatnonzero(data["head"] == h)[: args.memory] for h in range(len(kinds)) if kinds[h] in seen])
            write(f"{args.name}_p{k}_replay.npz", np.sort(old))
        seen += now


if __name__ == "__main__":
    main()
