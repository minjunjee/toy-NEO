#!/usr/bin/env python3
"""Write the train file of a sleep: the demonstration pairs of tasks from an ARC task file, in the format of the re-ARC
train file, so they can be mixed with replayed training tasks (data `arc_tasks` with several train files).

Only the demonstration pairs are written; test inputs and answers are never read. With `--failed` and the detail file of a
frozen evaluation (scripts/arc/evaluate.py --detail), only tasks that failed a check that needs no answers are kept:
`verify` (some demonstration pair is not reproduced from the code of the task's other pairs) or `fit_demo` (not all are
reproduced by the fitted code).

With `--every k --offsets a,b` only the tasks whose position in the file leaves remainder a or b modulo k are kept, the
block of a first, then the block of b: a stream that has met block a and then block b. A table grown for the first block
then lines up with the first rows of a table for both (scripts/arc/grow_table.py --keep).

    python scripts/arc/sleep_data.py --tasks data/arc/arc_evaluation_16.npz --out data/arc/sleep_evaluation_16.npz
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

PAD = 10


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--failed", type=Path, help="detail file of a frozen evaluation of the same task file")
    parser.add_argument("--check", choices=("verify", "fit_demo"), default="verify")
    parser.add_argument("--every", type=int, help="keep only the tasks at positions with the remainders --offsets modulo this")
    parser.add_argument("--offsets", default="0", help="with --every: remainders to keep, comma separated, in the order the blocks are written")
    args = parser.parse_args()
    with np.load(args.tasks) as f:
        x, y, task, names = f["demo_inputs"], f["demo_outputs"], f["demo_task"].astype(np.int64), f["names"]
    keep = np.ones(len(names), dtype=bool)
    if args.failed:
        detail = json.loads(args.failed.read_text())["detail"]
        if detail["names"] != [str(n) for n in names[: len(detail["names"])]]:
            raise ValueError("the detail file is of another task file")
        keep[: len(detail["names"])] = ~np.asarray(detail[args.check], dtype=bool)
    blocks = [int(o) for o in args.offsets.split(",")] if args.every else [0]
    order = np.array([t for o in blocks for t in range(len(names)) if keep[t] and t % (args.every or 1) == o], dtype=np.int64)
    renumber = np.full(len(names), -1, dtype=np.int64)
    renumber[order] = np.arange(len(order))
    rows = np.flatnonzero(renumber[task] >= 0)
    rows = rows[np.argsort(renumber[task[rows]], kind="stable")]
    shape = lambda grids: np.stack([(grids[:, :, 0] != PAD).sum(axis=1), (grids[:, 0, :] != PAD).sum(axis=1)], axis=1)  # noqa: E731
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, inputs=x[rows], outputs=y[rows], shapes=np.concatenate([shape(x[rows]), shape(y[rows])], axis=1).astype(np.uint8),
                        task=renumber[task[rows]].astype(np.int32), names=names[order])
    print(f"{args.out}: {len(order)} of {len(names)} tasks, {len(rows)} pairs")


if __name__ == "__main__":
    main()
