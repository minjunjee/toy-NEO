#!/usr/bin/env python3
"""More examples of re-ARC training tasks from re-ARC's own generators, for a dose beyond the stored examples.

For every task in [--lo, --hi) of a re-ARC train file (names give the task), the task's generator (generators.py) is called
until `--count` new examples are found whose input and output both fit `--size` cells, that the task's verifier reproduces,
and whose input is not among the stored ones. A task gets `--seconds` at most. Written: a train file (inputs, outputs, shapes,
task, names) with these examples, numbered as in the source. The re-ARC files import only dsl, utils (matplotlib, random)
and each other; they are run from their folder on the path.

    python scripts/arc/generate_more.py --rearc /data/minjun_dev/toy-NEO/arc/re-arc --lo 100 --hi 150 --count 1000 --out data/arc/rearc16_t100to150_gen1000.npz
"""

from __future__ import annotations

import argparse
import random
import sys
import time
from pathlib import Path

import numpy as np

PAD = 10


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rearc", type=Path, required=True)
    parser.add_argument("--train", type=Path, default=Path("data/arc/rearc_train_16.npz"))
    parser.add_argument("--lo", type=int, required=True)
    parser.add_argument("--hi", type=int, required=True)
    parser.add_argument("--count", type=int, default=1000)
    parser.add_argument("--size", type=int, default=16)
    parser.add_argument("--seconds", type=float, default=60.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.rearc))
    import generators  # noqa: E402
    import verifiers  # noqa: E402
    random.seed(args.seed)
    f = np.load(args.train)
    names, task = [str(n) for n in f["names"]], f["task"]
    xs, ys, shapes, owner, report = [], [], [], [], []
    for t in range(args.lo, args.hi):
        name = names[t]
        gen, ver = getattr(generators, f"generate_{name}"), getattr(verifiers, f"verify_{name}")
        stored = {f["inputs"][i].tobytes() for i in np.flatnonzero(task == t)}
        found, start = 0, time.time()
        while found < args.count and time.time() - start < args.seconds:
            try:
                ex = gen(0, 1)
                gi, go = ex["input"], ex["output"]
                if len(gi) > args.size or len(gi[0]) > args.size or len(go) > args.size or len(go[0]) > args.size:
                    continue
                if ver(gi) != go:
                    continue
            except Exception:
                continue
            a, b = np.full((args.size, args.size), PAD, np.uint8), np.full((args.size, args.size), PAD, np.uint8)
            a[: len(gi), : len(gi[0])], b[: len(go), : len(go[0])] = np.asarray(gi), np.asarray(go)
            if a.tobytes() in stored:
                continue
            stored.add(a.tobytes())
            xs.append(a); ys.append(b); shapes.append((len(gi), len(gi[0]), len(go), len(go[0]))); owner.append(t)
            found += 1
        report.append(found)
    np.savez_compressed(args.out, inputs=np.stack(xs), outputs=np.stack(ys), shapes=np.asarray(shapes, np.uint8), task=np.asarray(owner, np.int32), names=f["names"])
    print(f"{args.out}: {len(xs)} examples; per task min {min(report)}, median {int(np.median(report))}; tasks with none {sum(r == 0 for r in report)}")


if __name__ == "__main__":
    main()
