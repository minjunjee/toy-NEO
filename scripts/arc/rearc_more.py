"""More re-ARC examples for chosen tasks, from the re-ARC generators (verified by the re-ARC verifiers), kept when both grids fit
16x16 and have the same size. Written in the format of data/arc/rearc_train_16.npz (inputs, outputs, shapes, task, names), with task
ids following the order of --names so that they can be matched to the original file by name.

    python scripts/arc/rearc_more.py --source /data/minjun_dev/toy-NEO/arc/re-arc --names-from data/arc/rearc_train_16.npz \
        --tasks 174 157 --per-task 2000 --out data/arc/rearc16_more.npz
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

S, PAD = 16, 10


def work(job):
    source, key, want, seed, budget = job
    sys.path.insert(0, source)
    import random
    import generators
    import verifiers
    random.seed(seed)
    gen, ver = getattr(generators, f"generate_{key}"), getattr(verifiers, f"verify_{key}")
    xs, ys, seen = [], [], set()
    t0 = time.time(); tries = 0
    while len(xs) < want and time.time() - t0 < budget:
        tries += 1
        try:
            ex = gen(0, 1)
            gi, go = ex["input"], ex["output"]
            if len(gi) > S or len(gi[0]) > S or len(go) != len(gi) or len(go[0]) != len(gi[0]):
                continue
            h = hash(gi)
            if h in seen or gi == go:
                continue
            if ver(gi) != go:
                continue
        except Exception:
            continue
        seen.add(h)
        a = np.full((S, S), PAD, dtype=np.uint8); b = np.full((S, S), PAD, dtype=np.uint8)
        a[: len(gi), : len(gi[0])] = np.array(gi, dtype=np.uint8); b[: len(go), : len(go[0])] = np.array(go, dtype=np.uint8)
        xs.append(a); ys.append(b)
    return key, np.array(xs).reshape(-1, S, S), np.array(ys).reshape(-1, S, S), tries


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", required=True)
    p.add_argument("--names-from", type=Path, required=True)
    p.add_argument("--tasks", type=int, nargs="+", required=True, help="task ids of the names file")
    p.add_argument("--per-task", type=int, default=2000)
    p.add_argument("--workers-per-task", type=int, default=4)
    p.add_argument("--budget", type=float, default=600.0, help="seconds per worker")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    with np.load(args.names_from) as f:
        names = [str(n) for n in f["names"]]
    jobs = [(args.source, names[t], args.per_task // args.workers_per_task + 1, 1000 * t + w, args.budget) for t in args.tasks for w in range(args.workers_per_task)]
    with mp.Pool(min(len(jobs), 128)) as pool:
        res = pool.map(work, jobs, chunksize=1)
    xs, ys, ts = [], [], []
    for t in args.tasks:
        got = [r for r in res if r[0] == names[t]]
        x = np.concatenate([r[1] for r in got]); y = np.concatenate([r[2] for r in got])
        _, first = np.unique(x.reshape(len(x), -1), axis=0, return_index=True)       # the same input from two workers kept once
        x, y = x[np.sort(first)][: args.per_task], y[np.sort(first)][: args.per_task]
        xs.append(x); ys.append(y); ts.append(np.full(len(x), t, dtype=np.int32))
        print(t, names[t], "kept", len(x), "tries", sum(r[3] for r in got), flush=True)
    x, y, task = np.concatenate(xs), np.concatenate(ys), np.concatenate(ts)
    shapes = np.array([[(a != PAD).any(1).sum(), (a != PAD).any(0).sum(), (b != PAD).any(1).sum(), (b != PAD).any(0).sum()] for a, b in zip(x, y)], dtype=np.uint8)
    np.savez_compressed(args.out, inputs=x, outputs=y, shapes=shapes, task=task, names=np.array(names))
    print("saved", args.out, x.shape, flush=True)


if __name__ == "__main__":
    main()
