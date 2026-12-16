#!/usr/bin/env python3
"""Training steps of Phase B (scripts/arc/typed_plan.py) from the re-ARC solution programs.

Every re-ARC example is planned. Rows, one per learned step:
  ordinary steps (role 0) as in Phase A, but a list of objects is a register, so an operation reads selections a list step made
  per-object steps (role 1): the function of sfilter, apply, argmax, argmin, extract, valmax or valmin on one object of the list;
      at most --per-object objects a node and example, drawn at random
  next-object steps (role 2, type 3): the split's registers, the cells already taken (a binary layer, "done") and the next object
      in list order as a selection layer, or an empty layer after the last; at most --per-split positions a split and example,
      the last one always among them
Fields as typed_steps.py, plus done (N,16,16) and role (N,). Types 0 select, 1 query, 2 transform, 3 next object.

Printed: plans accepted and why the others were not; objects per list; operations by type and the share of operations and of rows
that one task alone has.

    python scripts/arc/typed_steps_b.py --train data/arc/rearc_train_30.npz --per-task 300 --out data/arc/typed_steps16_b.npz
"""
from __future__ import annotations

import argparse
import ast
import random
import sys
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import typed_steps  # noqa: E402
from typed_plan import OBJ, SPLIT, Plan, Unsupported, encode_value, inputs  # noqa: E402
from typed_steps import EMPTY, PAD, S, mask_array  # noqa: E402

ARGS: dict = {}


def trace_b(job):
    name, t, e, grid = job
    try:
        plan = Plan(typed_steps.SOURCE["programs"][name], grid, load_constants=typed_steps.SOURCE.get("load_constants", False))
    except Unsupported as x:
        return [], str(x), []
    except Exception:
        return [], "program raises", []
    rng = random.Random(t * 100003 + e)
    rows, sizes = [], []
    empty_grid = np.full((S, S), PAD, dtype=np.uint8); empty_mask = np.zeros((S, S), dtype=np.uint8); empty_small = np.full(2, EMPTY, dtype=np.uint8)

    def value_of(u, k):
        return encode_value(plan.values[u], k)

    for place, entry in enumerate(plan.nodes):
        try:
            op = plan.operation(entry)
        except Unsupported:
            continue
        if op is None:
            continue
        typ, text, slots = op
        try:
            if entry["op"] == "A":
                x = inputs(slots, value_of)
                out = encode_value(plan.values[entry["var"]], plan.kinds[entry["var"]])
                if x is None or out is None:
                    continue
                o = [empty_grid, empty_mask, empty_small]; o[{2: 0, 0: 1, 1: 2}[typ]] = out
                rows.append((typ, text, t, e, place, *x, empty_mask, *o, 0))
            elif entry["op"] == "split":
                x = inputs(slots, value_of)
                objs = plan.lists[entry["var"]]
                layers = [mask_array(ob) for ob in objs]
                if x is None or any(a is None for a in layers):
                    continue
                sizes.append(len(objs))
                where = list(range(len(objs)))
                rng.shuffle(where)
                for k in sorted(where[: ARGS["per_split"] - 1] + [len(objs)]):
                    done = np.zeros((S, S), dtype=np.uint8)
                    for a in layers[:k]:
                        done |= (a != 0).astype(np.uint8)
                    target = layers[k] if k < len(objs) else empty_mask
                    rows.append((SPLIT, text, t, e, place, *x, done, empty_grid, target, empty_small, 2))
            else:
                objs, vals = plan.lists[entry["src"]], entry["vals"]
                which = list(range(len(objs)))
                rng.shuffle(which)
                for j in which[: ARGS["per_object"]]:
                    x = inputs(slots, lambda u, k: mask_array(objs[j]) if u == OBJ else value_of(u, k))
                    out = encode_value(vals[j], "cells" if typ == 0 else "small")
                    if x is None or out is None:
                        continue
                    o = [empty_grid, empty_mask, empty_small]; o[{2: 0, 0: 1, 1: 2}[typ]] = out
                    rows.append((typ, text, t, e, place, *x, empty_mask, *o, 1))
        except Exception:                                # a value this encoding cannot hold
            continue
    return rows, None, sizes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dsl", type=Path, default=Path("/data/minjun_dev/toy-NEO/arc/re-arc"))
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--per-task", type=int, default=300)
    parser.add_argument("--per-object", type=int, default=8)
    parser.add_argument("--per-split", type=int, default=8)
    parser.add_argument("--processes", type=int, default=200)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--load-constants", action="store_true", help="numeric and direction constants are small values made by steps of their own")
    args = parser.parse_args()
    typed_steps.SOURCE["load_constants"] = args.load_constants
    ARGS.update(per_object=args.per_object, per_split=args.per_split)
    text = (args.dsl / "verifiers.py").read_text()
    typed_steps.SOURCE["dsl"] = (args.dsl / "dsl.py").read_text()
    typed_steps.SOURCE["programs"] = {node.name[7:]: ast.get_source_segment(text, node) for node in ast.parse(text).body if isinstance(node, ast.FunctionDef) and node.name.startswith("verify_")}
    with np.load(args.train) as f:
        inputs_, shapes, task, names = f["inputs"], f["shapes"], f["task"], [str(n) for n in f["names"]]
    jobs = []
    for t, name in enumerate(names):
        if name not in typed_steps.SOURCE["programs"]:
            continue
        picked = [i for i in np.flatnonzero(task == t) if shapes[i][0] <= S and shapes[i][1] <= S][: args.per_task]
        for e, i in enumerate(picked):
            h, w = int(shapes[i][0]), int(shapes[i][1])
            jobs.append((name, t, e, tuple(tuple(int(c) for c in r) for r in inputs_[i, :h, :w])))
    with Pool(args.processes) as pool:
        results = pool.map(trace_b, jobs, chunksize=4)
    rows = [r for rs, _, _ in results for r in rs]
    why = Counter(w for _, w, _ in results if w is not None)
    sizes = [s for _, _, ss in results for s in ss]
    ops = sorted({(r[0], r[1]) for r in rows})
    index = {o: i for i, o in enumerate(ops)}
    out = {
        "type": np.array([r[0] for r in rows], dtype=np.uint8), "op": np.array([index[(r[0], r[1])] for r in rows], dtype=np.int32),
        "task": np.array([r[2] for r in rows], dtype=np.int32), "example": np.array([r[3] for r in rows], dtype=np.int32), "place": np.array([r[4] for r in rows], dtype=np.int16),
        "grids": np.stack([r[5] for r in rows]), "masks": np.stack([r[6] for r in rows]), "smalls": np.stack([r[7] for r in rows]), "done": np.stack([r[8] for r in rows]),
        "out_grid": np.stack([r[9] for r in rows]), "out_mask": np.stack([r[10] for r in rows]), "out_small": np.stack([r[11] for r in rows]),
        "role": np.array([r[12] for r in rows], dtype=np.uint8),
        "ops": np.array([o[1] for o in ops]), "op_type": np.array([o[0] for o in ops], dtype=np.uint8), "names": np.array(names),
    }
    np.savez_compressed(args.out, **out)
    tasks_of = defaultdict(set)
    for o, t in zip(out["op"], out["task"]):
        tasks_of[int(o)].add(int(t))
    one = np.array([len(tasks_of[o]) == 1 for o in range(len(ops))])
    names_t = {0: "select", 1: "query", 2: "transform", 3: "next object"}
    print(f"{len(jobs)} examples planned: accepted {len(jobs) - sum(why.values())}; not accepted {dict(why.most_common(12))}")
    print(f"rows {len(rows)}: " + ", ".join(f"{names_t[k]} {int((out['type'] == k).sum())}" for k in range(4)) + f"; by role ordinary {int((out['role'] == 0).sum())}, per-object {int((out['role'] == 1).sum())}, next object {int((out['role'] == 2).sum())}")
    if sizes:
        q = np.percentile(sizes, [50, 90, 99, 100])
        print(f"objects per list: {len(sizes)} lists, median {q[0]:.0f}, 90% {q[1]:.0f}, 99% {q[2]:.0f}, max {q[3]:.0f}; empty lists {sum(1 for s in sizes if s == 0)}")
    print(f"operations {len(ops)}: " + ", ".join(f"{names_t[k]} {int((out['op_type'] == k).sum())}" for k in range(4))
          + f"; used by one task {int(one.sum())} ({100 * one.mean():.1f}%), rows on such operations {100 * one[out['op']].mean():.1f}%")


if __name__ == "__main__":
    main()
