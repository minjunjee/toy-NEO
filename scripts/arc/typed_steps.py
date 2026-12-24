#!/usr/bin/env python3
"""Steps of typed form from the re-ARC solution programs, with their values: the training data of a step model whose state is
grids, selections and small values (docs/reports/2026-12-16-arc-typed-state-design.md).

Each solution program (verifiers.py on dsl.py) is run statement by statement on examples of its task, as scripts/arc/trace_memory.py
does. A statement that makes a grid, a selection (cells: an index set or an object) or a small value (an integer, a truth value, a
pair of integers) is a step; sets of objects and functions are not kept, so a step that reads one has its computation written out
inside its operation (phase A of the design; sets become steps of their own in phase B). A step's operation is its expression with
what is not kept written out and every kept value replaced by its kind and a slot number, counted per kind in the order the values
first appear reading left to right (hconcat(<grid0>, <grid0>) and hconcat(<grid0>, <grid1>) are different operations); the operation
is the step's code. A step reads only the kept values its expression names, the task's input grid among them when it is named, and
slot i of a kind holds the value named i-th.

Types: select (makes cells), query (makes a small value), transform (makes a grid). A step is kept when it reads at most two grids,
two selections and two small values, every grid is at most 16 by 16, and small values fit [-16, 31]. Written to --out:
  type (N,) 0 select, 1 query, 2 transform; op (N,) index into ops; task (N,), example (N,), place (N,) the step's index in its program
  grids (N,2,16,16) the grids it reads, 10 outside a grid and in an empty slot; masks (N,2,16,16) selections as layers (0 not selected,
  colour + 1 on an object's cells, 11 on an index set's cells); smalls (N,2,2) tokens, value + 16, 48 empty
  out_grid (N,16,16), out_mask (N,16,16), out_small (N,2)
  ops (O,) operation text, op_type (O,)

    python scripts/arc/typed_steps.py --dsl /data/minjun_dev/toy-NEO/arc/re-arc --train data/arc/rearc_train_30.npz --per-task 300 --out data/arc/typed_steps16_v2.npz
"""
from __future__ import annotations

import argparse
import ast
import copy
import sys
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from trace_memory import kind_of  # noqa: E402

SOURCE: dict = {}
KEPT = {"grid", "cells", "small"}
TYPE = {"cells": 0, "small": 1, "grid": 2}
S, PAD, EMPTY, LO, HI = 16, 10, 48, -16, 31


def kind(v) -> str:
    """trace_memory.kind_of, except that a grid of at most 2 by 2 is a grid: kind_of calls a rectangle of integer rows that small a
    small value, and a small value of rows does not fit the small-value tokens, so such grids and every step on them were lost."""
    k = kind_of(v)
    if k == "small" and isinstance(v, tuple) and len(v) and all(isinstance(r, tuple) for r in v):
        return "grid"
    return k


def grid_array(v) -> np.ndarray | None:
    h, w = len(v), len(v[0])
    if h > S or w > S:
        return None
    b = np.array(v, dtype=np.int64)
    if b.min() < 0 or b.max() > 9:
        return None
    a = np.full((S, S), PAD, dtype=np.uint8)
    a[:h, :w] = b
    return a


def mask_array(v) -> np.ndarray | None:
    """A selection as a layer: 0 not selected, colour + 1 on the cells of an object, 11 on the cells of an index set."""
    a = np.zeros((S, S), dtype=np.uint8)
    for e in v:
        coloured = isinstance(e[1], tuple)                    # an object is a set of (colour, (i, j))
        i, j = e[1] if coloured else e
        if not (isinstance(i, int) and isinstance(j, int) and 0 <= i < S and 0 <= j < S):
            return None
        if coloured and not (isinstance(e[0], int) and 0 <= e[0] <= 9):
            return None
        a[i, j] = e[0] + 1 if coloured else 11
    return a


def small_tokens(v) -> np.ndarray | None:
    vals = [int(v)] if isinstance(v, (bool, int)) else [int(e) for e in v] if isinstance(v, tuple) and len(v) <= 2 and all(isinstance(e, int) for e in v) else None
    if vals is None or not all(LO <= x <= HI for x in vals):
        return None
    out = np.full(2, EMPTY, dtype=np.uint8)
    out[: len(vals)] = [x - LO for x in vals]
    return out


def run_program(name: str, grid):
    """Runs a solution program statement by statement on a grid. Returns the kind of every value, the expression that made it, the
    values, the assigned names in order and the name the program returns; None when the program raises."""
    namespace: dict = {}
    exec(compile(SOURCE["dsl"], "dsl.py", "exec"), namespace)
    scope = dict(namespace)
    scope["I"] = grid
    kinds, made, values, order, ret = {"I": "grid"}, {}, {"I": grid}, [], None
    try:
        for statement in ast.parse(SOURCE["programs"][name]).body[0].body:
            if isinstance(statement, ast.Return):
                ret = statement.value.id if isinstance(statement.value, ast.Name) else None
                break
            exec(compile(ast.Module([statement], type_ignores=[]), "<step>", "exec"), scope)
            if isinstance(statement, ast.Assign):
                var = statement.targets[0].id
                kinds[var], made[var], values[var] = kind(scope[var]), statement.value, scope[var]
                order.append(var)
    except Exception:
        return None
    return kinds, made, values, order, ret


def expand(node, kinds: dict, made: dict):
    """A step's operation and the kept values it reads, from one left-to-right pass over the expression. A value that is not
    kept is written out as the expression that made it. A kept value becomes its kind and a slot number; slots are counted per
    kind in the order values first appear, so hconcat(x1, x1) is hconcat(<grid0>, <grid0>) and hconcat(x1, x2) is
    hconcat(<grid0>, <grid1>), and slot i of a kind always holds the value the operation names i-th."""
    slots: dict = {"grid": [], "cells": [], "small": []}

    class Expand(ast.NodeTransformer):
        def visit_Name(self, n):
            if n.id not in kinds:
                return n
            if n.id == "I" or kinds[n.id] in KEPT:
                k = kinds[n.id]
                if n.id not in slots[k]:
                    slots[k].append(n.id)
                return ast.Name(id=f"<{k}{slots[k].index(n.id)}>", ctx=ast.Load())
            return self.visit(copy.deepcopy(made[n.id]))

    return ast.unparse(Expand().visit(copy.deepcopy(node))), slots


def encode_step(var: str, kinds: dict, made: dict, values: dict):
    """The step that makes var as arrays: (type, operation, slots, grids, masks, smalls, out_grid, out_mask, out_small); None when
    var is not kept or a value does not fit the encoding."""
    kind = kinds[var]
    if kind not in KEPT:
        return None
    text, slots = expand(made[var], kinds, made)
    g, c, s = slots["grid"], slots["cells"], slots["small"]
    if len(g) > 2 or len(c) > 2 or len(s) > 2:
        return None
    grids = np.full((2, S, S), PAD, dtype=np.uint8); masks = np.zeros((2, S, S), dtype=np.uint8); smalls = np.full((2, 2), EMPTY, dtype=np.uint8)
    ok = True
    for i, u in enumerate(g):
        a = grid_array(values[u]); ok &= a is not None
        if a is not None:
            grids[i] = a
    for i, u in enumerate(c):
        a = mask_array(values[u]); ok &= a is not None
        if a is not None:
            masks[i] = a
    for i, u in enumerate(s):
        a = small_tokens(values[u]); ok &= a is not None
        if a is not None:
            smalls[i] = a
    out_grid = np.full((S, S), PAD, dtype=np.uint8); out_mask = np.zeros((S, S), dtype=np.uint8); out_small = np.full(2, EMPTY, dtype=np.uint8)
    if kind == "grid":
        a = grid_array(values[var]); ok &= a is not None
        if a is not None:
            out_grid = a
    elif kind == "cells":
        a = mask_array(values[var]); ok &= a is not None
        if a is not None:
            out_mask = a
    else:
        a = small_tokens(values[var]); ok &= a is not None
        if a is not None:
            out_small = a
    if not ok:
        return None
    return (TYPE[kind], text, slots, grids, masks, smalls, out_grid, out_mask, out_small)


def trace(job):
    name, t, e, grid = job
    run = run_program(name, grid)
    if run is None:
        return []
    kinds, made, values, order, _ = run
    rows = []
    for place, var in enumerate(order):
        try:
            step = encode_step(var, kinds, made, values)
        except Exception:                        # a value this encoding cannot hold
            step = None
        if step is not None:
            typ, text, _, *arrays = step
            rows.append((typ, text, t, e, place, *arrays))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dsl", type=Path, required=True)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--per-task", type=int, default=60)
    parser.add_argument("--processes", type=int, default=96)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    text = (args.dsl / "verifiers.py").read_text()
    SOURCE["dsl"] = (args.dsl / "dsl.py").read_text()
    SOURCE["programs"] = {node.name[7:]: ast.get_source_segment(text, node) for node in ast.parse(text).body if isinstance(node, ast.FunctionDef) and node.name.startswith("verify_")}
    with np.load(args.train) as f:
        inputs, shapes, task, names = f["inputs"], f["shapes"], f["task"], [str(n) for n in f["names"]]
    jobs = []
    for t, name in enumerate(names):
        if name not in SOURCE["programs"]:
            continue
        picked = [i for i in np.flatnonzero(task == t) if shapes[i][0] <= S and shapes[i][1] <= S][: args.per_task]
        for e, i in enumerate(picked):
            h, w = int(shapes[i][0]), int(shapes[i][1])
            jobs.append((name, t, e, tuple(tuple(int(c) for c in r) for r in inputs[i, :h, :w])))
    with Pool(args.processes) as pool:
        results = pool.map(trace, jobs, chunksize=8)
    rows = [r for rs in results for r in rs]
    ops = sorted({(r[0], r[1]) for r in rows}, key=lambda v: (v[0], v[1]))
    index = {o: i for i, o in enumerate(ops)}
    out = {
        "type": np.array([r[0] for r in rows], dtype=np.uint8), "op": np.array([index[(r[0], r[1])] for r in rows], dtype=np.int32),
        "task": np.array([r[2] for r in rows], dtype=np.int32), "example": np.array([r[3] for r in rows], dtype=np.int32), "place": np.array([r[4] for r in rows], dtype=np.int16),
        "grids": np.stack([r[5] for r in rows]), "masks": np.stack([r[6] for r in rows]), "smalls": np.stack([r[7] for r in rows]),
        "out_grid": np.stack([r[8] for r in rows]), "out_mask": np.stack([r[9] for r in rows]), "out_small": np.stack([r[10] for r in rows]),
        "ops": np.array([o[1] for o in ops]), "op_type": np.array([o[0] for o in ops], dtype=np.uint8), "names": np.array(names),
    }
    np.savez_compressed(args.out, **out)
    kinds = Counter(int(x) for x in out["type"])
    tasks_with = {k: len({int(t) for t, ty in zip(out["task"], out["type"]) if ty == k}) for k in kinds}
    print(f"{len(jobs)} examples run, {len(rows)} steps kept: select {kinds[0]}, query {kinds[1]}, transform {kinds[2]}; "
          f"tasks with a step of each type {tasks_with}; operations {len(ops)} (select {sum(1 for o in ops if o[0] == 0)}, query {sum(1 for o in ops if o[0] == 1)}, transform {sum(1 for o in ops if o[0] == 2)})")


if __name__ == "__main__":
    main()
