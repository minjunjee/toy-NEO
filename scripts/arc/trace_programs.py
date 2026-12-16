#!/usr/bin/env python3
"""The solution process of re-ARC training tasks: the grids a task's program passes through on the way to its output.

re-ARC ships, for each ARC-AGI-1 training task, a straight-line program in a hand-made language of grid primitives
(verifiers.py on dsl.py). This runs the program of every task of a re-ARC train file on that task's examples, statement by
statement, and keeps the values that are grids: the input, any intermediate grid, the output. The intermediate grid kept for
an example is the last grid before the output that differs from both the input and the output and fits the canvas: the most
complete partial answer the program builds. It is a target for the solution process, a step the teacher shows.

The program files are taken from `--dsl` and run in a namespace of their own; they import nothing but typing.
Written: a train file of the same examples (inputs, outputs, shapes, task, names) with `middles` (N, S, S) and `has_middle` (N,).
The program's output is checked against the stored output; examples where it differs are dropped.

    python scripts/arc/trace_programs.py --dsl /data/minjun_dev/toy-NEO/arc/re-arc --train data/arc/rearc_train_16.npz --tasks 100 --out data/arc/rearc_process_16_first100.npz
"""

from __future__ import annotations

import argparse
import ast
from pathlib import Path

import numpy as np

PAD = 10


def is_grid(v) -> bool:
    """A grid of colours: a non-empty rectangle of integers 0 to 9 (the language also builds tuples of other numbers)."""
    return (isinstance(v, tuple) and len(v) > 0 and all(isinstance(r, tuple) and len(r) == len(v[0]) and len(r) > 0 for r in v)
            and all(isinstance(c, int) and not isinstance(c, bool) and 0 <= c <= 9 for r in v for c in r))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dsl", type=Path, required=True)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--tasks", type=int, default=100)
    parser.add_argument("--per-task", type=int, default=100)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    namespace: dict = {}
    exec(compile((args.dsl / "dsl.py").read_text(), str(args.dsl / "dsl.py"), "exec"), namespace)
    programs = {node.name[len("verify_"):]: node for node in ast.parse((args.dsl / "verifiers.py").read_text()).body
                if isinstance(node, ast.FunctionDef) and node.name.startswith("verify_")}
    with np.load(args.train) as f:
        inputs, outputs, shapes, task, names = f["inputs"], f["outputs"], f["shapes"], f["task"], [str(n) for n in f["names"]]
    size = inputs.shape[-1]
    keep, middles, has_middle = [], [], []
    stats = {"examples": 0, "matched": 0, "with_middle": 0, "tasks_with_middle": 0}
    for t in range(min(args.tasks, len(names))):
        body = programs[names[t]].body
        rows = np.flatnonzero(task == t)[: args.per_task]
        any_middle = False
        for i in rows:
            h, w, ho, wo = (int(v) for v in shapes[i])
            grid = tuple(tuple(int(c) for c in r) for r in inputs[i, :h, :w])
            scope = dict(namespace)
            scope["I"] = grid
            seen = [grid]
            result = None
            try:
                for statement in body:
                    if isinstance(statement, ast.Return):
                        result = eval(compile(ast.Expression(statement.value), "<return>", "eval"), scope)
                        break
                    exec(compile(ast.Module([statement], type_ignores=[]), "<step>", "exec"), scope)
                    if isinstance(statement, ast.Assign):
                        value = scope[statement.targets[0].id]
                        if is_grid(value):
                            seen.append(value)
            except Exception:
                result = None
            stats["examples"] += 1
            target = tuple(tuple(int(c) for c in r) for r in outputs[i, :ho, :wo])
            if result != target:
                continue
            stats["matched"] += 1
            middle = None
            for value in reversed(seen[1:]):
                if value != target and value != grid and len(value) <= size and len(value[0]) <= size:
                    middle = value
                    break
            canvas = np.full((size, size), PAD, dtype=np.uint8)
            if middle is not None:
                m = np.asarray(middle, dtype=np.uint8)
                canvas[: m.shape[0], : m.shape[1]] = m
                stats["with_middle"] += 1
                any_middle = True
            keep.append(i)
            middles.append(canvas)
            has_middle.append(middle is not None)
        stats["tasks_with_middle"] += int(any_middle)
    keep = np.asarray(keep)
    np.savez_compressed(args.out, inputs=inputs[keep], outputs=outputs[keep], shapes=shapes[keep], task=task[keep], names=np.asarray(names),
                        middles=np.stack(middles), has_middle=np.asarray(has_middle))
    print(f"{args.out}: {stats}")


if __name__ == "__main__":
    main()
