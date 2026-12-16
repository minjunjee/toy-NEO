#!/usr/bin/env python3
"""One-step pairs from the solution programs of re-ARC: the grid-to-grid steps a task's program takes.

re-ARC ships, for each ARC-AGI-1 training task, a straight-line program in a hand-made language of grid primitives
(verifiers.py on dsl.py). This runs the program of every task of a re-ARC train file on that task's examples, statement by
statement, and follows where every value comes from. A value that is a grid of colours is a state. A statement that makes a
grid B is a step from grid A when every grid B depends on, directly or through values that are not grids, is A alone (and
constants): then B is a function of A. Such a step is written as a pair (A, B). Steps whose grid depends on two grids (the input
and a canvas, say) are counted but not written.

Every step is a pseudo-task of its own: all the examples of a task give pairs of the same step. A step is named by its task and
the variable it assigns, and labelled by the primitives its computation calls from A: the function of the statement that makes
B (its head) and every primitive called on the way from A.

Written: a train file (inputs, outputs, shapes, task, names) where task numbers the steps; with `head` (the head primitive of
every step, as an index into `primitives`), `source_task` (the re-ARC task of the step), `position` (how many steps of the same
task come before it), `chain` (whether the step lies on a chain of one-source steps from the task's input to its output). The
program's output is checked against the stored output; examples where it differs are dropped.

    python scripts/arc/trace_steps.py --dsl /data/minjun_dev/toy-NEO/arc/re-arc --train data/arc/rearc_train_16.npz --out data/arc/steps16.npz
"""

from __future__ import annotations

import argparse
import ast
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

PAD = 10


def is_grid(v) -> bool:
    return (isinstance(v, tuple) and len(v) > 0 and all(isinstance(r, tuple) and len(r) == len(v[0]) and len(r) > 0 for r in v)
            and all(isinstance(c, int) and not isinstance(c, bool) and 0 <= c <= 9 for r in v for c in r))


def render(v, base):
    """An index set, an object or a set of objects drawn as a grid of the input's size (index sets take the input's colours,
    cells outside are padding); None for anything else or an empty set."""
    if not isinstance(v, frozenset) or len(v) == 0:
        return None
    h, w = len(base), len(base[0])
    cells = {}
    items = list(v)
    try:
        if all(isinstance(e, frozenset) for e in items):                    # a set of objects or of index sets
            for o in items:
                for e in o:
                    if isinstance(e, tuple) and len(e) == 2 and isinstance(e[1], tuple):
                        cells[e[1]] = e[0]
                    elif isinstance(e, tuple) and len(e) == 2 and isinstance(e[0], int):
                        cells[e] = base[e[0]][e[1]] if 0 <= e[0] < h and 0 <= e[1] < w else None
        elif all(isinstance(e, tuple) and len(e) == 2 and isinstance(e[1], tuple) for e in items):      # an object
            for c, ij in items:
                cells[ij] = c
        elif all(isinstance(e, tuple) and len(e) == 2 and all(isinstance(x, int) and not isinstance(x, bool) for x in e) for e in items):
            for i, j in items:                                              # an index set
                cells[(i, j)] = base[i][j] if 0 <= i < h and 0 <= j < w else None
        else:
            return None
    except Exception:
        return None
    grid = [[PAD] * w for _ in range(h)]
    any_cell = False
    for (i, j), c in cells.items():
        if isinstance(i, int) and isinstance(j, int) and 0 <= i < h and 0 <= j < w and isinstance(c, int) and 0 <= c <= 9:
            grid[i][j] = c
            any_cell = True
    return tuple(tuple(r) for r in grid) if any_cell else None


def names_in(node) -> set[str]:
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}


def calls_in(node) -> list[str]:
    return [n.func.id for n in ast.walk(node) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dsl", type=Path, required=True)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--per-task", type=int, default=200)
    parser.add_argument("--min-pairs", type=int, default=8)
    parser.add_argument("--context", action="store_true", help="keep steps whose grid depends on the input and at most one other grid, "
                        "and write the task's input as the context of every pair (contexts); otherwise one-source steps only")
    parser.add_argument("--typed", action="store_true", help="with --context: index sets, objects and sets of objects are states too, "
                        "drawn as grids of the input's size (render)")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    namespace: dict = {}
    exec(compile((args.dsl / "dsl.py").read_text(), str(args.dsl / "dsl.py"), "exec"), namespace)
    primitives_known = {k for k, v in namespace.items() if callable(v)}
    programs = {node.name[len("verify_"):]: node for node in ast.parse((args.dsl / "verifiers.py").read_text()).body
                if isinstance(node, ast.FunctionDef) and node.name.startswith("verify_")}
    with np.load(args.train) as f:
        inputs, outputs, shapes, task, names = f["inputs"], f["outputs"], f["shapes"], f["task"], [str(n) for n in f["names"]]
    size = inputs.shape[-1]
    pairs = defaultdict(list)            # (task, variable) -> [(A, B)]
    info: dict = {}                      # (task, variable) -> (head, calls, position, chain)
    stats = Counter()
    for t in range(len(names)):
        body = programs[names[t]].body
        rows = np.flatnonzero(task == t)[: args.per_task]
        for i in rows:
            h, w, ho, wo = (int(v) for v in shapes[i])
            grid = tuple(tuple(int(c) for c in r) for r in inputs[i, :h, :w])
            scope = dict(namespace)
            scope["I"] = grid
            sources = {"I": {"I"}}       # for every variable: the grid variables it comes from (itself if it is a grid)
            calls = {"I": []}            # the primitives called on the way from its sources
            grids = {"I": True}
            ok = True
            steps = []
            try:
                for statement in body:
                    if isinstance(statement, ast.Return):
                        result = eval(compile(ast.Expression(statement.value), "<return>", "eval"), scope)
                        out_name = statement.value.id if isinstance(statement.value, ast.Name) else None
                        break
                    exec(compile(ast.Module([statement], type_ignores=[]), "<step>", "exec"), scope)
                    if not isinstance(statement, ast.Assign):
                        continue
                    var = statement.targets[0].id
                    used = [n for n in names_in(statement.value) if n in sources]
                    src = set().union(*(sources[n] for n in used)) if used else set()
                    path = calls_in(statement.value) + [c for n in used if not grids[n] for c in calls[n]]
                    value = scope[var]
                    rendered = False
                    if args.typed and not is_grid(value):
                        drawn = render(value, grid)
                        if drawn is not None and max(len(drawn), len(drawn[0])) <= size:
                            value, rendered = drawn, True
                    if is_grid(value) or rendered:
                        grids[var] = True
                        head = statement.value.func.id if isinstance(statement.value, ast.Call) and isinstance(statement.value.func, ast.Name) else "?"
                        steps.append((var, frozenset(src), head, [c for c in path if c in primitives_known], value))
                        sources[var] = {var}
                        calls[var] = []
                    else:
                        grids[var] = False
                        sources[var] = src
                        calls[var] = path
            except Exception:
                ok = False
            stats["examples"] += 1
            target = tuple(tuple(int(c) for c in r) for r in outputs[i, :ho, :wo])
            if not ok or result != target:
                continue
            stats["matched"] += 1
            values = {"I": grid}
            for var, src, head, path, value in steps:
                values[var] = value
            # steps that read the input and at most one other grid, and whether they chain from I to the output
            two = {}
            for var, src, _, _, _ in steps:
                rest = set(src) - {"I"}
                if len(rest) <= 1:
                    two[var] = next(iter(rest)) if rest else "I"
            node2, length2, chain2 = out_name, 0, set()
            while node2 in two:
                chain2.add(node2)
                node2, length2 = two[node2], length2 + 1
            if node2 == "I":
                stats[f"examples chaining through input-and-one steps, length {min(length2, 6)}"] += 1
            # one-source steps, and whether they chain from I to the output
            one = {var: next(iter(src)) for var, src, _, _, _ in steps if len(src) == 1}
            chain, node = set(), out_name
            while node in one:
                chain.add(node)
                node = one[node]
            on_chain = node == "I"
            for position, (var, src, head, path, value) in enumerate(steps):
                if args.context:
                    rest = set(src) - {"I"}
                    if len(rest) > 1:
                        stats["steps with two or more source grids besides the input"] += 1
                        continue
                    a = values[next(iter(rest))] if rest else grid
                    if a == value:
                        stats["steps that change nothing"] += 1
                        continue
                    if max(len(a), len(a[0]), len(value), len(value[0])) > size:
                        stats["steps too large"] += 1
                        continue
                    stats["input-and-one steps"] += 1
                    pairs[(t, var)].append((a, value, grid))
                    info[(t, var)] = (head, path, position, node2 == "I" and var in chain2)
                    continue
                if len(src) != 1:
                    stats["steps with two or more source grids"] += 1
                    if len(src) == 2 and "I" in src:
                        stats["  of them: the input and one other grid"] += 1
                    continue
                a = values[next(iter(src))]
                if a == value:
                    stats["steps that change nothing"] += 1
                    continue
                if max(len(a), len(a[0]), len(value), len(value[0])) > size:
                    stats["steps too large"] += 1
                    continue
                stats["one-source steps"] += 1
                pairs[(t, var)].append((a, value))
                info[(t, var)] = (head, path, position, on_chain and var in chain)
    keep = [k for k, v in pairs.items() if len(v) >= args.min_pairs]
    heads = sorted({info[k][0] for k in keep})
    xs, ys, sh, owner, head_of, source_task, positions, chains, step_names = [], [], [], [], [], [], [], [], []
    ctx, ctx_shapes = [], []
    for s, k in enumerate(sorted(keep)):
        head, path, position, on_chain = info[k]
        step_names.append(f"{names[k[0]]}:{k[1]}")
        head_of.append(heads.index(head)); source_task.append(k[0]); positions.append(position); chains.append(on_chain)
        for item in pairs[k]:
            a, b = item[0], item[1]
            ca, cb = np.full((size, size), PAD, np.uint8), np.full((size, size), PAD, np.uint8)
            ca[: len(a), : len(a[0])], cb[: len(b), : len(b[0])] = np.asarray(a), np.asarray(b)
            xs.append(ca); ys.append(cb); sh.append((len(a), len(a[0]), len(b), len(b[0]))); owner.append(s)
            if args.context:
                g = item[2]
                cc = np.full((size, size), PAD, np.uint8)
                cc[: len(g), : len(g[0])] = np.asarray(g)
                ctx.append(cc); ctx_shapes.append((len(g), len(g[0])))
    np.savez_compressed(args.out, inputs=np.stack(xs), outputs=np.stack(ys), shapes=np.asarray(sh, np.uint8), task=np.asarray(owner, np.int32),
                        names=np.asarray(step_names), head=np.asarray(head_of, np.int32), primitives=np.asarray(heads),
                        source_task=np.asarray(source_task, np.int32), position=np.asarray(positions, np.int32), chain=np.asarray(chains),
                        **({"contexts": np.stack(ctx), "context_shapes": np.asarray(ctx_shapes, np.uint8)} if args.context else {}))
    tasks_with_steps = len({k[0] for k in keep})
    tasks_with_chain = len({k[0] for k in keep if info[k][3]})
    print(f"{args.out}: {dict(stats)}")
    print(f"steps kept {len(keep)} from {tasks_with_steps} tasks, {len(xs)} pairs; heads {len(heads)}; tasks whose input reaches the output "
          f"through one-source steps {tasks_with_chain}")
    print("most common heads:", Counter(info[k][0] for k in keep).most_common(15))


if __name__ == "__main__":
    main()
