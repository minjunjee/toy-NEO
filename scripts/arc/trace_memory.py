#!/usr/bin/env python3
"""What a state would have to hold for unseen tasks to be made of known steps: the solution programs of re-ARC read in three
forms of state, with no model involved.

A solution program (verifiers.py on dsl.py) is run statement by statement on an example of its task, and every value gets a kind
by what it is when the program runs: a grid; cells (an index set or an object); sets (a set of objects or of index sets); a small
value (an integer, a truth value, a tuple of integers); a function; anything else. A form of state says which kinds are kept
between steps:

  grid                                  only a grid passes on (the step models so far);
  grid and selections                   a grid, cells and sets of objects pass on; small values are worked out inside a step;
  grid, selections and small values     every data value passes on;
  ..., a map over objects run step by step
                                        as the last, and a function handed to a map, a filter or a choice over objects is not
                                        part of the operation: every primitive it calls is a step of its own, run per object
                                        (compose, chain, fork, lbind, rbind, matcher and power are followed; the kinds of the
                                        values flowing inside are not known, so these operations are told apart less finely).

In a form, a step is a statement that makes a kept kind. Its operation is its expression with everything that is not kept written
out in place (functions built earlier, values of kinds that do not pass on) and every kept value replaced by its kind, so two
steps of two tasks are the same operation when they do the same thing to values of the same kinds. Constants of the language
(colours, directions) stay in the operation unless `--load-constants`, which reads them from the state as small values.

Reported per form: steps per task; how many distinct operations there are; how many values of each kind are alive between steps
at most (a value is alive from the step that makes it to the last step that reads it; the task's input is always there and is
not counted); and the count that matters for unseen tasks: tasks whose every operation also occurs in some other task. A task
outside that count cannot be put together from what the other 399 teach, whatever the model.

    python scripts/arc/trace_memory.py --dsl /data/minjun_dev/toy-NEO/arc/re-arc --train data/arc/rearc_train_30.npz
"""
from __future__ import annotations

import argparse
import ast
import json
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np

SOURCE = {}
FORMS = {"grid": {"grid"}, "grid and selections": {"grid", "cells", "sets"}, "grid, selections and small values": {"grid", "cells", "sets", "small", "other"}}
GROUPS = {"grids": {"grid"}, "selections": {"cells", "sets"}, "small": {"small", "other"}}
INSIDE = "grid, selections and small values, a map over objects run step by step"
COMBINATORS = {"compose", "chain", "fork", "lbind", "rbind", "matcher", "power"}


def kind_of(v) -> str:
    if callable(v):
        return "function"
    if isinstance(v, (bool, int)):
        return "small"
    if isinstance(v, tuple):
        rows = len(v) > 0 and all(isinstance(r, tuple) and len(r) == len(v[0]) > 0 and all(isinstance(c, int) and not isinstance(c, bool) for c in r) for r in v)
        if rows:
            return "grid" if max(len(v), len(v[0])) > 2 else "small"
        return "small" if all(isinstance(e, int) for e in v) else "other"
    if isinstance(v, frozenset):
        if all(isinstance(e, frozenset) for e in v) and len(v):
            return "sets"
        if all(isinstance(e, tuple) and len(e) == 2 for e in v):
            return "cells"
        return "small" if all(isinstance(e, int) for e in v) else "other"
    return "other"


def trace(job):
    name, grid, load = job
    namespace: dict = {}
    exec(compile(SOURCE["dsl"], "dsl.py", "exec"), namespace)
    scope = dict(namespace)
    scope["I"] = grid
    kinds, made, order, out = {"I": "grid"}, {}, [], None
    try:
        for statement in ast.parse(SOURCE["programs"][name]).body[0].body:
            if isinstance(statement, ast.Return):
                out = statement.value.id if isinstance(statement.value, ast.Name) else None
                break
            exec(compile(ast.Module([statement], type_ignores=[]), "<step>", "exec"), scope)
            if isinstance(statement, ast.Assign):
                var = statement.targets[0].id
                kinds[var], made[var] = kind_of(scope[var]), statement.value
                order.append(var)
    except Exception:                            # an example the program does not run on
        return name, None

    def written(node, kept):
        """The expression with what is not kept written out in place and what is kept replaced by its kind."""
        if isinstance(node, ast.Name):
            n = node.id
            if n == "I":
                return "<input>"
            if n in kinds:
                return f"<{kinds[n]}>" if kinds[n] in kept else written(made[n], kept)
            return "<small>" if load and not callable(scope.get(n)) else n
        if isinstance(node, ast.Call):
            return written(node.func, kept) + "(" + ", ".join(written(a, kept) for a in node.args) + ")"
        return ast.unparse(node)

    def reads(node, kept, into):
        for n in ast.walk(node):
            if isinstance(n, ast.Name) and n.id in kinds and n.id != "I":
                if kinds[n.id] in kept:
                    into.add(n.id)
                else:
                    reads(made[n.id], kept, into)
        return into

    def opened(node):
        """The expression with the functions built earlier written out in place; data values stay as they are."""
        if isinstance(node, ast.Name):
            return opened(made[node.id]) if kinds.get(node.id) == "function" else node
        if isinstance(node, ast.Call):
            return ast.Call(func=opened(node.func), args=[opened(a) for a in node.args], keywords=[])
        return node

    def is_function(node):
        if isinstance(node, ast.Name):
            return node.id not in kinds and callable(scope.get(node.id))
        return isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in COMBINATORS

    def body(f, values="."):
        """The steps a built function takes on a value that flows through it, one per primitive it calls."""
        if isinstance(f, ast.Name):
            return [f"{f.id}({values})"]
        head, a = (f.func.id if isinstance(f.func, ast.Name) else None), f.args
        if head == "compose" and len(a) == 2:
            return body(a[1]) + body(a[0])
        if head == "chain" and len(a) == 3:
            return body(a[2]) + body(a[1]) + body(a[0])
        if head == "fork" and len(a) == 3:
            return body(a[1]) + body(a[2]) + body(a[0], "., .")
        if head == "matcher" and len(a) == 2:
            return body(a[0]) + [f"equality(., {written(a[1], kept_all)})"]
        if head == "power" and len(a) == 2:
            return body(a[0]) + [f"repeat({written(a[1], kept_all)})"]
        if head in ("lbind", "rbind") and len(a) == 2 and isinstance(a[0], ast.Name):
            bound = "<f>" if is_function(a[1]) else written(a[1], kept_all)
            inner = ["each " + s for s in body(a[1])] if is_function(a[1]) and not isinstance(a[1], ast.Name) else []
            return inner + [f"{a[0].id}({bound}, .)" if head == "lbind" else f"{a[0].id}(., {bound})"]
        return [written(f, kept_all) + "(.)"]                                # a way of building functions not followed further

    def split(node):
        """A statement as the steps it takes when what it maps over objects runs step by step."""
        node = opened(node)
        if not isinstance(node, ast.Call):
            return [written(node, kept_all)]
        if not isinstance(node.func, ast.Name):
            return body(node.func)
        ops, shown = [], []
        for a in node.args:
            if is_function(a):
                ops += ["each " + s for s in body(a)]
                shown.append("<f>")
            else:
                shown.append(written(a, kept_all))
        return ops + [f"{node.func.id}({', '.join(shown)})"]

    kept_all = FORMS["grid, selections and small values"]
    row = {"statements": len(order), "kinds": dict(Counter(kinds[v] for v in order if kinds[v] != "function"))}
    for form, kept in FORMS.items():
        steps = [v for v in order if kinds[v] in kept]
        place = {v: i for i, v in enumerate(steps)}
        last = dict(place)
        for v in steps:
            for r in reads(made[v], kept, set()):
                last[r] = max(last[r], place[v])
        if out in last:
            last[out] = len(steps)
        alive = {g: max((sum(1 for v in steps if kinds[v] in group and place[v] <= i < last[v]) for i in range(len(steps) - 1)), default=0) for g, group in GROUPS.items()}
        constants = len({n.id for v in steps for n in ast.walk(made[v]) if isinstance(n, ast.Name) and n.id not in kinds and not callable(scope.get(n.id))}) if load else 0
        row[form] = {"steps": len(steps) + constants, "operations": [written(made[v], kept) for v in steps], **alive}
        if kept == kept_all:
            inside = [op for v in steps for op in split(made[v])]
            row[INSIDE] = {"steps": len(inside) + constants, "operations": inside, **alive}
    return name, row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dsl", type=Path, required=True)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--load-constants", action="store_true", help="constants are read from the state: one more step per distinct constant of a task")
    parser.add_argument("--processes", type=int, default=64)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    text = (args.dsl / "verifiers.py").read_text()
    SOURCE["dsl"] = (args.dsl / "dsl.py").read_text()
    SOURCE["programs"] = {node.name[7:]: ast.get_source_segment(text, node) for node in ast.parse(text).body if isinstance(node, ast.FunctionDef) and node.name.startswith("verify_")}
    with np.load(args.train) as f:
        inputs, shapes, task, names = f["inputs"], f["shapes"], f["task"], [str(n) for n in f["names"]]
    jobs = []
    for t, name in enumerate(names):
        for i in np.flatnonzero(task == t)[:3]:
            h, w = int(shapes[i][0]), int(shapes[i][1])
            jobs.append((name, tuple(tuple(int(c) for c in r) for r in inputs[i, :h, :w]), args.load_constants))
    with Pool(args.processes) as pool:
        results = pool.map(trace, jobs, chunksize=4)
    rows = {}
    for name, r in results:
        if r is not None and name not in rows:
            rows[name] = r
    kinds = Counter()
    for r in rows.values():
        kinds.update(r["kinds"])
    print(f"{len(rows)} of {len(names)} programs traced; data statements by kind: " + ", ".join(f"{k} {100 * v / sum(kinds.values()):.0f}%" for k, v in kinds.most_common()))
    for form in [*FORMS, INSIDE]:
        steps = np.array([r[form]["steps"] for r in rows.values()])
        tasks_with = Counter(op for r in rows.values() for op in set(r[form]["operations"]))
        uses = Counter(op for r in rows.values() for op in r[form]["operations"])
        known = np.array([all(tasks_with[op] > 1 for op in r[form]["operations"]) for r in rows.values()])
        share = np.mean([np.mean([tasks_with[op] > 1 for op in r[form]["operations"]]) for r in rows.values() if r[form]["operations"]])
        ranked, total, running, need = sorted(uses.values(), reverse=True), sum(uses.values()), 0, 0
        for need, c in enumerate(ranked, 1):
            running += c
            if running >= 0.8 * total:
                break
        print(f"\n[{form}] steps per task: median {np.median(steps):.0f}, mean {steps.mean():.1f}; at most 4: {(steps <= 4).sum()}, 6: {(steps <= 6).sum()}, 8: {(steps <= 8).sum()}, 12: {(steps <= 12).sum()}")
        print(f"  distinct operations {len(uses)} over {total} steps; {need} operations cover 80% of the steps; operations met in one task only {sum(1 for v in tasks_with.values() if v == 1)}")
        print(f"  tasks whose every operation also occurs in another task: {known.sum()} of {len(rows)} ({100 * known.mean():.1f}%); a task's steps whose operation occurs in another task, mean {100 * share:.0f}%")
        alive = {g: np.array([r[form][g] for r in rows.values()]) for g in GROUPS}
        print("  alive between steps at most: " + "; ".join(f"{g} " + ", ".join(f"<={k}: {(alive[g] <= k).sum()}" for k in (0, 1, 2, 3, 4)) for g in GROUPS if alive[g].max() > 0))
        for budget in ((1, 0, 0), (1, 1, 0), (1, 2, 0), (2, 2, 0), (2, 3, 0), (1, 1, 2), (1, 2, 2), (2, 2, 4), (2, 3, 4), (3, 4, 6)):
            fits = (alive["grids"] <= budget[0]) & (alive["selections"] <= budget[1]) & (alive["small"] <= budget[2])
            kept = FORMS.get(form, FORMS["grid, selections and small values"])
            if bool(budget[1]) != ("cells" in kept) or bool(budget[2]) != ("small" in kept):
                continue
            print(f"  state of {budget[0]} grid, {budget[1]} selection, {budget[2]} small: holds {fits.sum()} tasks; within 6 steps {(fits & (steps <= 6)).sum()}, 8 steps {(fits & (steps <= 8)).sum()}, 12 steps {(fits & (steps <= 12)).sum()}; "
                  f"of those within 8 steps, every operation known from another task {(fits & (steps <= 8) & known).sum()}, within 12 steps {(fits & (steps <= 12) & known).sum()}")
    if args.out:
        args.out.write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
