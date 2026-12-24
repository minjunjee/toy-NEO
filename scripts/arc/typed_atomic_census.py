#!/usr/bin/env python3
"""Census of the re-ARC verifiers if function-building combinators were beta-reduced into atomic steps (a measurement for a
proposed redesign of the typed plans, scripts/arc/typed_plan.py; nothing is trained or planned here).

Every verifier is a list of assignments `xk = f(args)`. Combinators that only build functions (lbind, rbind, compose, chain, fork,
matcher, power) disappear when their function is applied: lbind(f, a)(x) is f(a, x), compose(f, g)(x) is f(g(x)), fork(o, f, g)(x)
is o(f(x), g(x)), matcher(f, c)(x) is equality(f(x), c). What is left are atomic steps, each one DSL primitive applied once. A
higher-order primitive (apply, sfilter, argmax, ...) runs its function argument once per element: that function's atomic steps are
the per-element body. Reported: the atomic vocabulary (primitives used), how many tasks use only primitives at least two tasks use,
the body lengths, and the program length in atomic steps. Value types are not checked: a state that holds them (tuples of objects,
pairs, booleans) is a separate question.

    python scripts/arc/typed_atomic_census.py --verifiers /data/minjun_dev/toy-NEO/arc/re-arc/verifiers.py --dsl /data/minjun_dev/toy-NEO/arc/re-arc/dsl.py
"""
from __future__ import annotations

import argparse
import ast
import json
from collections import Counter

BUILDERS = {"lbind", "rbind", "compose", "chain", "fork", "matcher", "power"}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--verifiers", required=True)
    p.add_argument("--dsl", required=True)
    p.add_argument("--max-body", type=int, default=4)
    p.add_argument("--out")
    args = p.parse_args()
    dsl = ast.parse(open(args.dsl).read())
    prims = {f.name for f in dsl.body if isinstance(f, ast.FunctionDef)}
    consts = {t.id for n in dsl.body if isinstance(n, ast.Assign) for t in n.targets if isinstance(t, ast.Name)}
    higher = set()
    for f in dsl.body:
        if isinstance(f, ast.FunctionDef):
            for a in f.args.args:
                if a.annotation is not None and "Callable" in ast.unparse(a.annotation):
                    higher.add(f.name)
    higher -= BUILDERS
    tree = ast.parse(open(args.verifiers).read())
    tasks = {}
    for fn in tree.body:
        if not (isinstance(fn, ast.FunctionDef) and fn.name.startswith("verify_")):
            continue
        name = fn.name[len("verify_"):]
        env = {}                      # variable -> ("fn", body length, primitives) or ("val", None, None)
        used, steps, bodies = Counter(), 0, []

        def fbody(node):
            """Atomic steps and primitives of a function-valued expression, or None when it is not a function."""
            if isinstance(node, ast.Name):
                if node.id in env and env[node.id][0] == "fn":
                    return env[node.id][1], env[node.id][2]
                if node.id in prims and node.id not in BUILDERS:
                    return 1, [node.id]
                return None
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in BUILDERS:
                b, ps = 0, []
                parts = node.args
                if node.func.id == "matcher":
                    r = fbody(parts[0]); b, ps = (r[0] + 1, r[1] + ["equality"]) if r else (1, ["equality"])
                    return b, ps
                if node.func.id == "power":
                    r = fbody(parts[0]); k = parts[1].value if isinstance(parts[1], ast.Constant) else 2
                    return (r[0] * k, r[1]) if r else None
                for a in parts:
                    r = fbody(a)
                    if r:
                        b += r[0]; ps += r[1]
                return b, ps
            return None

        for st in fn.body:
            if isinstance(st, ast.Assign) and isinstance(st.value, ast.Call) and isinstance(st.value.func, ast.Name):
                var, call = st.targets[0].id, st.value
                f = call.func.id
                if f in BUILDERS:
                    env[var] = ("fn", *fbody(call))
                    continue
                if f in env and env[f][0] == "fn":            # a built function applied at the top level: its atomic steps
                    steps += env[f][1]
                    for q in env[f][2]:
                        used[q] += 1
                    env[var] = ("val", None, None)
                    continue
                steps += 1
                if f not in prims:                             # a function value made by applying a curried function: a step, no new primitive
                    env[var] = ("fn", 1, [])
                    continue
                used[f] += 1
                if f in higher:
                    for a in call.args:
                        r = fbody(a)
                        if r:
                            bodies.append(r[0])
                            for q in r[1]:
                                used[q] += 1
                env[var] = ("val", None, None)
            elif isinstance(st, ast.Assign) and isinstance(st.value, ast.Name) and st.value.id in prims:
                env[st.targets[0].id] = ("fn", 1, [st.value.id])
        tasks[name] = {"primitives": sorted(used), "steps": steps, "bodies": bodies}
    use = Counter(p for t in tasks.values() for p in t["primitives"])
    shared = {p for p, c in use.items() if c >= 2}
    all_shared = [n for n, t in tasks.items() if set(t["primitives"]) <= shared]
    short = [n for n, t in tasks.items() if all(b <= args.max_body for b in t["bodies"])]
    both = [n for n in all_shared if n in short]
    blen = Counter(min(b, 9) for t in tasks.values() for b in t["bodies"])
    out = {"verifiers": len(tasks), "atomic vocabulary (primitives used)": len(use), "primitives at least two tasks use": len(shared),
           "tasks using only those": len(all_shared), f"tasks whose every per-element body is at most {args.max_body} atomic steps": len(short),
           "tasks with both": len(both), "per-element body lengths (9 = 9 or more)": dict(sorted(blen.items())),
           "program length in top-level atomic steps, quartiles": sorted(t["steps"] for t in tasks.values())[len(tasks) // 4:: len(tasks) // 4][:3],
           "higher-order primitives": sorted(higher & set(use)), "single-task primitives": sorted(p for p, c in use.items() if c == 1)}
    print(json.dumps(out, indent=1))
    if args.out:
        open(args.out, "w").write(json.dumps({"summary": out, "tasks": tasks}, indent=1))


if __name__ == "__main__":
    main()
