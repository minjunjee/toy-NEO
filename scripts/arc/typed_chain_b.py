#!/usr/bin/env python3
"""Stage 2 for Phase B (scripts/arc/typed_plan.py): every ARC training task's solution program, planned on its own pairs, run by the
learned step model with lists of objects as registers.

A pair is encodable when its plan is accepted, input and output fit 16 by 16, every node the returned grid depends on fits the
encoding (every object of every list and every per-object value too), and every learned operation is in the step file the model was
trained on. Without --run only that is counted, together with the same count for Phase A (scripts/arc/typed_chain.py) against
--steps-a, so the two forms can be compared task by task.

With --run the model runs the plan. Ordinary steps read the model's earlier outputs. A split runs the next-object step again and
again, each time with the cells already taken, until it outputs an empty layer, makes nothing new, or has made 30 objects. A set
operation runs its function on every object of the list the model made, and the fixed combination joins the results on the
selection layers (keep where the truth token is true, first largest or smallest score in list order, union, count, set algebra by
layer equality). The last grid is compared with the task's output.

    python scripts/arc/typed_chain_b.py --steps data/arc/typed_steps16_b.npz --steps-a data/arc/typed_steps16_v3.npz
    python scripts/arc/typed_chain_b.py --steps data/arc/typed_steps16_b.npz --run runs/typed_exec_b_s0
"""
from __future__ import annotations

import argparse
import ast
import json
import sys
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import typed_steps  # noqa: E402
from typed_plan import FN_ARG, JMAX, OBJ, SPLIT, Plan, Unsupported, encode_value, inputs, mask_key  # noqa: E402
from typed_steps import EMPTY, LO, PAD, S, grid_array, mask_array  # noqa: E402

TRUE = 1 - LO


def plan_pair(job):
    """(task, kind, index, status, steps, input, output). A step: dict with op, var, type, text, slots and the true arrays needed."""
    t, kind, i, grid, out = job
    head = (t, kind, i)
    a_in, a_out = grid_array(grid), grid_array(out)
    if a_in is None or a_out is None:
        return (*head, "larger than 16", None, None, None)
    try:
        plan = Plan(typed_steps.SOURCE["programs"][typed_steps.SOURCE["name_of"][t]], grid, load_constants=typed_steps.SOURCE.get("load_constants", False))
    except Unsupported as x:
        return (*head, f"plan: {x}", None, None, None)
    except Exception:
        return (*head, "program raises", None, None, None)
    if plan.ret is None or plan.kinds.get(plan.ret) != "grid" or plan.values[plan.ret] != out:
        return (*head, "program output differs", None, None, None)
    try:
        cone = plan.cone()
        steps = []
        for e in cone:
            op = plan.operation(e)
            s = {k: e[k] for k in ("op", "var", "src", "src2", "item") if k in e}
            if op is not None:
                s["type"], s["text"], s["slots"] = op
                s["slots"] = {k: list(v) for k, v in s["slots"].items()}
            # every value the step reads and makes must fit the encoding
            if e["op"] == "A":
                if inputs(op[2], lambda u, k: encode_value(plan.values[u], k)) is None or encode_value(plan.values[e["var"]], plan.kinds[e["var"]]) is None:
                    raise Unsupported("a value does not fit")
            elif e["op"] == "split":
                if inputs(op[2], lambda u, k: encode_value(plan.values[u], k)) is None or any(mask_array(o) is None for o in plan.lists[e["var"]]):
                    raise Unsupported("a value does not fit")
            elif e["op"] in FN_ARG:
                for o, v in zip(plan.lists[e["src"]], e["vals"]):
                    if inputs(op[2], lambda u, k: mask_array(o) if u == OBJ else encode_value(plan.values[u], k)) is None or encode_value(v, "cells" if op[0] == 0 else "small") is None:
                        raise Unsupported("a value does not fit")
            elif e["op"] in ("merge", "size") and encode_value(plan.values[e["var"]], plan.kinds[e["var"]]) is None:
                raise Unsupported("a value does not fit")
            lst = plan.lists.get(e["var"])
            s["true"] = [mask_array(o) for o in lst] if lst is not None else encode_value(plan.values[e["var"]], plan.kinds[e["var"]])
            steps.append(s)
    except Unsupported as x:
        return (*head, f"encoding: {x}", None, None, None)
    except Exception:                                    # a value whose entries the encoding cannot read
        return (*head, "encoding: a value does not fit", None, None, None)
    if not steps:
        return (*head, "returns its input", None, None, None)
    return (*head, "ok", steps, a_in, a_out)


def load_programs(dsl: Path, names: list) -> None:
    text = (dsl / "verifiers.py").read_text()
    typed_steps.SOURCE["dsl"] = (dsl / "dsl.py").read_text()
    typed_steps.SOURCE["programs"] = {node.name[7:]: ast.get_source_segment(text, node) for node in ast.parse(text).body if isinstance(node, ast.FunctionDef) and node.name.startswith("verify_")}
    typed_steps.SOURCE["name_of"] = names


def prepare(arc_path: Path, dsl: Path, steps_path: Path, load_constants: bool, processes: int) -> dict:
    """Plans every demonstration and test pair of the ARC training tasks against a step file. Returns the pairs that can be run
    (ready), the operation index of the step file, the tasks every pair of which can be run (encodable) and the counts main prints."""
    typed_steps.SOURCE["load_constants"] = load_constants
    with np.load(arc_path) as f:
        arc = {k: f[k] for k in f.files}
    names = [str(n) for n in arc["names"]]
    load_programs(dsl, names)
    programmed = {t for t, n in enumerate(names) if n in typed_steps.SOURCE["programs"]}

    def as_tuple(a):
        return tuple(tuple(int(c) for c in r if c != PAD) for r in a if (r != PAD).any())

    jobs = [(int(t), kind, i, as_tuple(arc[f"{kind}_inputs"][i]), as_tuple(arc[f"{kind}_outputs"][i]))
            for kind in ("demo", "test") for i, t in enumerate(arc[f"{kind}_task"]) if int(t) in programmed]
    with Pool(processes) as pool:
        pairs = pool.map(plan_pair, jobs, chunksize=2)

    with np.load(steps_path) as f:
        index = {(int(ty), str(o)): k for k, (ty, o) in enumerate(zip(f["op_type"], f["ops"]))}
        op_task = defaultdict(set)
        for o, t in zip(f["op"], f["task"]):
            op_task[int(o)].add(int(t))
    status = Counter()
    ready = []
    for p in pairs:
        st = p[3]
        if st == "ok" and any("text" in s and (s["type"], s["text"]) not in index for s in p[4]):
            st = "operation not trained"
        status[st.split(":")[0] if st.startswith("plan") else st] += 1
        if st == "ok":
            ready.append(p)
    pairs_of = Counter(p[0] for p in pairs)
    ok_of = Counter(p[0] for p in ready)
    encodable = sorted(t for t in programmed if pairs_of[t] and ok_of[t] == pairs_of[t])
    ops_of = defaultdict(set)
    for p in ready:
        ops_of[p[0]].update(index[(s["type"], s["text"])] for s in p[4] if "text" in s)
    single = {t for t in encodable if any(len(op_task[o]) == 1 for o in ops_of[t])}
    return {"names": names, "programmed": programmed, "jobs": jobs, "pairs": pairs, "index": index, "op_task": op_task, "status": status,
            "ready": ready, "pairs_of": pairs_of, "encodable": encodable, "ops_of": ops_of, "single": single}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--steps", type=Path, required=True)
    parser.add_argument("--steps-a", type=Path, help="Phase A step file, to count Phase A encodable tasks beside")
    parser.add_argument("--run", type=Path)
    parser.add_argument("--dsl", type=Path, default=Path("/data/minjun_dev/toy-NEO/arc/re-arc"))
    parser.add_argument("--arc", type=Path, default=Path("data/arc/arc_training_30.npz"))
    parser.add_argument("--processes", type=int, default=128)
    parser.add_argument("--load-constants", action="store_true")
    parser.add_argument("--out-name", default="gate2_b.json", help="file name of the result inside --run")
    args = parser.parse_args()
    pre = prepare(args.arc, args.dsl, args.steps, args.load_constants, args.processes)
    programmed, jobs, pairs, index, status, ready, pairs_of, encodable, single = (pre[k] for k in ("programmed", "jobs", "pairs", "index", "status", "ready", "pairs_of", "encodable", "single"))
    result = {"tasks with a solution program": len(programmed), "pairs by status": dict(status.most_common()),
              "plan refusals": dict(Counter(p[3] for p in pairs if p[3].startswith("plan")).most_common(8)),
              "encodable tasks": len(encodable), "of them using an operation only one re-ARC task has": len(single)}
    if args.steps_a:
        import typed_chain
        with Pool(args.processes) as pool:
            pa = pool.map(typed_chain.trace_pair, jobs, chunksize=4)
        with np.load(args.steps_a) as f:
            ia = {str(o) for o in f["ops"]}
        ok_a = Counter(p[0] for p in pa if p[3] == "ok" and all(s[2] in ia for s in p[4]))
        enc_a = {t for t in programmed if pairs_of[t] and ok_a[t] == pairs_of[t]}
        result["Phase A encodable tasks (step file --steps-a)"] = len(enc_a)
        result["encodable in both, only B, only A, either"] = [len(enc_a & set(encodable)), len(set(encodable) - enc_a), len(enc_a - set(encodable)), len(enc_a | set(encodable))]

    if args.run:
        result.update(run_chain(args, ready, index, encodable, single))
    print(json.dumps(result, indent=1))
    if args.run:
        (args.run / args.out_name).write_text(json.dumps(result, indent=1))


def chain_runner(model, index, device):
    """run(pair) -> (the last grid equals the pair's output, the first node that went wrong or None). The step model is read at call
    time, so a caller may change its weights or code rows in place between runs. The model must be in eval mode."""
    import torch

    @torch.no_grad()
    def step(typ, op, rows):
        """rows: list of (grids, masks, smalls, done); returns the type's head argmax per row."""
        g = torch.tensor(np.stack([r[0] for r in rows]), device=device).long()
        m = torch.tensor(np.stack([r[1] for r in rows]), device=device).long()
        sm = torch.tensor(np.stack([r[2] for r in rows]), device=device).long()
        dn = torch.tensor(np.stack([r[3] for r in rows]), device=device).long()
        o = torch.full((len(rows),), op, device=device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lg, lm, ls = model(g, m, sm, o, dn)
        if typ == 2:
            return list(lg.argmax(-1).view(-1, S, S).cpu().numpy().astype(np.uint8))
        if typ in (0, SPLIT):
            return list(lm.argmax(-1).view(-1, S, S).cpu().numpy().astype(np.uint8))
        return list(ls.argmax(-1).cpu().numpy().astype(np.uint8))

    zero = np.zeros((S, S), dtype=np.uint8)

    def union(layers):
        out = zero.copy()
        for a in layers:
            out = np.where(out == 0, a, out)
        return out

    def small(x):
        t = np.full(2, EMPTY, dtype=np.uint8)
        if not LO <= x <= 31:
            return None
        t[0] = x - LO
        return t

    def same(s, made, lists):
        if isinstance(s["true"], list):
            got = lists.get(s["var"])
            return got is not None and len(got) == len(s["true"]) and all(np.array_equal(a, b) for a, b in zip(got, s["true"]))
        return s["var"] in made and np.array_equal(made[s["var"]], s["true"])

    def do(s, made, lists):
        """Runs one node; False when the run cannot go on."""
        op = s["op"]
        if "text" in s:
            k = index[(s["type"], s["text"])]
        if op == "A":
            x = inputs(s["slots"], lambda u, _k: made[u])
            made[s["var"]] = step(s["type"], k, [(*x, zero)])[0]
        elif op == "split":
            x = inputs(s["slots"], lambda u, _k: made[u])
            done, got = zero.copy(), []
            for _ in range(JMAX):
                m = step(SPLIT, k, [(*x, done)])[0]
                new = (m != 0) & (done == 0)
                if not new.any():
                    break
                got.append(m); done = done | (m != 0).astype(np.uint8)
            lists[s["var"]] = sorted(got, key=mask_key)
        elif op in FN_ARG:
            objs = lists[s["src"]]
            outs = step(s["type"], k, [(*inputs(s["slots"], lambda u, _k, o=o: o if u == OBJ else made[u]), zero) for o in objs]) if objs else []
            if op == "sfilter":
                lists[s["var"]] = [o for o, v in zip(objs, outs) if v[0] == TRUE]
            elif op == "apply":
                seen = {}
                for v in outs:
                    seen.setdefault(v.tobytes(), v)
                lists[s["var"]] = sorted(seen.values(), key=mask_key)
            elif op == "extract":
                hits = [o for o, v in zip(objs, outs) if v[0] == TRUE]
                if not hits:
                    return False
                made[s["var"]] = hits[0]
            else:
                if not objs:
                    return False
                scores = [int(v[0]) for v in outs]
                best = max(scores) if op in ("argmax", "valmax") else min(scores)
                if op in ("argmax", "argmin"):
                    made[s["var"]] = objs[scores.index(best)]
                else:
                    made[s["var"]] = np.array([best, EMPTY], dtype=np.uint8)
        elif op == "merge":
            made[s["var"]] = union(lists[s["src"]])
        elif op == "size":
            t = small(len(lists[s["src"]]))
            if t is None:
                return False
            made[s["var"]] = t
        elif op in ("remove", "insert"):
            item, objs = made[s["item"]], lists[s["src"]]
            kept = [o for o in objs if not np.array_equal(o, item)]
            lists[s["var"]] = kept if op == "remove" else sorted(kept + [item], key=mask_key)
        elif op in ("difference", "combine"):
            a, b = lists[s["src"]], lists[s["src2"]]
            bb = {o.tobytes() for o in b}
            lists[s["var"]] = [o for o in a if o.tobytes() not in bb] if op == "difference" else sorted({o.tobytes(): o for o in a + b}.values(), key=mask_key)
        return True

    def label(s) -> str:
        if s["op"] == "A":
            return {0: "select", 1: "query", 2: "transform"}[s["type"]]
        if s["op"] == "split":
            return "next object (a whole list)"
        if s["op"] in FN_ARG:
            return f"per object, {s['op']}"
        return f"fixed, {s['op']}"

    def run(p):
        made, lists = {"I": p[5]}, {}
        first = None
        for s in p[4]:
            ok = do(s, made, lists)
            if first is None and (not ok or not same(s, made, lists)):
                first = label(s)
            if not ok:
                break
        last = p[4][-1]["var"]
        return bool(last in made and np.array_equal(made[last], p[6])), first

    return run


def run_chain(args, ready, index, encodable, single) -> dict:
    import torch
    from typed_executor import build
    device = torch.device("cuda")
    saved = torch.load(args.run / "executor.pt", map_location=device)
    model = build(saved).to(device)
    model.load_state_dict(saved["state"]); model.eval()
    run = chain_runner(model, index, device)
    first_wrong = Counter()
    right = defaultdict(lambda: {"demo": [], "test": []})
    for p in ready:
        right_, first = run(p)
        first_wrong[(right_, first)] += 1
        right[p[0]][p[1]].append(right_)
    shared = [t for t in encodable if t not in single]

    def count(ts):
        return {"tasks": len(ts), "chain, demos": sum(all(right[t]["demo"]) for t in ts), "chain, all pairs": sum(all(right[t]["demo"]) and all(right[t]["test"]) for t in ts)}

    wrong = {lab: n for (r, lab), n in first_wrong.most_common() if not r}
    return {"failed pairs, first node that went wrong": wrong,
            "right pairs with a wrong node on the way": sum(n for (r, lab), n in first_wrong.items() if r and lab is not None),
            "chain, encodable": count(encodable), "chain, every operation shared": count(shared), "chain, some operation of one task": count(sorted(single)),
            "chain, demos, share of 400 %": round(100 * count(encodable)["chain, demos"] / 400, 2)}


if __name__ == "__main__":
    main()
