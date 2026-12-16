#!/usr/bin/env python3
"""How wide must the stage-3 beam be to keep a validation task's own plan? A diagnosis, not a search.

For each validation task whose own plan uses only allowed (shared) operations and whose plan is the same on every demonstration, the
search of scripts/arc/typed_think.py (exhaustive: every allowed operation of the k_fam best families, registers bound by the pointer's
first choice) runs depth by depth with the plan's node forced into the beam. At each depth the right child is the child of the plan's
node whose new value equals the plan's next value on every demonstration. Recorded per step: whether the search made that child at all
(the plan's family among the k_fam best, the pointer's first choice right), and its rank among all children of the beam by the
programmer's summed log probability and by the separate value. The beam itself is kept as in think with --value-share 0.5, then the
right child is put in if it fell out. The width a step needs is its rank plus one; a task needs the largest over its steps.

    python scripts/arc/typed_needed_width.py --run runs/think_ei_r1 --executor runs/typed_exec_b_loop1 --value runs/value_s0
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import typed_chain_b  # noqa: E402
import typed_steps  # noqa: E402
import typed_think as T  # noqa: E402
import typed_value as V  # noqa: E402
from typed_steps import PAD, S  # noqa: E402


@torch.no_grad()
def expand(model, engine, beam, demo_in, demo_out, allowed, fam_ops, sigs, n_ops, k_fam, gold_parent, gold_act):
    """Children of every beam node as in think(exhaustive=True). Also returns, for the forced plan node (beam index gold_parent), the
    log probability of the plan's action under the programmer, whether its family was among the k_fam searched, and whether the
    pointer's first choice gave its registers."""
    device = next(model.parameters()).device
    states = [T.state_arrays(b["regs"], demo_in, demo_out, T.maker_ids(b["acts"], n_ops)) for b in beam]
    st = T.batch_states(states, device)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        summary, rtok = model.encode(st)
    summary, rtok = summary.float(), rtok.float()
    flp = F.log_softmax(model.families(summary), -1)
    role_kind = torch.tensor(T.ROLE_KIND, device=device)
    partial, fam_searched = [], False
    for i, b in enumerate(beam):
        have = Counter(k for k, _ in b["regs"][0])
        families = 0
        for f in torch.argsort(flp[i], descending=True).tolist():
            if families == k_fam:
                break
            if f in T.FN or f in T.FIXED:
                if have[T.KIND["list"]] == 0 or (T.FAMILIES[f] in ("remove", "insert") and have[T.KIND["cells"]] == 0):
                    continue
            families += 1
            if i == gold_parent and f == gold_act["fam"]:
                fam_searched = True
            if f in T.FIXED:
                partial.append((i, f, -1, T.roles(f, (0, 0, 0)), [], float(flp[i, f])))
                continue
            ol = F.log_softmax(model.operations(summary[i: i + 1], torch.tensor([f], device=device)).float().masked_fill(~(fam_ops[f] & allowed)[None], -1e9), -1)[0]
            for o in torch.nonzero(ol > -1e8).flatten().tolist():
                g, c, s = sigs[o]
                if g > have[T.KIND["grid"]] or s > have[T.KIND["small"]] or (c - (1 if f in T.FN else 0)) > have[T.KIND["cells"]]:
                    continue
                partial.append((i, f, o, T.roles(f, sigs[o]), [], float(flp[i, f] + ol[o])))
    # the plan's action, scored with its own registers (teacher forcing on the pointer)
    g_sig = sigs[gold_act["op"]] if gold_act["op"] >= 0 else (0, 0, 0)
    g_lp = float(flp[gold_parent, gold_act["fam"]])
    if gold_act["op"] >= 0:
        ol = F.log_softmax(model.operations(summary[gold_parent: gold_parent + 1], torch.tensor([gold_act["fam"]], device=device)).float().masked_fill(~(fam_ops[gold_act["fam"]] & allowed)[None], -1e9), -1)[0]
        g_lp += float(ol[gold_act["op"]])
    chosen, first_ok = torch.zeros(summary.shape[1], device=device), True
    for role, r in zip(T.roles(gold_act["fam"], g_sig), gold_act["args"]):
        pl = model.pointer(summary[gold_parent: gold_parent + 1], rtok[gold_parent: gold_parent + 1], torch.tensor([gold_act["fam"]], device=device),
                           torch.tensor([gold_act["op"]], device=device), torch.tensor([role], device=device), chosen[None]).float()[0]
        ok = st["r_keep"][gold_parent] & (st["r_kind"][gold_parent, 0] == T.ROLE_KIND[role])
        lp = F.log_softmax(pl.masked_fill(~ok, -1e9), -1)
        first_ok &= int(lp.argmax()) == r
        g_lp += float(lp[r]); chosen = chosen + rtok[gold_parent, r]
    # bind registers by the pointer's first choice, as think does with k_arg 1
    done = [p for p in partial if not p[3]]
    todo = [(p, torch.zeros(summary.shape[1], device=device)) for p in partial if p[3]]
    while todo:
        nxt = []
        for s0 in range(0, len(todo), 8192):
            chunk = todo[s0: s0 + 8192]
            idx = torch.tensor([p[0] for p, _ in chunk], device=device)
            fam = torch.tensor([p[1] for p, _ in chunk], device=device)
            op = torch.tensor([p[2] for p, _ in chunk], device=device)
            role = torch.tensor([p[3][len(p[4])] for p, _ in chunk], device=device)
            ch = torch.stack([c for _, c in chunk])
            pl = model.pointer(summary[idx], rtok[idx], fam, op, role, ch).float()
            ok = st["r_keep"][idx] & (st["r_kind"][idx, 0] == role_kind[role][:, None])
            lp = F.log_softmax(pl.masked_fill(~ok, -1e9), -1)
            best = lp.argmax(-1)
            for j, (p, c) in enumerate(chunk):
                r = int(best[j])
                if lp[j, r] < -1e8:
                    continue
                q = (p[0], p[1], p[2], p[3], p[4] + [r], p[5] + float(lp[j, r]))
                if len(q[4]) == len(q[3]):
                    done.append(q)
                else:
                    nxt.append((q, c + rtok[p[0], r]))
        todo = nxt
    items = [(beam[p[0]]["regs"][d], {"fam": p[1], "op": p[2], "args": p[4]}) for p in done for d in range(len(demo_in))]
    vals = engine.run(items) if items else []
    children = []
    for n, p in enumerate(done):
        v = vals[n * len(demo_in): (n + 1) * len(demo_in)]
        if any(x is None for x in v):
            continue
        regs = beam[p[0]]["regs"]
        if all(any(T.same_value(x, r) for r in regs[d]) for d, x in enumerate(v)):
            continue
        children.append({"regs": [regs[d] + [v[d]] for d in range(len(demo_in))], "acts": beam[p[0]]["acts"] + [{"fam": p[1], "op": p[2], "args": p[4]}],
                         "lp": beam[p[0]]["lp"] + p[5], "parent": p[0]})
    return children, g_lp, fam_searched, first_ok


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--executor", type=Path, required=True)
    p.add_argument("--value", type=Path, required=True)
    p.add_argument("--arc", type=Path, default=Path("data/arc/arc_training_30.npz"))
    p.add_argument("--dsl", type=Path, default=Path("/data/minjun_dev/toy-NEO/arc/re-arc"))
    p.add_argument("--width", type=int, default=16)
    p.add_argument("--k-fam", type=int, default=2)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    dev = torch.device("cuda")
    saved = torch.load(args.run / "programmer.pt", map_location=dev)
    engine, ops, op_type, index, tasks_of = T.load_engine(args.executor, Path(saved["steps_file"]), dev)
    model = T.Programmer(saved["ops"], saved["d"], saved["layers"]).to(dev)
    model.load_state_dict(saved["state"]); model.eval()
    value = V.load_value(args.value, dev)
    sigs = [T.signature(o) for o in ops]
    fam_ops = T.family_rule(op_type, sigs, dev)
    allowed = torch.tensor([len(tasks_of[o]) >= 2 for o in range(len(ops))], device=dev)
    arc = dict(np.load(args.arc)); names = [str(n) for n in arc["names"]]
    T.load_programs(args.dsl); typed_steps.SOURCE["name_of"] = names
    tup = lambda a: tuple(tuple(int(c) for c in r if c != PAD) for r in a if (r != PAD).any())
    rows = []
    for name in saved["validation"]:
        t = names.index(name); idx = np.flatnonzero(arc["demo_task"] == t)
        plans = [typed_chain_b.plan_pair((t, "demo", int(i), tup(arc["demo_inputs"][i]), tup(arc["demo_outputs"][i]))) for i in idx]
        acts = [T.to_actions(q[4], index) if q[3] == "ok" else None for q in plans]
        if any(a is None for a in acts) or len({json.dumps(a) for a in acts}) != 1 or not all(a["op"] < 0 or bool(allowed[a["op"]]) for a in acts[0]):
            continue
        acts = acts[0]
        di, do = list(arc["demo_inputs"][idx][:, :S, :S]), list(arc["demo_outputs"][idx][:, :S, :S])
        regs = T.run_program(engine, acts, di)
        gold = {"regs": [r[:1] for r in regs], "acts": [], "lp": 0.0}
        beam, steps = [gold], []
        for k, g in enumerate(acts):
            gp = next(i for i, b in enumerate(beam) if b is gold)
            children, g_lp, fam_ok, ptr_ok = expand(model, engine, beam, di, do, allowed, fam_ops, sigs, len(ops), args.k_fam, gp, g)
            want = [r[k + 1] for r in regs]
            hit = [c for c in children if c["parent"] == gp and all(T.same_value(x[-1], y) for x, y in zip(c["regs"], want))]
            if hit:
                child = max(hit, key=lambda c: c["lp"])
            else:
                child = {"regs": [r[: k + 2] for r in regs], "acts": gold["acts"] + [g], "lp": gold["lp"] + g_lp, "parent": gp}
                children.append(child)
            vs = V.scores(value, [T.state_arrays(c["regs"], di, do, T.maker_ids(c["acts"], len(ops))) for c in children], dev)
            for c, v in zip(children, vs):
                c["v"] = v
            r_lp = sum(c["lp"] > child["lp"] for c in children)
            r_v = sum(c["v"] > child["v"] for c in children)
            steps.append({"step": ops[g["op"]][:50] if g["op"] >= 0 else T.FAMILIES[g["fam"]], "made": bool(hit), "family searched": fam_ok,
                          "pointer first right": ptr_ok, "children": len(children), "rank by programmer": int(r_lp), "rank by value": int(r_v)})
            by_v = args.width // 2
            top_v = sorted(children, key=lambda c: -c["v"])[:by_v]
            ids = {id(c) for c in top_v}
            beam = top_v + [c for c in sorted(children, key=lambda c: -c["lp"]) if id(c) not in ids][: args.width - by_v]
            if not any(b is child for b in beam):
                beam = beam[:-1] + [child]
            gold = child
        need_lp = max(s["rank by programmer"] for s in steps) + 1
        need_v = max(s["rank by value"] for s in steps) + 1
        need_half = max(2 * min(s["rank by programmer"], s["rank by value"]) + 2 for s in steps)
        row = {"task": name, "steps": len(acts), "all made": all(s["made"] for s in steps), "width needed, programmer": need_lp,
               "width needed, value": need_v, "width needed, half and half": need_half, "detail": steps}
        rows.append(row)
        print(json.dumps({k: v for k, v in row.items() if k != "detail"}), flush=True)
        for s in steps:
            print("    ", json.dumps(s), flush=True)
    args.out.write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
