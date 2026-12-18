#!/usr/bin/env python3
"""Engine B, object sketches: a new per-object operation fitted at test time inside a typed sketch, the step model frozen.

Sketches (every step but the new one is a known operation the frozen step model runs):
  recolor   split -> sfilter(e_new) -> merge -> fill(I, C, .)   the chosen objects take colour C
  erase     split -> sfilter(e_new) -> merge -> cover(I, .)     the chosen objects are covered with the background
  crop      split -> extract(e_new) -> subgrid(., I)            the output is the box of the one chosen object
  repaint   split -> apply(recolor(e_new(.), .)) -> merge -> paint(I, .)   every object takes the colour e_new gives it
For a split operation that reads only the input grid, the objects of each demonstration are made by the step model; comparing each
object with the demonstration output gives its label (changed to C, covered, or the cropped one). e_new is a new row of the code table,
read as a per-object operation on (input grid, object) whose small head says true or false; it is fitted to the labels of every object
of the demonstrations (tens of labels a task instead of a few grids). Leave-one-demonstration-out: fitted on the other demonstrations'
objects, the whole sketch must reproduce the left-out demonstration exactly. Then fitted on all and run on the test inputs.

    python scripts/arc/typed_new_code_objects.py --out runs/new_code/val_objects.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import typed_think as T  # noqa: E402
from typed_steps import EMPTY, LO, PAD, S  # noqa: E402

COLOURS = ["ZERO", "ONE", "TWO", "THREE", "FOUR", "FIVE", "SIX", "SEVEN", "EIGHT", "NINE"]


def small_logits(model, grids, masks, smalls, done, code):
    """TypedExecutor pass with the code row given; logits of the first small token (B, 49)."""
    b = grids.shape[0]
    cells = model.grid[0](grids[:, 0].flatten(1)) + model.grid[1](grids[:, 1].flatten(1)) + model.mask[0](masks[:, 0].flatten(1)) + model.mask[1](masks[:, 1].flatten(1))
    if model.done is not None:
        cells = cells + model.done(done.flatten(1))
    sm = smalls.flatten(1)
    cond = code + model.small_proj(model.small_cond(sm).flatten(1))
    x = torch.cat([cells, model.summary.expand(b, 1, -1), code[:, None], model.small(sm) + model.small_slot], dim=1)
    for blk in model.blocks:
        x = blk(x, cond)
    x = model.norm(x)
    return model.out_small(x[:, S * S]).view(b, 2, 49)[:, 0]


def rows_of(items, device):
    """(input grid, object mask) pairs -> tensors for a per-object operation reading one grid and one selection."""
    n = len(items)
    grids = torch.full((n, 2, S, S), PAD, dtype=torch.long, device=device)
    masks = torch.zeros((n, 2, S, S), dtype=torch.long, device=device)
    for i, (x, o) in enumerate(items):
        grids[i, 0] = torch.as_tensor(x, device=device).long(); masks[i, 0] = torch.as_tensor(o, device=device).long()
    smalls = torch.full((n, 2, 2), EMPTY, dtype=torch.long, device=device)
    done = torch.zeros((n, S, S), dtype=torch.long, device=device)
    return grids, masks, smalls, done


def fit(model, items, labels, inits, steps, lr, device):
    g, m, s, dn = rows_of(items, device)
    y = torch.tensor([(1 - LO if v else 0 - LO) if isinstance(v, bool) else int(v) - LO for v in labels], device=device)
    best = (None, float("inf"))
    for init in inits:
        e = init.clone().detach().requires_grad_(True)
        opt = torch.optim.Adam([e], lr=lr)
        for _ in range(steps):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lg = small_logits(model, g, m, s, dn, e[None].expand(len(items), -1))
            loss = F.cross_entropy(lg.float(), y)
            opt.zero_grad(); loss.backward(); opt.step()
        if loss.item() < best[1]:
            best = (e.detach(), loss.item())
    return best[0]


@torch.no_grad()
def colours(model, items, e, device):
    """The new per-object operation read as a colour: argmax over the small tokens of 0..9."""
    if not items:
        return []
    g, m, s, dn = rows_of(items, device)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        lg = small_logits(model, g, m, s, dn, e[None].expand(len(items), -1))
    return (lg[:, -LO: -LO + 10].argmax(-1)).cpu().tolist()


@torch.no_grad()
def judge(model, items, e, device):
    if not items:
        return []
    g, m, s, dn = rows_of(items, device)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        lg = small_logits(model, g, m, s, dn, e[None].expand(len(items), -1))
    return (lg.argmax(-1) == 1 - LO).cpu().tolist()


def labels_for(sketch, x, y, objs, colour):
    """Per-object labels that make the sketch give y from x, or None when the sketch cannot."""
    h, w = (y != PAD).any(axis=1).sum(), (y != PAD).any(axis=0).sum()
    if sketch == "repaint":                                   # every object takes one colour; nothing outside the objects changes
        if not np.array_equal((x != PAD), (y != PAD)):
            return None
        lab, covered = [], np.zeros_like(x, dtype=bool)
        for o in objs:
            cells = o != 0
            got = np.unique(y[cells])
            if len(got) != 1:
                return None
            lab.append(int(got[0])); covered |= cells
        rest = ~covered & (x != PAD)
        if not np.array_equal(x[rest], y[rest]) or all(np.array_equal(y[o != 0], x[o != 0]) for o in objs):
            return None
        return lab
    if sketch == "crop":
        hits = []
        for k, o in enumerate(objs):
            r, c = np.nonzero(o)
            if len(r) and r.max() - r.min() + 1 == h and c.max() - c.min() + 1 == w and np.array_equal(x[r.min(): r.max() + 1, c.min(): c.max() + 1], y[:h, :w]):
                hits.append(k)
        if not hits:
            return None
        return [k == hits[0] for k in range(len(objs))]
    if not np.array_equal((x != PAD), (y != PAD)):
        return None
    lab = []
    covered = np.zeros_like(x, dtype=bool)
    for o in objs:
        cells = o != 0
        if sketch == "recolor":
            changed = (y[cells] != x[cells])
            if changed.all() and (y[cells] == colour).all():
                lab.append(True); covered |= cells
            elif not changed.any():
                lab.append(False)
            else:
                return None
        else:                                                 # erase: changed cells take one background colour
            changed = (y[cells] != x[cells])
            if changed.any():
                lab.append(True); covered |= cells
            else:
                lab.append(False)
    rest = ~covered & (x != PAD)
    if not np.array_equal(x[rest], y[rest]) or not any(lab):
        return None
    return lab


def run_repaint(engine, x, objs, cols, recolor_op, paint_op):
    """Each object recoloured with its colour by the step model, their union painted on the input by the step model."""
    items = [([(T.KIND["cells"], o), (T.KIND["small"], np.array([c - LO, EMPTY], dtype=np.uint8))], {"fam": T.FAM["A"], "op": recolor_op, "args": [0, 1]})
             for o, c in zip(objs, cols)]
    vals = engine.run(items)
    if any(v is None or v[0] != T.KIND["cells"] for v in vals):
        return None
    merged = np.zeros((S, S), dtype=np.uint8)
    for v in vals:
        merged = np.where(merged == 0, v[1], merged)
    out = engine.run([([(T.KIND["grid"], x), (T.KIND["cells"], merged)], {"fam": T.FAM["A"], "op": paint_op, "args": [0, 1]})])[0]
    return out[1] if out is not None and out[0] == T.KIND["grid"] else None


def run_sketch(engine, sketch, x, objs, chosen, final_op):
    """The rest of the sketch on the step model, from the objects and the new operation's choice; the output grid or None."""
    regs = [(T.KIND["grid"], x)]
    picked = [o for o, c in zip(objs, chosen) if c]
    if not picked:
        return None
    if sketch == "crop":
        regs.append((T.KIND["cells"], picked[0]))
        act = {"fam": T.FAM["A"], "op": final_op, "args": [0, 1]}
    else:
        merged = np.zeros((S, S), dtype=np.uint8)
        for o in picked:
            merged = np.where(merged == 0, o, merged)
        regs.append((T.KIND["cells"], merged))
        act = {"fam": T.FAM["A"], "op": final_op, "args": [0, 1]}
    v = engine.run([(regs, act)])[0]
    return v[1] if v is not None and v[0] == T.KIND["grid"] else None


def feature_values(engine, feats, items):
    """Values of known per-object operations (sig grid + selection or selection) on (input, object) pairs, run by the step model:
    {op: [value tuple per item]} with None where the step fails."""
    reqs, where = [], []
    for o, sig in feats:
        for k, (x, ob) in enumerate(items):
            regs = ([(T.KIND["grid"], x)] if sig[0] else []) + [(T.KIND["cells"], ob)]
            reqs.append((regs, {"fam": T.FAM["A"], "op": o, "args": list(range(len(regs)))})); where.append((o, k))
    out = {o: [None] * len(items) for o, _ in feats}
    for (o, k), v in zip(where, engine.run(reqs) if reqs else []):
        out[o][k] = tuple(int(t) for t in v[1]) if v is not None else None
    return out


def table_rule(train_vals, train_labels):
    """A table from feature value to label when the training objects agree; the most common label for unseen values."""
    table = {}
    for v, l in zip(train_vals, train_labels):
        if v is None:
            return None
        if table.setdefault(v, l) != l:
            return None
    if len(set(table.values())) < 2:
        return None
    labels = list(train_labels)
    default = max(set(labels), key=labels.count)
    return table, default


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--executor", type=Path, default=Path("runs/typed_exec_b_loop1"))
    p.add_argument("--steps-file", type=Path, default=Path("data/arc/typed_steps16_b.npz"))
    p.add_argument("--run", type=Path, default=Path("runs/think_ei_r1"))
    p.add_argument("--arc", type=Path, default=Path("data/arc/arc_training_30.npz"))
    p.add_argument("--split", choices=("validation", "evaluation"), default="validation")
    p.add_argument("--steps", type=int, default=150)
    p.add_argument("--lr", type=float, default=0.05)
    p.add_argument("--part", type=int, default=0)
    p.add_argument("--parts", type=int, default=1)
    p.add_argument("--tables", action="store_true", help="per-object labels from a known per-object operation's value through a table, not e_new")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    device = torch.device("cuda")
    engine, ops, op_type, index, tasks_of = T.load_engine(args.executor, args.steps_file, device)
    model = engine.model
    for q in model.parameters():
        q.requires_grad_(False)
    sigs = [T.signature(o) for o in ops]
    splits = [o for o in range(len(ops)) if int(op_type[o]) == 3 and sigs[o] == (1, 0, 0)]
    per_obj = [o for o in range(len(ops)) if int(op_type[o]) == 1 and sigs[o] == (1, 1, 0)] or [o for o in range(len(ops)) if int(op_type[o]) == 1 and sigs[o][1] >= 1]
    fills = {c: ops.index(f"fill(<grid0>, {n}, <cells0>)") for c, n in enumerate(COLOURS) if f"fill(<grid0>, {n}, <cells0>)" in ops}
    cover, subgrid = ops.index("cover(<grid0>, <cells0>)"), ops.index("subgrid(<cells0>, <grid0>)")
    recolor_op, paint_op = ops.index("recolor(<small0>, <cells0>)"), ops.index("paint(<grid0>, <cells0>)")
    feats = [(o, sigs[o]) for o in range(len(ops)) if int(op_type[o]) == 1 and sigs[o] in ((1, 1, 0), (0, 1, 0)) and len(tasks_of[o]) >= 2]
    inits = [model.code.weight[per_obj].mean(0).detach().clone()]
    with np.load(args.arc) as f:
        arc = {k: f[k] for k in f.files}
    names = [str(n) for n in arc["names"]]
    if args.split == "validation":
        wanted = torch.load(args.run / "programmer.pt", map_location="cpu")["validation"]
    else:
        wanted = [n for t, n in enumerate(names) if all(((g != PAD).any(axis=2).sum(axis=1).max() <= S) and ((g != PAD).any(axis=1).sum(axis=1).max() <= S)
                                                         for g in [arc[f"{k}_{io}"][arc[f"{k}_task"] == t] for k in ("demo", "test") for io in ("inputs", "outputs")])]
    wanted = wanted[args.part:: args.parts]
    rows, t0 = [], time.time()
    for name in wanted:
        t = names.index(name)
        di, do = list(arc["demo_inputs"][arc["demo_task"] == t][:, :S, :S]), list(arc["demo_outputs"][arc["demo_task"] == t][:, :S, :S])
        ti, to = list(arc["test_inputs"][arc["test_task"] == t][:, :S, :S]), list(arc["test_outputs"][arc["test_task"] == t][:, :S, :S])
        t1 = time.time()
        result = {"task": name, "accepted": False, "test right": False, "sketch": None}
        made = engine.run([([(T.KIND["grid"], x)], {"fam": T.FAM["split"], "op": o, "args": [0]}) for o in splits for x in di + ti])
        n = len(di) + len(ti)
        tried = 0
        for si, o in enumerate(splits):
            lists = made[si * n: (si + 1) * n]
            if any(v is None for v in lists):
                continue
            objs_d, objs_t = [v[1] for v in lists[: len(di)]], [v[1] for v in lists[len(di):]]
            for sketch in ("recolor", "erase", "crop", "repaint"):
                for colour in (range(10) if sketch == "recolor" else [None]):
                    labs = [labels_for(sketch, x, y, ob, colour) for x, y, ob in zip(di, do, objs_d)]
                    if any(l is None for l in labs):
                        continue
                    final = fills.get(colour) if sketch == "recolor" else cover if sketch == "erase" else subgrid if sketch == "crop" else paint_op
                    if final is None:
                        continue
                    tried += 1

                    def outcome(x, ob, e):
                        if sketch == "repaint":
                            return run_repaint(engine, x, ob, colours(model, [(x, q) for q in ob], e, device), recolor_op, paint_op)
                        return run_sketch(engine, sketch, x, ob, judge(model, [(x, q) for q in ob], e, device), final)
                    if args.tables:                               # a known per-object operation and a value table instead of e_new
                        def outcome_from(x, ob, labs_pred):
                            if sketch == "repaint":
                                return run_repaint(engine, x, ob, labs_pred, recolor_op, paint_op)
                            return run_sketch(engine, sketch, x, ob, labs_pred, final)
                        all_items = [(di[j], q) for j in range(len(di)) for q in objs_d[j]] + [(x, q) for x, ob in zip(ti, objs_t) for q in ob]
                        fv = feature_values(engine, feats, all_items)
                        bounds = np.cumsum([0] + [len(ob) for ob in objs_d] + [len(ob) for ob in objs_t])
                        found_rule = None
                        for fo, _ in feats:
                            ok = True
                            for d in range(len(di)):
                                tv = [fv[fo][bounds[j] + q] for j in range(len(di)) if j != d for q in range(len(objs_d[j]))]
                                tl = [l for j in range(len(di)) if j != d for l in labs[j]]
                                rule = table_rule(tv, tl)
                                if rule is None:
                                    ok = False; break
                                pred = [rule[0].get(fv[fo][bounds[d] + q], rule[1]) for q in range(len(objs_d[d]))]
                                out = outcome_from(di[d], objs_d[d], pred)
                                if out is None or not np.array_equal(out, do[d]):
                                    ok = False; break
                            if not ok:
                                continue
                            rule = table_rule([fv[fo][bounds[j] + q] for j in range(len(di)) for q in range(len(objs_d[j]))], [l for lab in labs for l in lab])
                            if rule is None:
                                continue
                            tests = []
                            for k, (x, ob) in enumerate(zip(ti, objs_t)):
                                base = bounds[len(di) + k]
                                tests.append(outcome_from(x, ob, [rule[0].get(fv[fo][base + q], rule[1]) for q in range(len(ob))]))
                            found_rule = (fo, tests)
                            break
                        if found_rule is not None:
                            fo, tests = found_rule
                            result = {"task": name, "accepted": True, "test right": all(o2 is not None and np.array_equal(o2, y) for o2, y in zip(tests, to)),
                                      "sketch": sketch, "split": ops[o], "colour": colour, "feature": ops[fo]}
                            break
                        continue
                    ok = True
                    for d in range(len(di)):                      # leave one demonstration out
                        items = [(di[j], ob) for j in range(len(di)) if j != d for ob in objs_d[j]]
                        labels = [l for j in range(len(di)) if j != d for l in labs[j]]
                        e = fit(model, items, labels, inits, args.steps, args.lr, device)
                        out = outcome(di[d], objs_d[d], e)
                        if out is None or not np.array_equal(out, do[d]):
                            ok = False; break
                    if not ok:
                        continue
                    e = fit(model, [(di[j], ob) for j in range(len(di)) for ob in objs_d[j]], [l for lab in labs for l in lab], inits, args.steps, args.lr, device)
                    outs = [outcome(x, ob, e) for x, ob in zip(di, objs_d)]
                    if not all(o2 is not None and np.array_equal(o2, y) for o2, y in zip(outs, do)):
                        continue
                    tests = [outcome(x, ob, e) for x, ob in zip(ti, objs_t)]
                    result = {"task": name, "accepted": True, "test right": all(o2 is not None and np.array_equal(o2, y) for o2, y in zip(tests, to)),
                              "sketch": sketch, "split": ops[o], "colour": colour}
                    break
                if result["accepted"]:
                    break
            if result["accepted"]:
                break
        result["sketches tried"] = tried
        result["seconds"] = round(time.time() - t1, 1)
        rows.append(result)
        print(json.dumps(rows[-1]), flush=True)
    summary = {"split": args.split, "tasks": len(rows), "with a sketch whose labels fit": sum(r["sketches tried"] > 0 for r in rows),
               "accepted": sum(r["accepted"] for r in rows), "test right": sum(r["test right"] for r in rows), "seconds": round(time.time() - t0)}
    print(json.dumps(summary), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"summary": summary, "tasks": rows}, indent=1))


if __name__ == "__main__":
    main()
