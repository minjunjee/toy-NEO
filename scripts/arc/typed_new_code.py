#!/usr/bin/env python3
"""A new operation at test time: one code vector fitted for a task, the frozen step model's weights untouched (Engine B, first sketch).

The step model (scripts/arc/typed_executor.py) takes an operation as a row of its code table. For a task, a new row e_new is fitted
by gradient descent so that the step model, run once on each demonstration input with e_new as its operation, gives the
demonstration output (grid head, cross-entropy on every cell). Nothing else changes: the same weights run every known operation.

Leave-one-demonstration-out guards against fitting the demonstrations alone: for each demonstration, e_new is fitted on the others
and must reproduce the one left out exactly. A task is accepted when every left-out demonstration is reproduced; then e_new is fitted
on all demonstrations and run on the test inputs.

    python scripts/arc/typed_new_code.py --executor runs/typed_exec_b_loop1 --out runs/new_code/val_grid.json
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
from typed_executor import build  # noqa: E402
from typed_steps import EMPTY, PAD, S  # noqa: E402


def run_with_code(model, grids, masks, smalls, done, code):
    """TypedExecutor.passes with the operation's code row given as a vector (B, d) instead of looked up; last pass's grid logits."""
    b = grids.shape[0]
    cells = model.grid[0](grids[:, 0].flatten(1)) + model.grid[1](grids[:, 1].flatten(1)) + model.mask[0](masks[:, 0].flatten(1)) + model.mask[1](masks[:, 1].flatten(1))
    if model.done is not None:
        cells = cells + model.done(done.flatten(1))
    sm = smalls.flatten(1)
    cond = code + model.small_proj(model.small_cond(sm).flatten(1))
    x0 = torch.cat([cells, model.summary.expand(b, 1, -1), code[:, None], model.small(sm) + model.small_slot], dim=1)
    carry = None
    for _ in range(model.loops):
        x = x0 if carry is None else x0 + model.carry_gate * carry.detach()
        for blk in model.blocks:
            x = blk(x, cond)
        carry = x
    x = model.norm(x)
    return model.out_grid(x[:, : S * S])


def tensors(inputs, device):
    n = len(inputs)
    grids = torch.full((n, 2, S, S), PAD, dtype=torch.long, device=device)
    grids[:, 0] = torch.as_tensor(np.stack(inputs), device=device).long()
    masks = torch.zeros((n, 2, S, S), dtype=torch.long, device=device)
    smalls = torch.full((n, 2, 2), EMPTY, dtype=torch.long, device=device)
    done = torch.zeros((n, S, S), dtype=torch.long, device=device)
    return grids, masks, smalls, done


def fit(model, inputs, outputs, inits, steps, lr, reg, device):
    """Best code vector over the initial rows; returns (vector, final loss)."""
    g, m, s, dn = tensors(inputs, device)
    y = torch.as_tensor(np.stack(outputs), device=device).long().flatten(1)
    best = (None, float("inf"))
    for init in inits:
        e = init.clone().detach().requires_grad_(True)
        opt = torch.optim.Adam([e], lr=lr)
        for _ in range(steps):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lg = run_with_code(model, g, m, s, dn, e[None].expand(len(inputs), -1))
            loss = F.cross_entropy(lg.float().flatten(0, 1), y.flatten()) + reg * ((e - init) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        if loss.item() < best[1]:
            best = (e.detach(), loss.item())
    return best


@torch.no_grad()
def predict(model, inputs, e, device):
    g, m, s, dn = tensors(inputs, device)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        lg = run_with_code(model, g, m, s, dn, e[None].expand(len(inputs), -1))
    return lg.argmax(-1).view(len(inputs), S, S).cpu().numpy()


@torch.no_grad()
def initial_rows(model, op_type, inputs, outputs, k, device):
    """The k grid operations whose code rows already come closest to the demonstrations, and the mean grid row."""
    g, m, s, dn = tensors(inputs, device)
    y = torch.as_tensor(np.stack(outputs), device=device).long().flatten(1)
    rows = torch.nonzero(torch.as_tensor(op_type == 2)).flatten().tolist()
    losses = []
    for o in rows:
        e = model.code.weight[o]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lg = run_with_code(model, g, m, s, dn, e[None].expand(len(inputs), -1))
        losses.append(F.cross_entropy(lg.float().flatten(0, 1), y.flatten()).item())
    order = np.argsort(losses)[:k]
    return [model.code.weight[rows[i]].detach().clone() for i in order] + [model.code.weight[rows].mean(0).detach().clone()]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--executor", type=Path, default=Path("runs/typed_exec_b_loop1"))
    p.add_argument("--steps-file", type=Path, default=Path("data/arc/typed_steps16_b.npz"))
    p.add_argument("--run", type=Path, default=Path("runs/think_ei_r1"), help="a programmer run, for the validation split")
    p.add_argument("--arc", type=Path, default=Path("data/arc/arc_training_30.npz"))
    p.add_argument("--split", choices=("validation", "evaluation"), default="validation")
    p.add_argument("--inits", type=int, default=3)
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--lr", type=float, default=0.05)
    p.add_argument("--reg", type=float, default=0.0)
    p.add_argument("--part", type=int, default=0)
    p.add_argument("--parts", type=int, default=1)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    device = torch.device("cuda")
    saved = torch.load(args.executor / "executor.pt", map_location=device)
    model = build(saved).to(device); model.load_state_dict(saved["state"]); model.eval()
    for q in model.parameters():
        q.requires_grad_(False)
    with np.load(args.steps_file) as f:
        op_type = f["op_type"].astype(np.int64)
    with np.load(args.arc) as f:
        arc = {k: f[k] for k in f.files}
    names = [str(n) for n in arc["names"]]
    if args.split == "validation":
        wanted = torch.load(args.run / "programmer.pt", map_location="cpu")["validation"]
    else:
        wanted = []
        for t, n in enumerate(names):
            grids = [arc[f"{k}_{io}"][arc[f"{k}_task"] == t] for k in ("demo", "test") for io in ("inputs", "outputs")]
            if all(((g != PAD).any(axis=2).sum(axis=1).max() <= S) and ((g != PAD).any(axis=1).sum(axis=1).max() <= S) for g in grids):
                wanted.append(n)
    wanted = wanted[args.part:: args.parts]
    rows, t0 = [], time.time()
    for name in wanted:
        t = names.index(name)
        di, do = list(arc["demo_inputs"][arc["demo_task"] == t][:, :S, :S]), list(arc["demo_outputs"][arc["demo_task"] == t][:, :S, :S])
        ti, to = list(arc["test_inputs"][arc["test_task"] == t][:, :S, :S]), list(arc["test_outputs"][arc["test_task"] == t][:, :S, :S])
        t1 = time.time()
        held_right = []
        for d in range(len(di)):
            rest_i, rest_o = di[:d] + di[d + 1:], do[:d] + do[d + 1:]
            inits = initial_rows(model, op_type, rest_i, rest_o, args.inits, device)
            e, _ = fit(model, rest_i, rest_o, inits, args.steps, args.lr, args.reg, device)
            held_right.append(bool(np.array_equal(predict(model, [di[d]], e, device)[0], do[d])))
        inits = initial_rows(model, op_type, di, do, args.inits, device)
        e, loss = fit(model, di, do, inits, args.steps, args.lr, args.reg, device)
        demos_right = bool(all(np.array_equal(a, b) for a, b in zip(predict(model, di, e, device), do)))
        accepted = demos_right and all(held_right)
        test_right = bool(all(np.array_equal(a, b) for a, b in zip(predict(model, ti, e, device), to)))
        rows.append({"task": name, "demos": len(di), "left-out demonstrations reproduced": sum(held_right), "all demonstrations fitted": demos_right,
                     "accepted": accepted, "test right": test_right, "test right if accepted": accepted and test_right,
                     "final loss": round(loss, 4), "seconds": round(time.time() - t1, 1)})
        print(json.dumps(rows[-1]), flush=True)
    summary = {"split": args.split, "tasks": len(rows), "fitted": sum(r["all demonstrations fitted"] for r in rows), "accepted": sum(r["accepted"] for r in rows),
               "test right among accepted": sum(r["test right if accepted"] for r in rows), "test right without the guard": sum(r["test right"] for r in rows),
               "seconds": round(time.time() - t0)}
    print(json.dumps(summary), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"summary": summary, "tasks": rows}, indent=1))


if __name__ == "__main__":
    main()
