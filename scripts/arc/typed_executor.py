#!/usr/bin/env python3
"""Phase A of the typed state (docs/reports/2026-12-16-arc-typed-state-design.md): one step model for select, query and transform,
trained on the steps scripts/arc/typed_steps.py takes from the re-ARC solution programs, and its first gate.

A step reads only the registers its operation names: up to two grids (16x16, 10 outside), two selection layers (0 not selected,
colour + 1 on an object, 11 on an index set) and two small values (two tokens each). The code is the operation's index; it enters
as a token and through an adaptive layer norm in every block, so a step is conditioned on its code as the grid-world executor is.
Heads: a grid (11 classes a cell) for transform, a selection layer (12 classes a cell) for select, two small-value tokens (49 classes)
for query, read from a summary token. A step's loss is the cross-entropy of its own type's head only.

Gate 1: the last `--held` examples of every task are held out; the share of held-out steps reproduced exactly, per type, must reach
95%. Same operations, inputs never seen.

    python scripts/arc/typed_executor.py --steps data/arc/typed_steps16.npz --out runs/typed_exec_s0
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

S = 16


class Block(nn.Module):
    def __init__(self, d: int, heads: int, c: int) -> None:
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(d, elementwise_affine=False), nn.LayerNorm(d, elementwise_affine=False)
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.mod = nn.Linear(c, 4 * d)
        nn.init.zeros_(self.mod.weight); nn.init.zeros_(self.mod.bias)

    def forward(self, x, cond):
        g1, b1, g2, b2 = self.mod(cond)[:, None].chunk(4, dim=-1)
        h = self.n1(x) * (1 + g1) + b1
        x = x + self.attn(h, h, h, need_weights=False)[0]
        return x + self.ff(self.n2(x) * (1 + g2) + b2)


class TypedExecutor(nn.Module):
    def __init__(self, ops: int, d: int = 256, layers: int = 6, heads: int = 8, c: int = 128) -> None:
        super().__init__()
        self.grid = nn.ModuleList([nn.Embedding(11, d) for _ in range(2)])
        self.mask = nn.ModuleList([nn.Embedding(12, d) for _ in range(2)])
        self.small = nn.Embedding(49, d)
        self.small_slot = nn.Parameter(torch.randn(4, d) * 0.02)
        self.pos = nn.Parameter(torch.randn(S * S, d) * 0.02)
        self.code = nn.Embedding(ops, c)
        self.code_in = nn.Linear(c, d)
        self.summary = nn.Parameter(torch.randn(1, d) * 0.02)
        self.blocks = nn.ModuleList([Block(d, heads, c) for _ in range(layers)])
        self.norm = nn.LayerNorm(d)
        self.out_grid, self.out_mask, self.out_small = nn.Linear(d, 11), nn.Linear(d, 12), nn.Linear(d, 2 * 49)

    def forward(self, grids, masks, smalls, op):
        b = grids.shape[0]
        cells = self.grid[0](grids[:, 0].flatten(1)) + self.grid[1](grids[:, 1].flatten(1)) + self.mask[0](masks[:, 0].flatten(1)) + self.mask[1](masks[:, 1].flatten(1)) + self.pos
        sm = self.small(smalls.flatten(1)) + self.small_slot                                                  # (B,4,d)
        cond = self.code(op)
        head = torch.cat([self.summary.expand(b, 1, -1), self.code_in(cond)[:, None], sm], dim=1)            # (B,6,d)
        x = torch.cat([head, cells], dim=1)
        for blk in self.blocks:
            x = blk(x, cond)
        x = self.norm(x)
        return self.out_grid(x[:, 6:]), self.out_mask(x[:, 6:]), self.out_small(x[:, 0]).view(b, 2, 49)


def loss_and_right(model, batch):
    grids, masks, smalls, op, typ, og, om, osm = batch
    lg, lm, ls = model(grids, masks, smalls, op)
    ce_g = F.cross_entropy(lg.float().flatten(0, 1), og.flatten(), reduction="none").view(len(op), -1).mean(dim=1)
    ce_m = F.cross_entropy(lm.float().flatten(0, 1), om.flatten(), reduction="none").view(len(op), -1).mean(dim=1)
    ce_s = F.cross_entropy(ls.float().flatten(0, 1), osm.flatten(), reduction="none").view(len(op), -1).mean(dim=1)
    loss = torch.where(typ == 2, ce_g, torch.where(typ == 0, ce_m, ce_s)).mean()
    with torch.no_grad():
        rg = (lg.argmax(-1) == og.flatten(1)).all(dim=1)
        rm = (lm.argmax(-1) == om.flatten(1)).all(dim=1)
        rs = (ls.argmax(-1) == osm).all(dim=1)
        right = torch.where(typ == 2, rg, torch.where(typ == 0, rm, rs))
    return loss, right


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--steps", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--held", type=int, default=10)
    parser.add_argument("--iters", type=int, default=30000)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--d", type=int, default=256)
    parser.add_argument("--layers", type=int, default=6)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args()
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = torch.device("cuda")
    with np.load(args.steps) as f:
        d = {k: f[k] for k in f.files}
    per_task = {}
    for t, e in zip(d["task"], d["example"]):
        per_task[int(t)] = max(per_task.get(int(t), 0), int(e) + 1)
    held = np.array([e >= per_task[int(t)] - args.held for t, e in zip(d["task"], d["example"])])
    tensors = [torch.tensor(d[k]).long() for k in ("grids", "masks", "smalls", "op", "type", "out_grid", "out_mask", "out_small")]
    train_idx, test_idx = np.flatnonzero(~held), np.flatnonzero(held)
    gpu = [t.to(device) for t in tensors]
    model = TypedExecutor(len(d["ops"]), args.d, args.layers).to(device)
    print(f"steps: train {len(train_idx)}, held {len(test_idx)}; operations {len(d['ops'])}; parameters {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    warm = max(1, args.iters // 50)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / args.iters))))
    tr = torch.tensor(train_idx, device=device)
    iters = 30 if args.profile else args.iters
    start = time.time()

    @torch.no_grad()
    def gate():
        model.eval()
        right, typ = [], []
        for s in range(0, len(test_idx), 1024):
            j = torch.tensor(test_idx[s: s + 1024], device=device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                _, r = loss_and_right(model, [t[j] for t in gpu])
            right.append(r); typ.append(gpu[4][j])
        model.train()
        right, typ = torch.cat(right), torch.cat(typ)
        return {name: round(100 * float(right[typ == k].float().mean()), 2) for k, name in ((0, "select"), (1, "query"), (2, "transform"))}

    for it in range(iters):
        j = tr[torch.randint(len(tr), (args.batch,), device=device)]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss, right = loss_and_right(model, [t[j] for t in gpu])
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
        if it % 1000 == 0 or it == iters - 1:
            row = {"iter": it, "loss": round(float(loss), 4), "train exact": round(float(right.float().mean()), 3), "seconds": round(time.time() - start)}
            if it % 5000 == 0 or it == iters - 1:
                row["held-out exact %"] = gate()
            print(json.dumps(row), flush=True)
    if args.profile:
        print("ms an iteration", round(1000 * (time.time() - start) / iters, 1))
        return
    args.out.mkdir(parents=True, exist_ok=True)
    torch.save({"state": model.state_dict(), "ops": int(len(d["ops"])), "d": args.d, "layers": args.layers}, args.out / "executor.pt")
    final = gate()
    (args.out / "gate1.json").write_text(json.dumps({"held-out exact %": final, "passes 95% on every type": all(v >= 95 for v in final.values())}, indent=1))
    print(json.dumps({"gate 1": final}), flush=True)


if __name__ == "__main__":
    main()
