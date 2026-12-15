#!/usr/bin/env python3
"""Phase A of the typed state (docs/reports/2026-12-16-arc-typed-state-design.md): one step model for select, query and transform,
trained on the steps scripts/arc/typed_steps.py takes from the re-ARC solution programs, and its first gate.

A step reads only the registers its operation names: up to two grids (16x16, 10 outside), two selection layers (0 not selected,
colour + 1 on an object, 11 on an index set) and two small values (two tokens each). Slot i of a kind holds the value the operation
names i-th. Cell tokens come first and carry 2D RoPE in attention (src/components/blocks/rope.py); after them a summary token, a
code token and the four small-value tokens, without positions. Every block is the repo's AdaLN-Zero block
(src/components/blocks/adaln.py), conditioned on code(op) + proj(small values), so the small values set the step's modulation as
the code does. Heads: a grid (11 classes a cell) for transform, a selection layer (12 classes a cell) for select, two small-value
tokens (49 classes) for query, read from the summary token.

Loss: a step's own type's head only. Grid and selection cross-entropy is summed over the 256 cells and divided by the active area,
the cells inside a grid the step reads or makes or on a selection it reads or makes, so a step weighs about one unit per cell that
matters, as a query step weighs one unit per token; averaging over 256 cells made a 3x3 step about 30 times lighter than a query.

Gate 1: the last min(--held, max(1, examples // 5)) examples of every task are held out; the share of held-out steps reproduced
exactly, per type, must reach 95%. Same operations, inputs never seen.

    python scripts/arc/typed_executor.py --steps data/arc/typed_steps16_v2.npz --out runs/typed_exec_v2_s0
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from components.blocks.adaln import AdaLNZeroBlock  # noqa: E402

S, PAD, EMPTY = 16, 10, 48
FIELDS = ("grids", "masks", "smalls", "op", "type", "out_grid", "out_mask", "out_small", "done")
TYPES = ((0, "select"), (1, "query"), (2, "transform"), (3, "next object"))


class TypedExecutor(nn.Module):
    def __init__(self, ops: int, d: int = 256, layers: int = 6, heads: int = 8, small_dim: int = 64, done: bool = False) -> None:
        super().__init__()
        self.done = nn.Embedding(2, d) if done else None                # Phase B: the cells a split has already taken
        self.grid = nn.ModuleList([nn.Embedding(11, d) for _ in range(2)])
        self.mask = nn.ModuleList([nn.Embedding(12, d) for _ in range(2)])
        self.small = nn.Embedding(49, d)
        self.small_slot = nn.Parameter(torch.randn(4, d) * 0.02)
        self.small_cond = nn.Embedding(49, small_dim)
        self.small_proj = nn.Linear(4 * small_dim, d)
        self.code = nn.Embedding(ops, d)
        self.summary = nn.Parameter(torch.randn(1, d) * 0.02)
        self.blocks = nn.ModuleList([AdaLNZeroBlock(d, heads, 4 * d, 0.0, grid_dim=S) for _ in range(layers)])
        self.norm = nn.LayerNorm(d)
        self.out_grid, self.out_mask, self.out_small = nn.Linear(d, 11), nn.Linear(d, 12), nn.Linear(d, 2 * 49)

    def forward(self, grids, masks, smalls, op, done=None):
        b = grids.shape[0]
        cells = self.grid[0](grids[:, 0].flatten(1)) + self.grid[1](grids[:, 1].flatten(1)) + self.mask[0](masks[:, 0].flatten(1)) + self.mask[1](masks[:, 1].flatten(1))
        if self.done is not None:
            cells = cells + self.done((done if done is not None else torch.zeros_like(grids[:, 0])).flatten(1))
        sm = smalls.flatten(1)                                                                                   # (B,4)
        code = self.code(op)
        cond = code + self.small_proj(self.small_cond(sm).flatten(1))
        x = torch.cat([cells, self.summary.expand(b, 1, -1), code[:, None], self.small(sm) + self.small_slot], dim=1)  # cells first: RoPE covers the first S*S tokens
        for blk in self.blocks:
            x = blk(x, cond)
        x = self.norm(x)
        return self.out_grid(x[:, : S * S]), self.out_mask(x[:, : S * S]), self.out_small(x[:, S * S]).view(b, 2, 49)


def held_out(task: np.ndarray, example: np.ndarray, held: int) -> np.ndarray:
    """The last min(held, max(1, n // 5)) examples of a task with n examples; a task with few examples keeps most for training."""
    n: dict = {}
    for t, e in zip(task, example):
        n[int(t)] = max(n.get(int(t), 0), int(e) + 1)
    return np.array([e >= n[int(t)] - min(held, max(1, n[int(t)] // 5)) for t, e in zip(task, example)])


def build(saved: dict) -> TypedExecutor:
    """The model a checkpoint holds; version 3 (Phase B) has the taken-cells input."""
    return TypedExecutor(saved["ops"], saved["d"], saved["layers"], done=saved.get("version", 2) >= 3)


def loss_and_right(model, batch):
    grids, masks, smalls, op, typ, og, om, osm, done = [t.long() for t in batch]
    lg, lm, ls = model(grids, masks, smalls, op, done)
    active = ((grids != PAD).any(dim=1) | (og != PAD) | (masks != 0).any(dim=1) | (om != 0) | (done != 0)).flatten(1)
    area = active.sum(dim=1).clamp(min=1)
    ce_g = F.cross_entropy(lg.float().flatten(0, 1), og.flatten(), reduction="none").view(len(op), -1).sum(dim=1) / area
    ce_m = F.cross_entropy(lm.float().flatten(0, 1), om.flatten(), reduction="none").view(len(op), -1).sum(dim=1) / area
    ce_s = F.cross_entropy(ls.float().flatten(0, 1), osm.flatten(), reduction="none").view(len(op), -1).mean(dim=1)
    loss = torch.where(typ == 2, ce_g, torch.where((typ == 0) | (typ == 3), ce_m, ce_s)).mean()
    with torch.no_grad():
        rg = (lg.argmax(-1) == og.flatten(1)).all(dim=1)
        rm = (lm.argmax(-1) == om.flatten(1)).all(dim=1)
        rs = (ls.argmax(-1) == osm).all(dim=1)
        right = torch.where(typ == 2, rg, torch.where((typ == 0) | (typ == 3), rm, rs))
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
    held = held_out(d["task"], d["example"], args.held)
    train_idx, test_idx = np.flatnonzero(~held), np.flatnonzero(held)
    if "done" not in d:
        d["done"] = np.zeros_like(d["out_mask"])
    gpu = [torch.from_numpy(np.ascontiguousarray(d[k])).to(device) for k in FIELDS]            # kept small on the card; a batch is cast in loss_and_right
    phase_b = bool((d["type"] == 3).any())
    model = TypedExecutor(len(d["ops"]), args.d, args.layers, done=phase_b).to(device)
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
        return {name: round(100 * float(right[typ == k].float().mean()), 2) for k, name in TYPES if bool((typ == k).any())}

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
    torch.save({"state": model.state_dict(), "ops": int(len(d["ops"])), "d": args.d, "layers": args.layers, "version": 3 if phase_b else 2}, args.out / "executor.pt")
    final = gate()
    (args.out / "gate1.json").write_text(json.dumps({"held-out exact %": final, "passes 95% on every type": all(v >= 95 for v in final.values())}, indent=1))
    print(json.dumps({"gate 1": final}), flush=True)


if __name__ == "__main__":
    main()
