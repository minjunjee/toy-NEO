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
    def __init__(self, ops: int, d: int = 256, layers: int = 6, heads: int = 8, small_dim: int = 64, done: bool = False, loops: int = 1,
                 carry: str = "gate", detach: bool = True) -> None:
        super().__init__()
        # passes (src/models/neo_arc.py, loop_gate): the blocks run `loops` times with the same weights; from the second pass the last
        # pass's output, detached and multiplied by a gate that starts at zero, is added to the input tokens, so with the gate at zero
        # every pass is the first pass and a one-pass model can go on training with more passes from what it does
        # carry "linear": the last pass enters through a layer norm and a linear map that starts at zero, so the model can learn which
        # directions of it to pass on; a single gate only tests passing all of it back. detach False lets the gradient run through passes
        self.loops, self.carry, self.detach = loops, carry, detach
        self.carry_gate = nn.Parameter(torch.zeros(1)) if loops > 1 and carry == "gate" else None
        if loops > 1 and carry == "linear":
            self.carry_norm, self.carry_proj = nn.LayerNorm(d), nn.Linear(d, d)
            nn.init.zeros_(self.carry_proj.weight); nn.init.zeros_(self.carry_proj.bias)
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
        return self.passes(grids, masks, smalls, op, done)[-1]

    def passes(self, grids, masks, smalls, op, done=None):
        """Head logits after every pass."""
        b = grids.shape[0]
        cells = self.grid[0](grids[:, 0].flatten(1)) + self.grid[1](grids[:, 1].flatten(1)) + self.mask[0](masks[:, 0].flatten(1)) + self.mask[1](masks[:, 1].flatten(1))
        if self.done is not None:
            cells = cells + self.done((done if done is not None else torch.zeros_like(grids[:, 0])).flatten(1))
        sm = smalls.flatten(1)                                                                                   # (B,4)
        code = self.code(op)
        cond = code + self.small_proj(self.small_cond(sm).flatten(1))
        x0 = torch.cat([cells, self.summary.expand(b, 1, -1), code[:, None], self.small(sm) + self.small_slot], dim=1)  # cells first: RoPE covers the first S*S tokens
        out, carry = [], None
        for _ in range(self.loops):
            if carry is None:
                x = x0
            else:
                c = carry.detach() if self.detach else carry
                x = x0 + (self.carry_gate * c if self.carry == "gate" else self.carry_proj(self.carry_norm(c)))
            for blk in self.blocks:
                x = blk(x, cond)
            carry = x
            x = self.norm(x)
            out.append((self.out_grid(x[:, : S * S]), self.out_mask(x[:, : S * S]), self.out_small(x[:, S * S]).view(b, 2, 49)))
        return out


def held_out(task: np.ndarray, example: np.ndarray, held: int) -> np.ndarray:
    """The last min(held, max(1, n // 5)) examples of a task with n examples; a task with few examples keeps most for training."""
    n: dict = {}
    for t, e in zip(task, example):
        n[int(t)] = max(n.get(int(t), 0), int(e) + 1)
    return np.array([e >= n[int(t)] - min(held, max(1, n[int(t)] // 5)) for t, e in zip(task, example)])


def build(saved: dict) -> TypedExecutor:
    """The model a checkpoint holds; version 3 (Phase B) has the taken-cells input."""
    return TypedExecutor(saved["ops"], saved["d"], saved["layers"], done=saved.get("version", 2) >= 3, loops=saved.get("loops", 1),
                         carry=saved.get("carry", "gate"), detach=saved.get("detach", True))


def loss_and_right(model, batch):
    """Loss averaged over the passes (every pass is supervised); exactness of the last pass."""
    grids, masks, smalls, op, typ, og, om, osm, done = [t.long() for t in batch]
    outs = model.passes(grids, masks, smalls, op, done)
    active = ((grids != PAD).any(dim=1) | (og != PAD) | (masks != 0).any(dim=1) | (om != 0) | (done != 0)).flatten(1)
    area = active.sum(dim=1).clamp(min=1)
    loss = 0.0
    for lg, lm, ls in outs:
        ce_g = F.cross_entropy(lg.float().flatten(0, 1), og.flatten(), reduction="none").view(len(op), -1).sum(dim=1) / area
        ce_m = F.cross_entropy(lm.float().flatten(0, 1), om.flatten(), reduction="none").view(len(op), -1).sum(dim=1) / area
        ce_s = F.cross_entropy(ls.float().flatten(0, 1), osm.flatten(), reduction="none").view(len(op), -1).mean(dim=1)
        loss = loss + torch.where(typ == 2, ce_g, torch.where((typ == 0) | (typ == 3), ce_m, ce_s)).mean() / len(outs)
    lg, lm, ls = outs[-1]
    with torch.no_grad():
        rg = (lg.argmax(-1) == og.flatten(1)).all(dim=1)
        rm = (lm.argmax(-1) == om.flatten(1)).all(dim=1)
        rs = (ls.argmax(-1) == osm).all(dim=1)
        right = torch.where(typ == 2, rg, torch.where((typ == 0) | (typ == 3), rm, rs))
    return loss, right


def row_loss_and_right(model, batch):
    """As loss_and_right, but the loss of every row (averaged over the passes) instead of the batch mean; used where rows of several
    operations are fitted side by side (scripts/arc/typed_holdout.py)."""
    grids, masks, smalls, op, typ, og, om, osm, done = [t.long() for t in batch]
    outs = model.passes(grids, masks, smalls, op, done)
    active = ((grids != PAD).any(dim=1) | (og != PAD) | (masks != 0).any(dim=1) | (om != 0) | (done != 0)).flatten(1)
    area = active.sum(dim=1).clamp(min=1)
    rows = 0.0
    for lg, lm, ls in outs:
        ce_g = F.cross_entropy(lg.float().flatten(0, 1), og.flatten(), reduction="none").view(len(op), -1).sum(dim=1) / area
        ce_m = F.cross_entropy(lm.float().flatten(0, 1), om.flatten(), reduction="none").view(len(op), -1).sum(dim=1) / area
        ce_s = F.cross_entropy(ls.float().flatten(0, 1), osm.flatten(), reduction="none").view(len(op), -1).mean(dim=1)
        rows = rows + torch.where(typ == 2, ce_g, torch.where((typ == 0) | (typ == 3), ce_m, ce_s)) / len(outs)
    lg, lm, ls = outs[-1]
    with torch.no_grad():
        rg = (lg.argmax(-1) == og.flatten(1)).all(dim=1)
        rm = (lm.argmax(-1) == om.flatten(1)).all(dim=1)
        rs = (ls.argmax(-1) == osm).all(dim=1)
        right = torch.where(typ == 2, rg, torch.where((typ == 0) | (typ == 3), rm, rs))
    return rows, right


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
    parser.add_argument("--loops", type=int, default=1)
    parser.add_argument("--init", type=Path, help="a checkpoint to go on from; its weights are loaded, a new pass gate starts at zero")
    parser.add_argument("--carry", choices=("gate", "linear"), default="gate")
    parser.add_argument("--no-detach", action="store_true")
    parser.add_argument("--hold-tasks", type=Path, help="json with 'folds', lists of task numbers; the tasks of --fold give no row to training or to gate 1")
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--compile", action="store_true", help="torch.compile the training step: same losses, about 1.8 times the speed")
    args = parser.parse_args()
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = torch.device("cuda")
    with np.load(args.steps) as f:
        d = {k: f[k] for k in f.files}
    held = held_out(d["task"], d["example"], args.held)
    held_tasks = sorted(int(t) for t in json.loads(args.hold_tasks.read_text())["folds"][args.fold]) if args.hold_tasks else []
    away = np.isin(d["task"], held_tasks)
    train_idx, test_idx = np.flatnonzero(~held & ~away), np.flatnonzero(held & ~away)
    if held_tasks:
        assert not np.isin(d["task"][train_idx], held_tasks).any() and not np.isin(d["task"][test_idx], held_tasks).any()
        print(f"held-out tasks {len(held_tasks)} (fold {args.fold}): {int(away.sum())} rows left out", flush=True)
    if "done" not in d:
        d["done"] = np.zeros_like(d["out_mask"])
    gpu = [torch.from_numpy(np.ascontiguousarray(d[k])).to(device) for k in FIELDS]            # kept small on the card; a batch is cast in loss_and_right
    phase_b = bool((d["type"] == 3).any())
    model = TypedExecutor(len(d["ops"]), args.d, args.layers, done=phase_b, loops=args.loops, carry=args.carry, detach=not args.no_detach).to(device)
    if args.init:
        missing, unexpected = model.load_state_dict(torch.load(args.init, map_location=device)["state"], strict=False)
        if unexpected or any(not k.startswith("carry_") for k in missing):
            raise ValueError(f"checkpoint does not fit: missing {missing}, unexpected {unexpected}")
        print(f"from {args.init}", flush=True)
    print(f"steps: train {len(train_idx)}, held {len(test_idx)}; operations {len(d['ops'])}; parameters {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    warm = max(1, args.iters // 50)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / args.iters))))
    tr = torch.tensor(train_idx, device=device)
    step_fn = torch.compile(loss_and_right) if args.compile else loss_and_right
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
            loss, right = step_fn(model, [t[j] for t in gpu])
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
        if it % 1000 == 0 or it == iters - 1:
            row = {"iter": it, "loss": round(float(loss), 4), "train exact": round(float(right.float().mean()), 3), "seconds": round(time.time() - start)}
            if model.carry_gate is not None:
                row["pass gate"] = round(float(model.carry_gate), 4)
            if getattr(model, "carry_proj", None) is not None:
                row["pass map norm"] = round(float(model.carry_proj.weight.norm()), 4)
            if it % 5000 == 0 or it == iters - 1:
                row["held-out exact %"] = gate()
            print(json.dumps(row), flush=True)
    if args.profile:
        print("ms an iteration", round(1000 * (time.time() - start) / iters, 1))
        return
    args.out.mkdir(parents=True, exist_ok=True)
    torch.save({"state": model.state_dict(), "ops": int(len(d["ops"])), "d": args.d, "layers": args.layers, "version": 3 if phase_b else 2, "loops": args.loops,
                "carry": args.carry, "detach": not args.no_detach, "held_tasks": held_tasks}, args.out / "executor.pt")
    final = gate()
    (args.out / "gate1.json").write_text(json.dumps({"held-out exact %": final, "passes 95% on every type": all(v >= 95 for v in final.values())}, indent=1))
    print(json.dumps({"gate 1": final}), flush=True)


if __name__ == "__main__":
    main()
