#!/usr/bin/env python3
"""Train the executor on the 58 operations of scripts/steps/world.py, one code an operation, many pairs each.

The pairs start from small patterns and from what 0 to 3 random operations make of them, the states a program passes through. The learner is
told which pairs belong to the same operation and nothing else.

    python scripts/steps/train.py --seed 0 --out runs/steps/base_s0
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE)]
import world  # noqa: E402

sys.path.append(str(HERE.parent / "rules"))
import nets  # noqa: E402
from pretrain import optimizer  # noqa: E402


class Executor(nn.Module):
    """A grid and a code in, a grid out."""

    def __init__(self, codes: int, size: int = 64) -> None:
        super().__init__()
        self.codes, self.net = nets.Codes(codes, size), nets.CodedGrid(256, 8, 4, size, world.COLOURS)

    def loss(self, x, y, code):
        """Loss in nats a grid (N,), and whether the whole grid is right (N,)."""
        z = self.net(x, code).float()
        return F.cross_entropy(z.flatten(0, 1), y.flatten(), reduction="none").view(len(x), -1).sum(1), (z.argmax(-1) == y).all(1)


def pool(each: int, seed: int, device, grow: int = 3) -> tuple[torch.Tensor, torch.Tensor]:
    """`each` pairs of every operation: x, y (58, each, 100) uint8."""
    generator = torch.Generator(device).manual_seed(seed)
    xs, ys = [[] for _ in world.OPS], [[] for _ in world.OPS]
    while min(sum(map(len, v)) for v in xs) < each:
        g = world.grown(32768, grow, device, generator)
        for op in range(len(world.OPS)):
            if sum(map(len, xs[op])) < each:
                y, ok = world.operate(op, g)
                xs[op].append(g[ok].flatten(1).to(torch.uint8)); ys[op].append(y[ok].flatten(1).to(torch.uint8))
    return tuple(torch.stack([torch.cat(v)[:each] for v in side]) for side in (xs, ys))


@torch.no_grad()
def exact(model, x, y, first: int = 0) -> torch.Tensor:
    """(R,m,100) pairs of the codes numbered from `first` -> share right a code (R,)."""
    r, m = x.shape[:2]
    code = torch.arange(first, first + r, device=x.device).repeat_interleave(m)
    right = [model.loss(a.long(), b.long(), model.codes(c))[1] for a, b, c in zip(x.flatten(0, 1).split(8192), y.flatten(0, 1).split(8192), code.split(8192))]
    return torch.cat(right).view(r, m).float().mean(1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--each", type=int, default=16384, help="pairs of an operation")
    parser.add_argument("--steps", type=int, default=20000)
    parser.add_argument("--batch", type=int, default=512)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--noise", type=float, default=0.1)
    parser.add_argument("--prior", type=float, default=1e-3)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--no-compile", action="store_true")
    args = parser.parse_args()
    device = torch.device(args.device)
    torch.manual_seed(args.seed); torch.set_float32_matmul_precision("high")
    x, y = pool(args.each, 10 + args.seed, device)
    fx, fy = pool(128, 900 + args.seed, device)
    torch.manual_seed(args.seed)
    model = Executor(len(world.OPS)).to(device)
    opt, schedule = optimizer(model, args.lr, args.steps, 500)

    def step_loss(op, a, b):
        code = model.codes(op, args.noise)
        loss, right = model.loss(a, b, code)
        return loss.mean() / world.CELLS + args.prior * code.square().mean(), right.float().mean()
    run, started = step_loss if args.no_compile else torch.compile(step_loss), time.time()
    args.out.mkdir(parents=True, exist_ok=True)
    print(json.dumps({"operations": len(world.OPS), "pairs an operation": args.each, "parameters without codes": sum(p.numel() for n, p in model.named_parameters() if not n.endswith("table"))}), flush=True)
    rows = []
    for step in range(1, args.steps + 1):
        op, k = torch.randint(len(world.OPS), (args.batch,), device=device), torch.randint(args.each, (args.batch,), device=device)
        with torch.autocast(device.type, dtype=torch.bfloat16):
            loss, right = run(op, x[op, k].long(), y[op, k].long())
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); schedule.step()
        if step % max(1, args.steps // 10) == 0:
            model.eval()
            with torch.autocast(device.type, dtype=torch.bfloat16):
                by = 100 * exact(model, fx, fy)
            model.train()
            worst = by.argsort()[:3].tolist()
            rows.append({"step": step, "loss": round(float(loss.detach()), 5), "fresh pairs exact %": round(float(by.mean()), 2), "worst": {world.OPS[o]: round(float(by[o]), 1) for o in worst}, "seconds": round(time.time() - started)})
            print(json.dumps(rows[-1]), flush=True)
    torch.save({"model": model.state_dict(), "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}, "rows": rows}, args.out / "model.pt")


if __name__ == "__main__":
    main()
