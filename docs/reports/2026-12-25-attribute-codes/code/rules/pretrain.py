#!/usr/bin/env python3
"""Train one learner (scripts/rules/nets.py) on the first R known rules of a seed.

Every run sees the same number of distinct pairs (--pairs, divided over its rules) and takes the same number of updates on the same
number of output grids, so runs differ only in how many rules those pairs show. A code learner takes a batch of pairs with their
rules' codes. The in-context learner takes a quarter as many groups: 1 to --examples example pairs of one rule and four new inputs. With
--views it sees every group turned or flipped at random and with its nine colours permuted, as models for ARC are trained. A code learner
with --views learns every rule also in each of the 43 other views of nets.Views, as so many more rules with codes of their own.

    python scripts/rules/pretrain.py --kind split --rules 128 --seed 0 --out runs/rules/split_r128_s0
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
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nets  # noqa: E402
import world  # noqa: E402


READS = ("in_context", "split_in_context", "wide_split_in_context")                                 # the learners that read examples and have no code


class Known:
    """Pairs of the known rules on the device: x, y (R,m,100) uint8 and the mark of the changed objects read from each pair."""

    def __init__(self, rules, m: int, seed: str, device, workers: int = 64) -> None:
        x, y = world.pairs(rules, m, seed, workers=workers)
        self.x, self.y = torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)
        self.mark = torch.cat([world.observed(a.long(), b.long()) for a, b in zip(self.x.flatten(0, 1).split(65536), self.y.flatten(0, 1).split(65536))]).view(self.x.shape)
        self.rules, self.m, self.device = len(rules), m, device

    def take(self, rule, k):
        return self.x[rule, k].long(), self.y[rule, k].long(), self.mark[rule, k]

    def batch(self, n: int):
        rule = torch.randint(self.rules, (n,), device=self.device)
        return rule, *self.take(rule, torch.randint(self.m, (n,), device=self.device))


def optimizer(model, lr: float, steps: int, warmup: int, decay: float = 0.05):
    matrix = [p for n, p in model.named_parameters() if p.requires_grad and p.ndim == 2 and not n.endswith("table") and "places" not in n and "colour" not in n]
    ids = {id(p) for p in matrix}
    rest = [p for p in model.parameters() if p.requires_grad and id(p) not in ids]
    opt = torch.optim.AdamW([{"params": matrix, "weight_decay": decay}, {"params": rest, "weight_decay": 0.0}], lr=lr, betas=(0.9, 0.99), fused=next(model.parameters()).is_cuda)
    return opt, torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warmup) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps)))))


def step_loss(model, kind: str, data: Known, batch: int, examples: int, noise: float, prior: float, views: nets.Views | None = None):
    """(loss to descend, share of exactly right grids) of one batch."""
    if kind in READS:
        b, n = batch // 4, int(torch.randint(1, examples + 1, (1,)))
        rule = torch.randint(data.rules, (b, 1), device=data.device)
        x, y, mark = data.take(rule, torch.randint(data.m, (b, n + 4), device=data.device))
        if views is not None:
            x, y = views.at_random(x, y)
            mark = world.observed(x, y)
        if kind != "in_context":
            pick, drawn, _ = model.halves(x[:, :n], y[:, :n], mark[:, :n], x[:, n:], mark[:, n:])
            x, y, mark, pick, drawn = x[:, n:], y[:, n:], mark[:, n:], pick.float(), drawn.float()
            there, want = x != 0, torch.where(nets.still(x, mark), torch.zeros_like(y), y)
            a = F.binary_cross_entropy_with_logits(pick, mark.float(), reduction="none") * there
            right = (((pick > 0) == mark) | ~there).all(-1) & (drawn.argmax(-1) == want).all(-1)
            return a.sum(-1).mean() / nets.CELLS + F.cross_entropy(drawn.flatten(0, 2), want.flatten()), right.float().mean()
        z = model(x[:, :n], y[:, :n], x[:, n:]).float()
        want = y[:, n:]
        return F.cross_entropy(z.flatten(0, 2), want.flatten()), (z.argmax(-1) == want).all(-1).float().mean()
    rule, x, y, mark = data.batch(batch)
    if views is not None:
        view = torch.randint(len(views), (batch,), device=data.device)
        rule, x, y, mark = rule * len(views) + view, views.on(x, view), views.on(y, view), views.mark_on(mark, view)
    if kind == "one_code":
        code = model.code(rule, noise)
        loss, right = model.loss(x, y, code)
        return loss.mean() / nets.CELLS + prior * code.square().mean(), right.float().mean()
    where, what = model.where(rule, noise), model.what(rule, noise)
    a, right_a = model.select_loss(x, mark, where)
    b, right_b = model.act_loss(x, y, mark, what)
    return (a.mean() + b.mean()) / nets.CELLS + prior * (where.square().mean() + what.square().mean()), (right_a & right_b).float().mean()


@torch.no_grad()
def known_exact(model, kind: str, fresh: Known, examples: int = 3, codes: int = 1) -> float:
    """Share of fresh pairs of the known rules answered exactly: with the rule's own codes, or from `examples` pairs in context. `codes` is
    how many codes a rule has, one a view; the first is that of the grid as it is."""
    model.eval()
    right = []
    with torch.autocast(fresh.x.device.type, dtype=torch.bfloat16):
        if kind in READS:
            for r in torch.arange(fresh.rules, device=fresh.device).split(64):
                x, y = fresh.x[r].long(), fresh.y[r].long()
                right.append((model(x[:, :examples], y[:, :examples], x[:, examples:]).argmax(-1) == y[:, examples:]).all(-1).float().mean(1))
        else:
            rule = torch.arange(fresh.rules, device=fresh.device).repeat_interleave(fresh.m) * codes
            for r, x, y in zip(rule.split(4096), fresh.x.flatten(0, 1).split(4096), fresh.y.flatten(0, 1).split(4096)):
                x, y = x.long(), y.long()
                out = model.answer(x, model.code(r)) if kind == "one_code" else model.answer(x, model.where(r), model.what(r))[0]
                right.append((out == y).all(-1).float())
    model.train()
    return round(100 * float(torch.cat(right).mean()), 2)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--kind", choices=tuple(nets.KINDS), required=True)
    parser.add_argument("--rules", type=int, required=True, help="known rules")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--world", type=Path, default=Path("data/rules"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pairs", type=int, default=1 << 20, help="distinct pairs over all known rules")
    parser.add_argument("--steps", type=int, default=20000)
    parser.add_argument("--batch", type=int, default=512, help="output grids an update")
    parser.add_argument("--examples", type=int, default=6, help="in context: at most this many example pairs")
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--warmup", type=int, default=500)
    parser.add_argument("--noise", type=float, default=0.1, help="noise added to a code in training")
    parser.add_argument("--prior", type=float, default=1e-3, help="weight of the mean square of the codes")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--workers", type=int, default=64)
    parser.add_argument("--views", action="store_true", help="in context: random turns, flips and colours of every group; with codes: every rule in all 44 views, a code each")
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument("--log-every", type=int, default=500)
    args = parser.parse_args()
    device = torch.device(args.device)
    views = nets.Views(device) if args.views else None
    codes = len(views) if args.views and args.kind not in READS else 1
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    torch.set_float32_matmul_precision("high")
    info = json.loads((args.world / "rules.json").read_text())
    rules = world.known(info, args.rules, args.seed)
    started = time.time()
    data = Known(rules, max(1, args.pairs // len(rules)), f"known/{args.seed}", device, args.workers)
    fresh = Known(rules, max(11, 4096 // len(rules)), f"fresh/{args.seed}", device, args.workers)
    made = time.time() - started
    torch.manual_seed(args.seed)
    model = nets.build(args.kind, len(rules) * codes).to(device)
    opt, schedule = optimizer(model, args.lr, args.steps, args.warmup)
    run = step_loss if args.no_compile else torch.compile(step_loss)
    if not args.no_compile and args.kind in READS:                      # a graph a number of examples: only the networks are compiled
        run = step_loss
        for net in ((model,) if args.kind == "in_context" else (model.selector, model.executor)):
            net.forward = torch.compile(net.forward, dynamic=False)
    args.out.mkdir(parents=True, exist_ok=True)
    log = (args.out / "train.jsonl").open("w")
    print(json.dumps({"kind": args.kind, "known rules": len(rules), "pairs a rule": data.m, "parameters without codes": nets.size(model), "seconds to make the pairs": round(made, 1)}), flush=True)
    total, exact, started = 0.0, 0.0, time.time()
    for step in range(1, args.steps + 1):
        with torch.autocast(device.type, dtype=torch.bfloat16):
            loss, right = run(model, args.kind, data, args.batch, args.examples, args.noise, args.prior, views)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); schedule.step()
        total, exact = total + loss.detach(), exact + right.detach()
        if step % args.log_every == 0 or step == args.steps:
            n = args.log_every if step % args.log_every == 0 else step % args.log_every
            row = {"step": step, "loss": round(float(total) / n, 5), "batch exact %": round(100 * float(exact) / n, 2), "seconds": round(time.time() - started)}
            if step % (10 * args.log_every) == 0 or step == args.steps:
                row["fresh pairs of known rules exact %"] = known_exact(model, args.kind, fresh, codes=codes)
            log.write(json.dumps(row) + "\n"); log.flush(); print(json.dumps(row), flush=True)
            total, exact = 0.0, 0.0
    torch.save({"model": model.state_dict(), "kind": args.kind, "rules": rules, "codes a rule": codes, "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}}, args.out / "model.pt")


if __name__ == "__main__":
    main()
