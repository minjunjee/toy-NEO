#!/usr/bin/env python3
"""Learn the 62 test rules into the weights from n pairs each: the other way to take on new rules, and the sleep of a stream of them.

From a trained learner (--run): every weight is trained on the n pairs of each new rule (half of a batch) and on pairs of the rules it
knows (the other half). The code learners start the new rules' codes from what `fewshot.py`'s ladder finds on the same pairs, so a new
rule is first met with frozen weights and then absorbed. From nothing (--scratch KIND): the same new pairs, random weights, no known
rule: what the n pairs are worth without knowledge.

The n pairs are the first support drawn for each rule in data/rules/test.npz, the queries are the same as in fewshot.py.

With --share-parts (split only) the rules that truly have the same WHERE part share one WHERE code, and the same for WHAT. A learner is
never told this; it is the best that merging codes could do, a bound to know before building it. Written to shared_n<n>.json.

    python scripts/rules/absorb.py --run runs/rules/split_r128_s0 --n 10
    python scripts/rules/absorb.py --scratch split --n 10 --seed 0 --out runs/rules/scratch_split_s0
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fewshot  # noqa: E402
import nets  # noqa: E402
import pretrain  # noqa: E402
import world  # noqa: E402


class Mixed:
    """New pairs (rules, n, 100) beside a memory of known rules; the new rules are numbered after the known ones."""

    def __init__(self, x, y, mark, memory: pretrain.Known | None) -> None:
        self.x, self.y, self.mark, self.memory = x, y, mark, memory
        self.new, self.n, self.device, self.first = len(x), x.shape[1], x.device, memory.rules if memory else 0

    def batch(self, size: int):
        half = size // 2 if self.memory else size
        rule, k = torch.randint(self.new, (half,), device=self.device), torch.randint(self.n, (half,), device=self.device)
        mine = (rule + self.first, self.x[rule, k], self.y[rule, k], self.mark[rule, k])
        return mine if not self.memory else tuple(torch.cat(p) for p in zip(mine, self.memory.batch(size - half)))

    def groups(self, size: int, examples: int):
        """For the in-context learner: (examples x, y, new inputs, their outputs) of `size` new rules, each pair used once a group."""
        e = int(torch.randint(1, min(examples, self.n - 1) + 1, (1,)))
        q = min(4, self.n - e)
        rule = torch.randint(self.new, (size, 1), device=self.device)
        k = torch.rand(size, self.n, device=self.device).argsort(1)[:, : e + q]
        x, y = self.x[rule, k], self.y[rule, k]
        return x[:, :e], y[:, :e], x[:, e:], y[:, e:]


def in_context_loss(model, data: Mixed, batch: int, examples: int):
    ex, ey, qx, want = data.groups(batch // 8 if data.memory else batch // 4, examples)
    z = model(ex, ey, qx).float()
    loss, right = F.cross_entropy(z.flatten(0, 2), want.flatten()), (z.argmax(-1) == want).all(-1).float().mean()
    if data.memory:
        loss = 0.5 * loss + 0.5 * pretrain.step_loss(model, "in_context", data.memory, batch // 2, examples, 0.0, 0.0)[0]
    return loss, right


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path)
    parser.add_argument("--scratch", choices=tuple(nets.KINDS))
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--seed", type=int, default=0, help="with --scratch; a run brings its own")
    parser.add_argument("--out", type=Path, help="with --scratch: the folder for the result")
    parser.add_argument("--world", type=Path, default=Path("data/rules"))
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--batch", type=int, default=512)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--memory", type=int, default=1 << 17, help="pairs of known rules kept for replay, over all of them")
    parser.add_argument("--noise", type=float, default=0.1)
    parser.add_argument("--prior", type=float, default=1e-3)
    parser.add_argument("--share-parts", action="store_true", help="one code a true part, over known and new rules")
    parser.add_argument("--fit-steps", type=int, default=300)
    parser.add_argument("--fit-lr", type=float, default=0.3)
    parser.add_argument("--fit-prior", type=float, default=0.1)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--workers", type=int, default=64)
    args = parser.parse_args()
    if bool(args.run) == bool(args.scratch):
        raise SystemExit("give --run or --scratch")
    if args.share_parts and (args.scratch or json.loads((args.run / "fewshot.json").read_text())["kind"] != "split"):
        raise SystemExit("only the split learner has a WHERE code and a WHAT code to share")
    device = torch.device(args.device)
    torch.set_float32_matmul_precision("high")
    tests = fewshot.Tests.saved(args.world, device)
    support = tests.supports[args.n][:, 0]                                        # (rules, n): the first draw
    rows = torch.arange(tests.rules, device=device)[:, None]
    new = (tests.x[rows, support], tests.y[rows, support], tests.mark[rows, support])
    started = time.time()
    if args.run:
        model, saved = fewshot.load(args.run, device)
        kind, rules, seed = saved["kind"], saved["rules"], saved["args"]["seed"]
        memory = pretrain.Known(rules, max(1, args.memory // len(rules)), f"known/{seed}", device, args.workers)
        if kind != "in_context":
            tests.supports = {args.n: support[:, None]}
            codes = {}
            with torch.autocast(device.type, dtype=torch.bfloat16):
                fewshot.coded(model, kind, tests, args.fit_steps, args.fit_lr, args.fit_prior, keep=codes)
            for name, table in codes[args.n].items():
                part = {"where": "where", "what": "what", "code": "code"}[name]
                old = getattr(model, part)
                old.table = torch.nn.Parameter(torch.cat([old.table.detach(), table[:, 0].to(old.table.dtype)]))
        if args.share_parts:
            everyone = [tuple(r) for r in rules] + [tuple(r) for r in tests.names]
            for side, table in enumerate((model.where, model.what)):
                number = {p: i for i, p in enumerate(dict.fromkeys(r[side] for r in everyone))}
                table.share(torch.tensor([number[r[side]] for r in everyone], device=device), len(number), len(rules))
        model.requires_grad_(True)
    else:
        kind, rules, seed, memory = args.scratch, [], args.seed, None
        torch.manual_seed(seed)
        model = nets.build(kind, tests.rules).to(device)
    torch.manual_seed(seed + 1000 * args.n)
    data = Mixed(*new, memory)
    fresh = pretrain.Known(rules, max(11, 4096 // len(rules)), f"fresh/{seed}", device, args.workers) if rules else None
    before = pretrain.known_exact(model, kind, fresh) if fresh else None
    model.train()
    opt, schedule = pretrain.optimizer(model, args.lr, args.steps, max(1, args.steps // 20))
    step_loss = (lambda: in_context_loss(model, data, args.batch, 6)) if kind == "in_context" else (lambda: pretrain.step_loss(model, kind, data, args.batch, 6, args.noise, args.prior))
    if kind == "in_context" and args.n < 2:
        raise SystemExit("in context needs a pair to read and a pair to answer")
    trace = []
    for step in range(1, args.steps + 1):
        with torch.autocast(device.type, dtype=torch.bfloat16):
            loss, right = step_loss()
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); schedule.step()
        if step % max(1, args.steps // 8) == 0:
            trace.append([step, round(float(loss.detach()), 5), round(100 * float(right), 1)])
    model.eval()
    with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16):
        if kind == "in_context":
            tests.supports = {args.n: support[:, None]}
            got = fewshot.in_context(model, tests)["in context"][args.n][:, 0]
        else:
            new_ones = torch.arange(len(rules), len(rules) + tests.rules, device=device)
            tables = [model.where(new_ones), model.what(new_ones)] if kind == "split" else [model.code(new_ones)]
            answer = (lambda x, a, b: model.answer(x, a, b)[0]) if kind == "split" else model.answer
            got = fewshot.ask(answer, tests, [t[:, None] for t in tables])[:, 0]
    groups = list(dict.fromkeys(tests.kinds.tolist()))
    out = {"run": args.run.name if args.run else f"scratch {kind}", "kind": kind, "known rules": len(rules), "seed": seed, "n": args.n, "steps": args.steps, "seconds": round(time.time() - started),
           "accuracy %": {g: round(100 * float(got[torch.from_numpy(tests.kinds == g).to(device)].mean()), 2) for g in groups}, "per rule %": [round(100 * float(v), 1) for v in got],
           "known rules exact % before and after": [before, pretrain.known_exact(model, kind, fresh)] if fresh else None, "step, loss, batch exact %": trace}
    folder = args.out or args.run
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{'shared' if args.share_parts else 'absorb'}_n{args.n}.json").write_text(json.dumps(out))
    print(json.dumps({k: v for k, v in out.items() if k != "per rule %"}), flush=True)


if __name__ == "__main__":
    main()
