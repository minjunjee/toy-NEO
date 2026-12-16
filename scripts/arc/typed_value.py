#!/usr/bin/env python3
"""A value for the stage-3 search (scripts/arc/typed_think.py): a network of its own, sharing nothing with the programmer, that reads an
executed state (every register on every demonstration, the target) and scores how likely it lies on a path to the target.

Why: with every operation of a family run (think --exhaustive), the right child is executed but the beam keeps children by the
programmer's operation score, which puts the right operation 28th to 274th on new tasks; many of the steps missed make a small value or a
selection, so the distance of the grid to the target cannot tell them apart (log, 12-16 21:54).

Training, listwise. A program found for a task (a real plan, or one the search found on an ARC training task or a dream) is run by the
frozen step model; at each of its steps the parent state has one right child (the program's next step) and siblings: the actions the
programmer ranks highest there other than the right one, and random operations of the right step's family, all executed. The value of
the right child must be the highest of the group (cross-entropy over the group). The validation tasks' programs are never used.

    python scripts/arc/typed_value.py train --programmer runs/think_ei_r1 --executor runs/typed_exec_b_loop1 --out runs/value_s0
    python scripts/arc/typed_think.py search --run runs/think_ei_r1 --executor runs/typed_exec_b_loop1 --value runs/value_s0 --exhaustive
"""
from __future__ import annotations

import argparse
import json
import math
import pickle
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import typed_think as T  # noqa: E402


class Value(nn.Module):
    """The programmer's state reader (cell tokens with 2D RoPE, register summary tokens), weights of its own, and one score."""

    def __init__(self, ops: int, d: int = 128, layers: int = 3, heads: int = 4) -> None:
        super().__init__()
        self.reader = T.Programmer(ops, d, layers, heads)
        self.head = nn.Linear(d, 1)

    def forward(self, st: dict) -> torch.Tensor:
        summary, _ = self.reader.encode(st)
        return self.head(summary).squeeze(-1)


def load_value(path: Path, device):
    saved = torch.load(path / "value.pt", map_location=device)
    v = Value(saved["ops"], saved["d"], saved["layers"], saved["heads"]).to(device)
    v.load_state_dict(saved["state"]); v.eval()
    return v


@torch.no_grad()
def scores(value, states: list, device, batch: int = 256) -> list:
    out = []
    for s in range(0, len(states), batch):
        st = T.batch_states(states[s: s + batch], device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out.extend(value(st).float().cpu().tolist())
    return out


@torch.no_grad()
def proposals(prog, parents: list, fam_ops, allowed, sigs, n_ops: int, op_type, k_top: int, k_rand: int, gold_fams: list, rng) -> list:
    """Per parent (regs_by_demo, inputs, outputs, acts): up to k_top of the programmer's best actions (families 2, operations 6 each,
    pointer's first choice) and k_rand random actions of the given family."""
    device = next(prog.parameters()).device
    states = [T.state_arrays(r, list(x), list(y), T.maker_ids(a, n_ops)) for r, x, y, a in parents]
    st = T.batch_states(states, device)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        summary, rtok = prog.encode(st)
    summary, rtok = summary.float(), rtok.float()
    flp = F.log_softmax(prog.families(summary), -1)
    role_kind = torch.tensor(T.ROLE_KIND, device=device)
    out = []
    for i, (regs, _, _, _) in enumerate(parents):
        have = {k: sum(1 for kk, _ in regs[0] if kk == k) for k in range(4)}
        cand = []
        fams = [f for f in torch.argsort(flp[i], descending=True).tolist() if f not in T.FIXED][:2]
        for f in fams + [gold_fams[i]]:
            if f in T.FN and have[T.KIND["list"]] == 0:
                continue
            ok_ops = [o for o in torch.nonzero(fam_ops[f] & allowed).flatten().tolist()
                      if sigs[o][0] <= have[T.KIND["grid"]] and sigs[o][2] <= have[T.KIND["small"]] and sigs[o][1] - (1 if f in T.FN else 0) <= have[T.KIND["cells"]]]
            if not ok_ops:
                continue
            if f != gold_fams[i] or len(cand) < k_top:
                ol = prog.operations(summary[i: i + 1], torch.tensor([f], device=device)).float()[0]
                top = sorted(ok_ops, key=lambda o: -float(ol[o]))[:6]
                cand += [(f, o) for o in top]
            if f == gold_fams[i]:
                cand += [(f, o) for o in rng.sample(ok_ops, min(k_rand, len(ok_ops)))]
        out.append(list(dict.fromkeys(cand)))
    # registers bound by the pointer's first choice, one role at a time for every candidate of every parent together
    flat = [(i, f, o, T.roles(f, sigs[o]), []) for i, cs in enumerate(out) for f, o in cs]
    chosen = torch.zeros(len(flat), summary.shape[1], device=device)
    for pos in range(max((len(c[3]) for c in flat), default=0)):
        live = [n for n, c in enumerate(flat) if pos < len(c[3]) and c[4] is not None]
        if not live:
            break
        idx = torch.tensor([flat[n][0] for n in live], device=device)
        fam = torch.tensor([flat[n][1] for n in live], device=device)
        op = torch.tensor([flat[n][2] for n in live], device=device)
        role = torch.tensor([flat[n][3][pos] for n in live], device=device)
        pl = prog.pointer(summary[idx], rtok[idx], fam, op, role, chosen[live]).float()
        okr = st["r_keep"][idx] & (st["r_kind"][idx, 0] == role_kind[role][:, None])
        best = pl.masked_fill(~okr, -1e9).argmax(-1)
        any_ok = okr.any(-1)
        for j, n in enumerate(live):
            if not bool(any_ok[j]):
                flat[n] = (flat[n][0], flat[n][1], flat[n][2], flat[n][3], None)
                continue
            r = int(best[j]); flat[n][4].append(r); chosen[n] = chosen[n] + rtok[flat[n][0], r]
    acts_by = [[] for _ in parents]
    for i, f, o, rs, args in flat:
        if args is not None and len(args) == len(rs):
            acts_by[i].append({"fam": f, "op": o, "args": args})
    return acts_by


def train(args) -> None:
    torch.manual_seed(args.seed); random.seed(args.seed); np.random.seed(args.seed)
    rng = random.Random(args.seed)
    device = torch.device("cuda")
    saved = torch.load(args.programmer / "programmer.pt", map_location=device)
    engine, ops, op_type, index, tasks_of = T.load_engine(args.executor, Path(saved["steps_file"]), device)
    prog = T.Programmer(saved["ops"], saved["d"], saved["layers"]).to(device)
    prog.load_state_dict(saved["state"]); prog.eval()
    sigs = [T.signature(o) for o in ops]
    fam_ops = T.family_rule(op_type, sigs, device)
    _, _, _, _, rnames = T.op_index(Path(saved["steps_file"]))
    held_ids = {rnames.index(n) for n in saved["validation"] if n in rnames}
    allowed = torch.tensor([not (tasks_of[o] and tasks_of[o] <= held_ids) for o in range(len(ops))], device=device)
    eps = []
    for path in args.episodes:
        part = pickle.load(open(path, "rb"))
        if part["validation"] != saved["validation"]:
            raise ValueError("episode files hold out different validation tasks")
        eps += [e for e in part["episodes"] if len(e["actions"]) >= 1]
    t0 = time.time()
    regs = T.run_waves(engine, eps)
    keep = [k for k, e in enumerate(eps) if all(T.same_value(r[-1], (T.KIND["grid"], y)) for r, y in zip(regs[k], e["outputs"]))]
    print(f"programs {len(eps)}, reproduced by the step model {len(keep)}, run in {time.time() - t0:.0f} s", flush=True)
    samples = [(k, t) for k in keep for t in range(len(eps[k]["actions"]))]
    value = Value(len(ops), args.d, args.layers, args.heads).to(device)
    opt = torch.optim.AdamW(value.parameters(), lr=args.lr, weight_decay=0.05)
    warm = max(1, args.iters // 50)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / args.iters))))
    args.out.mkdir(parents=True, exist_ok=True)
    start, right_log = time.time(), []
    for it in range(args.iters):
        batch = [samples[i] for i in np.random.randint(len(samples), size=args.batch)]
        parents = [([r[: t + 1] for r in regs[k]], eps[k]["inputs"], eps[k]["outputs"], eps[k]["actions"][:t]) for k, t in batch]
        golds = [eps[k]["actions"][t] for k, t in batch]
        sibs = proposals(prog, parents, fam_ops, allowed, sigs, len(ops), op_type, args.k_top, args.k_rand, [g["fam"] for g in golds], rng)
        items, where = [], []
        for b, ((pr, x, y, a), g, ss) in enumerate(zip(parents, golds, sibs)):
            ss = [s for s in ss if not (s["fam"] == g["fam"] and s["op"] == g["op"] and s["args"] == g["args"])]
            for j, act in enumerate(ss):
                for d in range(len(pr)):
                    items.append((pr[d], act)); where.append((b, j))
            sibs[b] = ss
        vals = engine.run(items) if items else []
        got = {}
        for (b, j), v in zip(where, vals):
            got.setdefault((b, j), []).append(v)
        states, groups = [], []
        for b, ((pr, x, y, a), g, ss) in enumerate(zip(parents, golds, sibs)):
            k, t = batch[b]
            gold_state = T.state_arrays([r[: t + 2] for r in regs[k]], list(x), list(y), T.maker_ids(a + [g], len(ops)))
            group = [len(states)]; states.append(gold_state)
            for j, act in enumerate(ss):
                v = got.get((b, j))
                if v is None or any(z is None for z in v):
                    continue
                if all(T.same_value(z, r[t + 1]) for z, r in zip(v, regs[k])):
                    continue                                        # the same value as the right child: not a wrong choice
                group.append(len(states))
                states.append(T.state_arrays([r[: t + 1] + [z] for r, z in zip(pr, v)], list(x), list(y), T.maker_ids(a + [act], len(ops))))
            if len(group) > 1:
                groups.append(group)
        if not groups:
            continue
        st = T.batch_states(states, device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            sc = value(st).float()
        loss = 0.0
        for g in groups:
            loss = loss + F.cross_entropy(sc[g][None], torch.zeros(1, dtype=torch.long, device=device))
            right_log.append(float(sc[g].argmax() == 0))
        loss = loss / len(groups)
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(value.parameters(), 1.0); opt.step(); sched.step()
        if it % 200 == 0 or it == args.iters - 1:
            print(json.dumps({"iter": it, "loss": round(float(loss), 4), "right child ranked first": round(float(np.mean(right_log[-2000:])), 3),
                              "group size": round(len(states) / max(1, len(groups)), 1), "seconds": round(time.time() - start)}), flush=True)
    torch.save({"state": value.state_dict(), "ops": len(ops), "d": args.d, "layers": args.layers, "heads": args.heads, "validation": saved["validation"]}, args.out / "value.pt")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("train")
    p.add_argument("--programmer", type=Path, required=True)
    p.add_argument("--executor", type=Path, required=True)
    p.add_argument("--episodes", type=Path, nargs="+", default=[Path("data/arc/think_episodes.pkl"), Path("runs/think_ei_r1/harvest_arc.pkl"), Path("runs/think_ei_r1/harvest_dream.pkl")])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--iters", type=int, default=6000)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--k-top", type=int, default=12)
    p.add_argument("--k-rand", type=int, default=4)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--d", type=int, default=128)
    p.add_argument("--layers", type=int, default=3)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    {"train": train}[args.cmd](args)


if __name__ == "__main__":
    main()
