#!/usr/bin/env python3
"""A programmer that thinks with the frozen step model: it proposes a code, sees the grids the code makes, and goes on, backs off
or stops. Trained only on dreams: programs of random codes the frozen model runs on grids observed in training. Compared, at the
same number of code runs, with a programmer that plans without seeing what its codes make, and with a beam ordered by how many
cells differ from the outputs (scripts/carc/depth_search.py).

The step model is a frozen Compositional-ARC run trained without the original input (a step sees only its own grid). An
expansion is one code run on the three study inputs of a task at once.

Programmer. Input per study pair: the grid it is at, the pair's output, the codes run so far, the code just taken back (if any)
and an empty slot kept for a later condition (language). A transformer reads each pair's 100 cells with these few tokens; the
three pairs' summaries are averaged; the head gives a distribution over the K codes (append), back off, and stop. The blind
programmer is the same network whose grid is always the study input: it plans the whole program before anything is run.

Training. Supervised on dreams: a dream is 3 training inputs and a program of `--dream-min` to `--dream-max` random codes, the
outputs being what the frozen model makes; steps that leave every grid unchanged are not kept. Every thinking step of a dream is an
example (the next code, or stop at the end). With probability `--detour` a wrong code is inserted: the example after it is
"back off", and the one after that is the right code with the wrong one marked as taken back. Then `--rounds` rounds of expert
iteration: longer dreams are searched with the thinking programmer, and the programs it finds become new examples.

Search with the thinking programmer: a beam of `--width` programs over depth; at each depth the programmer scores every code for
every program in the beam, a child's score is its parent's plus log p(code) plus log(1 - p(back off)), and only the `--width`
best children are run (`--width` expansions per depth). A program that reproduces the three study outputs is the answer.
The blind programmer's beam runs nothing until a program ends; complete programs are run in score order until the budget is spent.

    python scripts/carc/think.py --run runs/carc10_hard_neo_em_k32_nc_s0 --tasks data/carc/depth_tasks.npz --out runs/think_s0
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
sys.path.insert(0, str(REPO / "src")); sys.path.insert(0, str(REPO / "scripts" / "arc")); sys.path.insert(0, str(REPO / "scripts" / "carc"))
from evaluate import load_run  # noqa: E402
from theory import run  # noqa: E402

S, P = 10, 12                                                      # grid side, longest program a programmer reads


class Programmer(nn.Module):
    def __init__(self, k: int, d: int = 192, layers: int = 4, heads: int = 6) -> None:
        super().__init__()
        self.k = k
        self.grid_emb, self.goal_emb = nn.Embedding(11, d), nn.Embedding(11, d)
        self.cell_pos = nn.Parameter(torch.randn(S * S, d) * 0.02)
        self.code_emb = nn.Embedding(k + 1, d)                     # k is padding
        self.step_pos = nn.Parameter(torch.randn(P, d) * 0.02)
        self.popped_emb = nn.Embedding(k + 1, d)                   # k: nothing taken back
        self.kind = nn.Parameter(torch.randn(4, d) * 0.02)         # cls, program, taken back, condition
        self.condition = nn.Parameter(torch.zeros(1, d))           # the empty slot for a later condition
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.0, batch_first=True, norm_first=True)
        self.body = nn.TransformerEncoder(layer, layers)
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, k + 2)                            # codes, back off (k), stop (k + 1)
        self.value = nn.Linear(d, P + 1)                           # steps still to go, 0..P

    def forward(self, grid: torch.Tensor, goal: torch.Tensor, prog: torch.Tensor, popped: torch.Tensor, with_value: bool = False):
        """grid, goal (B,3,S,S); prog (B,P) codes, -1 past the end; popped (B,) -1 for none -> logits (B,k+2)."""
        b = grid.shape[0]
        cells = self.grid_emb(grid.flatten(2)) + self.goal_emb(goal.flatten(2)) + self.cell_pos           # (B,3,100,d)
        code = prog.clamp(min=-1).masked_fill(prog < 0, self.k)
        progt = self.code_emb(code) + self.step_pos[: prog.shape[1]] + self.kind[1]                        # (B,P,d)
        pop = self.popped_emb(popped.masked_fill(popped < 0, self.k))[:, None] + self.kind[2]              # (B,1,d)
        cond = (self.condition + self.kind[3]).expand(b, 1, -1)
        cls = self.kind[0].expand(b, 1, -1)
        extra = torch.cat([cls, progt, pop, cond], dim=1)                                                  # (B,P+3,d)
        x = torch.cat([extra[:, None].expand(-1, 3, -1, -1), cells], dim=2).flatten(0, 1)                 # (B*3,P+3+100,d)
        pad = torch.cat([torch.zeros(b, 1, dtype=torch.bool, device=grid.device), prog < 0,
                         torch.zeros(b, 2 + S * S, dtype=torch.bool, device=grid.device)], dim=1)
        h = self.body(x, src_key_padding_mask=pad.repeat_interleave(3, 0))
        pooled = self.norm(h[:, 0]).view(b, 3, -1).mean(dim=1)
        return (self.head(pooled), self.value(pooled)) if with_value else self.head(pooled)


class Dreams:
    """Programs of random codes run by the frozen model on observed training inputs."""

    def __init__(self, model, inputs: np.ndarray, device, no_revisit: bool = False) -> None:
        self.model, self.device, self.no_revisit = model, device, no_revisit
        self.inputs = torch.tensor(inputs, device=device).long()
        self.k = model.size

    @torch.no_grad()
    def apply(self, grids: torch.Tensor, codes: torch.Tensor) -> torch.Tensor:
        return run(self.model, grids, torch.zeros_like(grids), codes)

    @torch.no_grad()
    def make(self, n: int, lo: int, hi: int):
        """-> path (n,hi+1,3,S,S) grids after every step, prog (n,hi) codes, length (n,), keep (n,) dreams with no idle step."""
        start = self.inputs[torch.randint(len(self.inputs), (n, 3), device=self.device)]
        length = torch.randint(lo, hi + 1, (n,), device=self.device)
        prog = torch.randint(self.k, (n, hi), device=self.device)
        prog = prog.masked_fill(torch.arange(hi, device=self.device)[None] >= length[:, None], -1)
        path = [start]
        keep = torch.ones(n, dtype=torch.bool, device=self.device)
        g = start
        for t in range(hi):
            on = prog[:, t] >= 0
            nxt = g.clone()
            if on.any():
                nxt[on] = self.apply(g[on].flatten(0, 1), prog[on, t].repeat_interleave(3)).view(-1, 3, S, S)
            keep &= ~(on & (nxt == g).flatten(1).all(dim=1))
            if self.no_revisit:                                     # a step back to a grid the dream was already at
                for old in path[:-1]:
                    keep &= ~(on & (nxt == old).flatten(1).all(dim=1))
            path.append(nxt); g = nxt
        keep &= ~(g == start).flatten(1).all(dim=1)
        return torch.stack(path, dim=1), prog, length, keep


def examples(dreams: Dreams, path, prog, length, detour: float, blind: bool):
    """One thinking step per dream: (grid, goal, prog prefix, popped, label)."""
    n, device = len(prog), prog.device
    k = dreams.k
    t = (torch.rand(n, device=device) * (length + 1).float()).long().clamp(max=length)                   # 0..length
    rows = torch.arange(n, device=device)
    goal = path[rows, length]
    grid = path[rows, 0] if blind else path[rows, t]
    prefix = prog.clone(); prefix[torch.arange(prog.shape[1], device=device)[None] >= t[:, None]] = -1
    label = torch.where(t < length, prog[rows, t.clamp(max=prog.shape[1] - 1)], torch.full_like(t, k + 1))
    popped = torch.full((n,), -1, device=device, dtype=torch.long)
    remaining = (length - t).clamp(min=0)
    teach_value = torch.ones(n, dtype=torch.bool, device=device)
    if detour > 0 and not blind:
        go = (torch.rand(n, device=device) < detour) & (t < length)
        if go.any():
            wrong = torch.randint(k, (n,), device=device)
            wrong = torch.where(wrong == label, (wrong + 1) % k, wrong)
            second = go & (torch.rand(n, device=device) < 0.5)     # half: the step after the wrong code (back off); half: after backing off
            first = go & ~second
            if first.any():
                g_wrong = dreams.apply(grid[first].flatten(0, 1), wrong[first].repeat_interleave(3)).view(-1, 3, S, S)
                grid = grid.clone(); grid[first] = g_wrong
                prefix[first, t[first].clamp(max=prog.shape[1] - 1)] = wrong[first]
                label = label.clone(); label[first] = k                                                   # back off
                teach_value[first] = False                                                                # off the path: steps to go unknown
            if second.any():
                popped[second] = wrong[second]
    pad = torch.full((n, P), -1, device=device, dtype=torch.long)
    pad[:, : prefix.shape[1]] = prefix[:, :P]
    return grid, goal, pad, popped, label, remaining, teach_value


def train(prog_net, dreams, steps, batch, lo, hi, detour, blind, lr, log_every, tag, extra=None, value_weight: float = 0.0):
    opt = torch.optim.AdamW(prog_net.parameters(), lr=lr, weight_decay=0.01)
    warm = max(1, steps // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / max(1, steps)))))
    start = time.time()
    for s in range(steps):
        path, prog, length, keep = dreams.make(batch, lo, hi)
        path, prog, length = path[keep], prog[keep], length[keep]
        grid, goal, pre, popped, label, remaining, teach = examples(dreams, path, prog, length, detour, blind)
        if extra is not None and len(extra["goal"]):
            j = torch.multinomial(extra["weight"], batch // 2, replacement=True)
            grid = torch.cat([grid, extra["grid"][j]]); goal = torch.cat([goal, extra["goal"][j]]); pre = torch.cat([pre, extra["prefix"][j]])
            popped = torch.cat([popped, extra["popped"][j]]); label = torch.cat([label, extra["label"][j]])
            remaining = torch.cat([remaining, extra["remaining"][j]]); teach = torch.cat([teach, torch.ones_like(j, dtype=torch.bool)])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits, value = prog_net(grid, goal, pre, popped, with_value=True)
        loss = F.cross_entropy(logits.float(), label)
        if value_weight > 0 and teach.any():
            loss = loss + value_weight * F.cross_entropy(value.float()[teach], remaining[teach].clamp(max=P))
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(prog_net.parameters(), 1.0); opt.step(); sched.step()
        if s % log_every == 0 or s == steps - 1:
            acc = (logits.argmax(dim=-1) == label).float().mean()
            print(json.dumps({"tag": tag, "step": s, "loss": round(float(loss), 4), "acc": round(float(acc), 3), "seconds": round(time.time() - start)}), flush=True)


@torch.no_grad()
def think_search(prog_net, dreams, sx, sy, width, max_len, budget, use_pop: bool = True, beta: float = 0.0, keep_frac: float = 0.25):
    """Thinking beam on one task: sx, sy (3,S,S). -> program or None, expansions used."""
    device, k = sx.device, dreams.k
    progs = torch.full((1, P), -1, device=device, dtype=torch.long); grids = sx[None]; score = torch.zeros(1, device=device)
    spent = 0
    for depth in range(min(max_len, P)):
        w = len(progs)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logp = F.log_softmax(prog_net(grids, sy[None].expand(w, -1, -1, -1), progs, torch.full((w,), -1, device=device, dtype=torch.long)).float(), dim=-1)
        cont = torch.log1p(-logp[:, k].exp().clamp(max=1 - 1e-6)) if use_pop else torch.zeros_like(logp[:, k])
        child = (score[:, None] + logp[:, :k] + cont[:, None]).flatten()
        take = min(width, len(child), budget - spent)
        if take <= 0:
            break
        top = child.topk(take).indices
        parent, code = top // k, top % k
        new = dreams.apply(grids[parent].flatten(0, 1), code.repeat_interleave(3)).view(-1, 3, S, S)
        spent += take
        progs = progs[parent].clone(); progs[:, depth] = code
        done = (new == sy[None]).flatten(1).all(dim=1)
        if done.any():
            return progs[int(torch.nonzero(done)[0])], spent
        grids, score = new, child[top]
        if beta > 0:                                               # rank what was run by where it landed: steps still to go
            with torch.autocast("cuda", dtype=torch.bfloat16):
                _, v = prog_net(grids, sy[None].expand(len(grids), -1, -1, -1), progs, torch.full((len(grids),), -1, device=device, dtype=torch.long), with_value=True)
            togo = (F.softmax(v.float(), dim=-1) * torch.arange(P + 1, device=device)).sum(dim=-1)
            keep = (score - beta * togo).topk(max(1, int(len(grids) * keep_frac))).indices
            grids, score, progs = grids[keep], score[keep], progs[keep]
    return None, spent


@torch.no_grad()
def blind_search(prog_net, dreams, sx, sy, width, max_len, budget):
    """Blind beam: programs are planned from the study inputs alone; complete ones are run in score order."""
    device, k = sx.device, dreams.k
    progs = torch.full((1, P), -1, device=device, dtype=torch.long); score = torch.zeros(1, device=device)
    finished = []
    for depth in range(min(max_len, P)):
        w = len(progs)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logp = F.log_softmax(prog_net(sx[None].expand(w, -1, -1, -1), sy[None].expand(w, -1, -1, -1), progs, torch.full((w,), -1, device=device, dtype=torch.long)).float(), dim=-1)
        if depth > 0:
            for i in range(w):
                finished.append((float(score[i] + logp[i, k + 1]), progs[i, :depth].tolist()))
        child = (score[:, None] + logp[:, :k]).flatten()
        top = child.topk(min(width, len(child))).indices
        progs = progs[top // k].clone(); progs[:, depth] = top % k; score = child[top]
    finished.sort(key=lambda v: -v[0])
    spent = 0
    for _, prog in finished:
        if spent + len(prog) > budget:
            break
        g = sx
        for c in prog:
            g = dreams.apply(g, torch.full((3,), c, device=device))
        spent += len(prog)
        if bool((g == sy).all()):
            out = torch.full((P,), -1, device=device, dtype=torch.long); out[: len(prog)] = torch.tensor(prog, device=device)
            return out, spent
    return None, spent


@torch.no_grad()
def evaluate(prog_net, dreams, tasks, search, width, budget, per_length, **kw):
    out = {}
    device = dreams.device
    t = lambda a: torch.tensor(a, device=device).long()  # noqa: E731
    for length in sorted(set(tasks["length"].tolist())):
        idx = np.flatnonzero(tasks["length"] == length)[:per_length]
        solved, query, used, same = [], [], [], []
        for e in idx:
            sx, sy, qx, qy = t(tasks["study_x"][e]), t(tasks["study_y"][e]), t(tasks["query_x"][e]), t(tasks["query_y"][e])
            prog, spent = search(prog_net, dreams, sx, sy, width, length + 2, budget, **kw)
            used.append(spent)
            if prog is None:
                solved.append(False); query.append(0.0); continue
            q = qx
            for c in prog.tolist():
                if c < 0:
                    break
                q = dreams.apply(q, torch.full((len(q),), c, device=device))
            solved.append(True); query.append(float((q == qy).flatten(1).all(dim=1).float().mean())); same.append(int((prog >= 0).sum()) == length)
        out[str(length)] = {"study solved %": round(100 * float(np.mean(solved)), 1), "solved with a program of the task's length %": round(100 * float(np.sum(same)) / len(idx), 1), "queries right %": round(100 * float(np.mean(query)), 1), "expansions used, mean": round(float(np.mean(used)), 1)}
    return out


@torch.no_grad()
def harvest(prog_net, dreams, n, lo, hi, width, budget, long_from: int = 5, long_weight: float = 1.0, beta: float = 0.0):
    """Expert iteration: longer dreams searched by the thinking programmer; the steps of the programs it finds become examples."""
    path, prog, length, keep = dreams.make(n, lo, hi)
    path, prog, length = path[keep], prog[keep], length[keep]
    rows = {"grid": [], "goal": [], "prefix": [], "popped": [], "label": [], "remaining": [], "weight": []}
    found = 0
    for e in range(len(prog)):
        sx, sy = path[e, 0], path[e, int(length[e])]
        p, _ = think_search(prog_net, dreams, sx, sy, width, int(length[e]) + 2, budget, beta=beta)
        if p is None:
            continue
        found += 1
        codes = [c for c in p.tolist() if c >= 0]
        g = sx
        for i, c in enumerate(codes + [dreams.k + 1]):
            pre = torch.full((P,), -1, device=sx.device, dtype=torch.long); pre[:i] = torch.tensor(codes[:i], device=sx.device, dtype=torch.long)
            rows["grid"].append(g); rows["goal"].append(sy); rows["prefix"].append(pre); rows["popped"].append(torch.tensor(-1, device=sx.device)); rows["label"].append(torch.tensor(c, device=sx.device))
            rows["remaining"].append(torch.tensor(len(codes) - i, device=sx.device)); rows["weight"].append(torch.tensor(long_weight if len(codes) >= long_from else 1.0, device=sx.device))
            if c < dreams.k:
                g = dreams.apply(g, torch.full((3,), c, device=sx.device))
    if not rows["goal"]:
        return None, 0, len(prog)
    return {key: torch.stack(v) for key, v in rows.items()}, found, len(prog)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, default=REPO / "data/carc/carchard1860nc_train_steps.npz")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=20000)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--dream-min", type=int, default=1)
    parser.add_argument("--dream-max", type=int, default=4)
    parser.add_argument("--detour", type=float, default=0.3)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--round-steps", type=int, default=4000)
    parser.add_argument("--harvest", type=int, default=2000)
    parser.add_argument("--long-min", type=int, default=5)
    parser.add_argument("--long-max", type=int, default=8)
    parser.add_argument("--budgets", type=int, nargs="+", default=[64, 256, 1024])
    parser.add_argument("--per-length", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--profile", action="store_true", help="time a few training steps and searches, then stop")
    parser.add_argument("--no-revisit", action="store_true", help="drop dreams with a step back to a grid they were already at")
    parser.add_argument("--long-from", type=int, default=5)
    parser.add_argument("--long-weight", type=float, default=1.0, help="harvested examples from programs of at least --long-from steps are drawn this many times as often")
    parser.add_argument("--value-weight", type=float, default=0.0, help="weight of the steps-to-go loss")
    parser.add_argument("--value-beta", type=float, default=0.0, help="search: the run children are ranked by score minus this times the expected steps to go")
    parser.add_argument("--keep-frac", type=float, default=0.25, help="search with the value: share of the run children kept")
    parser.add_argument("--no-blind", action="store_true")
    parser.add_argument("--eval-only", type=Path, help="saved thinking programmer weights to measure at --budgets, without training")
    args = parser.parse_args()
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = torch.device("cuda")
    model, _, step = load_run(args.run, device)
    model.eval()
    with np.load(args.inputs) as f:
        inputs = f["inputs"][: 200_000]
    dreams = Dreams(model, inputs, device, no_revisit=args.no_revisit)
    with np.load(args.tasks) as f:
        tasks = {key: f[key] for key in f.files}
    args.out.mkdir(parents=True, exist_ok=True)
    report = {"run": args.run.name, "step": step, "args": {k: str(v) for k, v in vars(args).items()}}
    nets = {"thinking": Programmer(model.size).to(device)} if args.no_blind else {"thinking": Programmer(model.size).to(device), "blind": Programmer(model.size).to(device)}
    kw = {"beta": args.value_beta, "keep_frac": args.keep_frac}
    if args.eval_only:                                                         # measure saved programmer weights at other budgets, no training
        nets["thinking"].load_state_dict(torch.load(args.eval_only, map_location=device))
        out = {"weights": str(args.eval_only)}
        for budget in args.budgets:
            out[f"budget {budget}"] = evaluate(nets["thinking"], dreams, tasks, think_search, max(1, budget // 10), budget, args.per_length, **kw)
            print(json.dumps({f"budget {budget}": out[f"budget {budget}"]}), flush=True)
        (args.out / f"eval_only_{args.eval_only.stem}.json").write_text(json.dumps(out, indent=1))
        return
    if args.profile:
        for name, net in nets.items():
            t0 = time.time(); train(net, dreams, 20, args.batch, args.dream_min, args.dream_max, args.detour, name == "blind", args.lr, 10, name)
            print(name, "20 steps", round(time.time() - t0, 1), "s")
        t0 = time.time(); print(evaluate(nets["thinking"], dreams, {k: v for k, v in tasks.items()}, think_search, 26, 256, 5)); print("search 20 tasks", round(time.time() - t0, 1), "s")
        return
    for name, net in nets.items():
        train(net, dreams, args.steps, args.batch, args.dream_min, args.dream_max, args.detour, name == "blind", args.lr, 500, name, value_weight=args.value_weight if name == "thinking" else 0.0)
        torch.save(net.state_dict(), args.out / f"{name}_sft.pt")
    for budget in args.budgets:
        width = max(1, budget // 10)
        row = {"thinking": evaluate(nets["thinking"], dreams, tasks, think_search, width, budget, args.per_length, **kw)}
        if args.value_beta > 0:
            row["thinking, programmer only"] = evaluate(nets["thinking"], dreams, tasks, think_search, width, budget, args.per_length)
        if "blind" in nets:
            row["blind"] = evaluate(nets["blind"], dreams, tasks, blind_search, width, budget, args.per_length)
        report[f"after dreams, budget {budget}"] = row
        print(json.dumps({f"after dreams, budget {budget}": report[f"after dreams, budget {budget}"]}), flush=True)
    pool = None
    for r in range(args.rounds):
        got, found, tried = harvest(nets["thinking"], dreams, args.harvest, args.long_min, args.long_max, 26, 256, args.long_from, args.long_weight, args.value_beta)
        print(json.dumps({"round": r, "long dreams found": found, "tried": tried}), flush=True)
        if got is not None:
            pool = got if pool is None else {key: torch.cat([pool[key], got[key]]) for key in got}
        train(nets["thinking"], dreams, args.round_steps, args.batch, args.dream_min, args.dream_max, args.detour, False, args.lr / 3, 500, f"round {r}", extra=pool, value_weight=args.value_weight)
        torch.save(nets["thinking"].state_dict(), args.out / f"thinking_round{r}.pt")
        for budget in args.budgets:
            row = {"thinking": evaluate(nets["thinking"], dreams, tasks, think_search, max(1, budget // 10), budget, args.per_length, **kw), "long dreams found": found, "tried": tried}
            if args.value_beta > 0:
                row["thinking, programmer only"] = evaluate(nets["thinking"], dreams, tasks, think_search, max(1, budget // 10), budget, args.per_length)
            report[f"round {r}, budget {budget}"] = row
            print(json.dumps({f"round {r}, budget {budget}": report[f"round {r}, budget {budget}"]}), flush=True)
        (args.out / "report.json").write_text(json.dumps(report, indent=1))
    (args.out / "report.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
