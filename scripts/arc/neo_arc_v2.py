#!/usr/bin/env python3
"""The next ARC model on 16x16 grids: where to change read from the demonstrations, what to do from a shared codebook
(docs/reports/2026-12-18-neo-arc-v2-design.md; the controlled version is scripts/carc/where_what.py train-read).

One step. A reader sees each demonstration as its input grid and the cells that changed (never the output colours) and pools the
other pairs into a selection vector z. A selector sees a grid and z and marks cells (straight-through: only cells above one half go
on, from step --hard-from). The executor sees the marked cells (the rest set to the grid's background, its most common colour) and,
with --context, the unmarked cells of the same grid as a separate read-only channel; never anything of a program's first input.
What it does comes from a transformation code chosen from a codebook every task shares (no per-task vector). Where the executor gives
background, the unmarked input is laid back. Training is hard EM over the codebook on episodes of one re-ARC task (5 pairs; for each
pair, z is read from the other 4), with 8 symmetries and colour permutations.

Test, weights frozen: z is read from all demonstrations; every code runs on the demonstrations; the codes that reproduce all of them
answer the test inputs, ordered by their loss (two attempts). Reported on the 16x16 evaluation tasks: all 210, B (same size, under
half the cells change: 108) and A (only object cells change: 26) from data/arc/arc16_subsets.json; and how many tasks share a code.

    python scripts/arc/neo_arc_v2.py train --out runs/arc16_v2_s0 [--context]
    python scripts/arc/neo_arc_v2.py eval --run runs/arc16_v2_s0
"""
from __future__ import annotations

import argparse
import json
import math
import time
from collections import Counter
from pathlib import Path

import numpy as np

S, V, PAD = 16, 11, 10


def build(kt, d=128, layers_read=4, layers_sel=4, layers_exe=6, zdim=32, context=False, rich=False, reader_objects=False, coords=False, exe_coords=False, exe_loops=1, colour_in="none", sel_loops=1):
    import torch
    from torch import nn

    def blocks(n):
        return nn.ModuleList([nn.TransformerEncoderLayer(d, 4, 4 * d, dropout=0.0, batch_first=True, norm_first=True) for _ in range(n)])

    class Coords(nn.Module):
        """row embedding + column embedding + a linear map of (r/(S-1), c/(S-1)): above and left of are linear in the input"""
        def __init__(self):
            super().__init__()
            self.row, self.col, self.lin = nn.Embedding(S, d), nn.Embedding(S, d), nn.Linear(2, d)
            r, c = torch.meshgrid(torch.arange(S), torch.arange(S), indexing="ij")
            self.register_buffer("r", r.flatten(), persistent=False); self.register_buffer("c", c.flatten(), persistent=False)

        def forward(self):
            return self.row(self.r) + self.col(self.c) + self.lin(torch.stack([self.r, self.c], -1).float() / (S - 1))

    def position(module):
        return module.place if module.coords is None else module.coords()

    class Reader(nn.Module):
        def __init__(self):
            super().__init__()
            self.colour = nn.Embedding(V, d); self.change = nn.Embedding(2, d)
            self.coords = Coords() if coords else None
            if not coords:
                self.place = nn.Parameter(torch.randn(S * S, d) * 0.02)
            self.blocks = blocks(layers_read)

        def forward(self, grid, changed):
            x = self.colour(grid.flatten(1)) + self.change(changed.flatten(1)) + position(self)
            for b in self.blocks:
                x = b(x)
            there = (grid.flatten(1) != PAD).float()[..., None]
            whole = (x * there).sum(1) / there.sum(1).clamp(min=1)
            if not rich:
                return whole
            ch = changed.flatten(1).float()[..., None]                         # the changed cells and the object cells, apart from the background
            fg = ((grid.flatten(1) != background(grid)[:, None]) & (grid.flatten(1) != PAD)).float()[..., None]
            return torch.cat([(x * ch).sum(1) / ch.sum(1).clamp(min=1), (x * fg).sum(1) / fg.sum(1).clamp(min=1), whole], dim=-1)

    class Selector(nn.Module):
        def __init__(self):
            super().__init__()
            self.colour = nn.Embedding(V, d); self.cond = nn.Linear(zdim, d)
            self.coords = Coords() if coords else None
            if not coords:
                self.place = nn.Parameter(torch.randn(S * S, d) * 0.02)
            self.blocks = blocks(layers_sel); self.head = nn.Linear(d, 1)

        def forward(self, grid, z):
            x0 = self.colour(grid.flatten(1)) + position(self) + self.cond(z)[:, None]
            x = x0
            for loop in range(sel_loops):                                      # the same blocks again, the input added back each time
                if loop:
                    x = x + x0
                for b in self.blocks:
                    x = b(x)
            return self.head(x).view(-1, S, S)

    class Executor(nn.Module):
        def __init__(self):
            super().__init__()
            self.colour = nn.Embedding(V, d); self.book = nn.Embedding(kt, d)
            self.coords = Coords() if exe_coords else None
            if not exe_coords:
                self.place = nn.Parameter(torch.randn(S * S, d) * 0.02)
            self.ctx = nn.Embedding(V, d) if context else None
            # the colour the code should write, apart from the code: one colour (0-9, 10 for none) or a distribution over 10 colours
            self.carg = nn.Embedding(11, d) if colour_in == "arg" else None
            self.chist = nn.Linear(10, d) if colour_in == "hist" else None
            self.blocks = blocks(layers_exe); self.head = nn.Linear(d, V)

        def forward(self, grid, bg, m, t, colour=None):
            mm = m.flatten(1)[..., None]
            e = mm * self.colour(grid.flatten(1)) + (1 - mm) * self.colour(bg)[:, None]
            if self.ctx is not None:                                           # the unmarked cells of the same grid, read only
                e = e + (1 - mm) * self.ctx(grid.flatten(1))
            code = self.book(t)[:, None]
            if self.carg is not None:
                code = code + self.carg(colour)[:, None]
            if self.chist is not None:
                code = code + self.chist(colour.float())[:, None]
            x0 = torch.cat([code, e + position(self) + code], dim=1)
            x = x0
            for loop in range(exe_loops):                                      # the same blocks run again, the input added back each time
                if loop:
                    x = x + x0
                for b in self.blocks:
                    x = b(x)
            return self.head(x[:, 1:]).view(-1, S, S, V)

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.reader, self.selector, self.executor = Reader(), Selector(), Executor()
            width = 3 * d if rich else d
            self.across = nn.TransformerEncoder(nn.TransformerEncoderLayer(width, 4, 2 * width, dropout=0.0, batch_first=True, norm_first=True), 2,
                                                enable_nested_tensor=False) if rich else None
            self.pool = nn.Sequential(nn.Linear(width, d), nn.GELU(), nn.Linear(d, zdim))
            self.kt = kt

        def changed(self, x, y):
            """(N,S,S) pairs -> what the reader is told changed. Default: the changed cells. With reader_objects: the input objects
            (4-connected cells of one colour, not the background, not PAD) that hold a changed cell, so a move, a flip and a recolour of
            the same object look alike; a pair whose change touches no input object (drawing on the background) keeps its changed cells."""
            ch = (x != y) & (x != PAD)
            if not reader_objects:
                return ch.long()
            fg = (x != background(x)[:, None, None]) & (x != PAD)
            flag = (ch & fg).float()
            for _ in range(S * S):
                nb = flag.clone()
                nb[:, 1:, :] = torch.maximum(nb[:, 1:, :], flag[:, :-1, :] * (x[:, 1:, :] == x[:, :-1, :]))
                nb[:, :-1, :] = torch.maximum(nb[:, :-1, :], flag[:, 1:, :] * (x[:, :-1, :] == x[:, 1:, :]))
                nb[:, :, 1:] = torch.maximum(nb[:, :, 1:], flag[:, :, :-1] * (x[:, :, 1:] == x[:, :, :-1]))
                nb[:, :, :-1] = torch.maximum(nb[:, :, :-1], flag[:, :, 1:] * (x[:, :, :-1] == x[:, :, 1:]))
                nb = nb * fg
                if torch.equal(nb, flag):
                    break
                flag = nb
            empty = flag.flatten(1).sum(1) == 0
            flag[empty] = ch[empty].float()
            return flag.long()

        def leave_one_out(self, x, y):
            b, n = x.shape[:2]
            e = self.reader(x.flatten(0, 1), self.changed(x.flatten(0, 1), y.flatten(0, 1))).view(b, n, -1)
            if self.across is None:
                return self.pool((e.sum(1, keepdim=True) - e) / (n - 1))
            return torch.stack([self.pool(self.across(e[:, [i for i in range(n) if i != j]]).mean(1)) for j in range(n)], 1)

        def read_batch(self, x, y):
            """(B,K,S,S) demonstrations -> (B,zdim) from all K of them."""
            b, n = x.shape[:2]
            e = self.reader(x.flatten(0, 1), self.changed(x.flatten(0, 1), y.flatten(0, 1))).view(b, n, -1)
            return self.pool(e.mean(1) if self.across is None else self.across(e).mean(1))

        def read(self, x, y):
            return self.read_batch(x[None], y[None])

    return Model()


def agreement(za, zb, kind, tau=0.1):
    """Label-free signal that the selection vectors read from two disjoint halves of one episode's demonstrations agree.
    infonce: each half must pick its own episode's other half among the batch. vicreg: halves pulled together, each dimension keeps
    a spread across the batch, dimensions stay uncorrelated; no negatives."""
    import torch
    import torch.nn.functional as F
    if kind == "infonce":
        a, b = F.normalize(za, dim=-1), F.normalize(zb, dim=-1)
        logits = a @ b.t() / tau
        lab = torch.arange(len(a), device=a.device)
        return 0.5 * (F.cross_entropy(logits, lab) + F.cross_entropy(logits.t(), lab))
    inv = F.mse_loss(za, zb)
    var = sum(torch.relu(1 - torch.sqrt(z.var(0) + 1e-4)).mean() for z in (za, zb))
    cov = 0.0
    for z in (za, zb):
        zc = z - z.mean(0)
        c = zc.t() @ zc / max(1, len(z) - 1)
        cov = cov + (c - torch.diag(torch.diag(c))).pow(2).sum() / z.shape[1]
    return 25 * inv + 25 * var + cov


def new_colour_counts(x, y):
    """(..., S, S) pairs -> (..., 10) counts of the colours written on changed cells, leaving out PAD and the input's background colour
    (erasing to the background writes no new colour). Read from the outputs of other pairs, never from the pair being predicted."""
    import torch
    flat_x, flat_y = x.reshape(-1, S, S), y.reshape(-1, S, S)
    bgc = background(flat_x)
    ch = (flat_x != flat_y) & (flat_x != PAD) & (flat_y != PAD) & (flat_y != bgc[:, None, None])
    counts = (torch.nn.functional.one_hot(flat_y.clamp(max=V - 1), V)[..., :10] * ch[..., None]).sum((1, 2)).float()
    return counts.view(*x.shape[:-2], 10)


def colour_input(counts_other, kind):
    """counts from the other pairs (..., 10) -> the executor's colour input: the most written colour (10 when none) or the distribution"""
    import torch
    if kind == "arg":
        c = counts_other.argmax(-1)
        return torch.where(counts_other.sum(-1) > 0, c, torch.full_like(c, 10))
    return counts_other / counts_other.sum(-1, keepdim=True).clamp(min=1)


def background(grid):
    import torch
    one = torch.nn.functional.one_hot(grid.flatten(1), V).sum(1)
    one[:, PAD] = 0
    return one.argmax(-1)


def recompose(logits, m, grid, bg):
    import torch
    p = torch.softmax(logits.float(), dim=-1)
    one = torch.nn.functional.one_hot(grid, V).float()
    stays = (1 - m)[..., None] * one + m[..., None] * p
    pb = p.gather(-1, bg[:, None, None, None].expand(-1, S, S, 1))
    return torch.log(((1 - pb) * p + pb * stays).clamp(min=1e-8))


def nll(logp, y):
    return -logp.gather(-1, y[..., None]).squeeze(-1).flatten(1).sum(1)


def transform(g, sym, perm):
    """A grid (S,S) with PAD outside its extent -> the same grid under one of 8 symmetries and a colour permutation, kept top left."""
    h, w = int((g != PAD).any(1).sum()), int((g != PAD).any(0).sum())
    a = perm[g[:h, :w]]
    if sym & 1:
        a = a.T
    a = np.rot90(a, sym >> 1)
    out = np.full((S, S), PAD, dtype=a.dtype)
    out[: a.shape[0], : a.shape[1]] = a
    return out


def same_size_partial(x, y):
    hx, wx = (x != PAD).any(1).sum(), (x != PAD).any(0).sum(); hy, wy = (y != PAD).any(1).sum(), (y != PAD).any(0).sum()
    if (hx, wx) != (hy, wy):
        return False
    return (x[:hx, :wx] != y[:hy, :wy]).mean() < 0.5


def train(args) -> None:
    import torch
    torch.manual_seed(args.seed); rng = np.random.default_rng(args.seed)
    device = torch.device("cuda")
    xs, ys, ts, off, task_file = [], [], [], 0, {}
    for fi, path in enumerate(args.rearc):                                     # several task files, task ids kept apart
        with np.load(path) as f:
            xs.append(f["inputs"].astype(np.int64)); ys.append(f["outputs"].astype(np.int64)); tk = f["task"].astype(np.int64)
        ts.append(tk + off)
        for t_ in np.unique(tk + off):
            task_file[int(t_)] = fi
        off += int(tk.max()) + 1
    x, y, task = np.concatenate(xs), np.concatenate(ys), np.concatenate(ts)
    keep = np.array([same_size_partial(a, b) for a, b in zip(x, y)])
    by_task = {}
    for t in np.unique(task):
        rows = np.flatnonzero((task == t) & keep)
        if len(rows) >= 10 and len(rows) >= 0.8 * (task == t).sum():                 # tasks whose examples are same-size partial edits
            by_task[int(t)] = rows
    tasks = sorted(by_task)
    print(json.dumps({"re-ARC tasks": int(len(np.unique(task))), "same-size partial-edit tasks kept": len(tasks)}), flush=True)
    touched = None
    if args.changed_objects:
        # observed selector target from each pair itself: the input's objects (4-connected cells of one colour other than the background)
        # that hold a changed cell. No rule, no label. Computed once for the kept examples; symmetries and colour permutations keep it.
        from scipy import ndimage
        touched = np.zeros(x.shape, dtype=np.uint8); fallback = 0; fell = np.zeros(len(x), dtype=bool)
        for r in np.concatenate([by_task[t] for t in tasks]):
            g, ch = x[r], (x[r] != y[r]) & (x[r] != PAD)
            vals, cnt = np.unique(g[g != PAD], return_counts=True); bgc = vals[cnt.argmax()]
            for c in vals:
                if c == bgc:
                    continue
                lab, n = ndimage.label(g == c)
                for i in range(1, n + 1):
                    if ch[lab == i].any():
                        touched[r][lab == i] = 1
            if not touched[r].any():                                           # the change touches no input object (drawing on the
                touched[r] = ch.astype(np.uint8); fallback += 1; fell[r] = True  # background): the changed cells are the target
        kept = np.concatenate([by_task[t] for t in tasks])
        print(json.dumps({"observed target, selected share of the grid": round(float(touched[kept].mean()), 3),
                          "pairs whose target falls back to the changed cells": round(fallback / len(kept), 3)}), flush=True)
        if args.object_pairs_only:                                             # keep the pairs whose change touches an input object
            by_task = {t: rows[~fell[rows]] for t, rows in by_task.items()}
            by_task = {t: rows for t, rows in by_task.items() if len(rows) >= 5}
            tasks = sorted(by_task)
            print(json.dumps({"object pairs only: tasks": len(tasks), "pairs": int(sum(len(v) for v in by_task.values()))}), flush=True)
    by_file = [[t_ for t_ in tasks if task_file[t_] == fi] for fi in range(len(args.rearc))]
    shares = np.array(args.file_shares if args.file_shares else [len(v) for v in by_file], dtype=float)
    shares = np.where(np.array([len(v) for v in by_file]) > 0, shares, 0.0); shares = shares / shares.sum()
    print(json.dumps({"tasks per file": [len(v) for v in by_file], "episode share per file": [round(float(q), 3) for q in shares]}), flush=True)
    model = build(args.kt, args.d, args.layers_read, args.layers_sel, args.layers_exe, zdim=args.zdim, context=args.context, rich=args.rich, reader_objects=args.reader_objects, coords=args.coords, exe_coords=args.exe_coords, exe_loops=args.exe_loops, colour_in=args.colour_in, sel_loops=args.sel_loops).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 500) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / args.steps))))
    use = np.ones(args.kt)
    args.out.mkdir(parents=True, exist_ok=True)
    log = open(args.out / "train.jsonl", "w")
    t0 = time.time()
    for step in range(args.steps):
        xb, yb = np.empty((args.batch, 5, S, S), dtype=np.int64), np.empty((args.batch, 5, S, S), dtype=np.int64)
        tb = np.zeros((args.batch, 5, S, S), dtype=np.int64)
        for i in range(args.batch):
            pool = by_file[rng.choice(len(by_file), p=shares)]                # a file by its share, then a task of that file
            rows = rng.choice(by_task[pool[rng.integers(len(pool))]], size=5, replace=False)
            sym = int(rng.integers(8)); perm = np.arange(V)
            if not args.no_perm:
                perm[1:10] = 1 + rng.permutation(9)
            for k, r in enumerate(rows):
                xb[i, k], yb[i, k] = transform(x[r], sym, perm), transform(y[r], sym, perm)
                if touched is not None:                                        # the mask follows the grid: same symmetry, colours irrelevant
                    tg = np.where(x[r] == PAD, PAD, touched[r])
                    tb[i, k] = (transform(tg, sym, np.arange(V)) == 1).astype(np.int64)
        xb, yb = torch.as_tensor(xb, device=device), torch.as_tensor(yb, device=device)
        b, n = xb.shape[:2]
        xf, yf = xb.flatten(0, 1), yb.flatten(0, 1)
        bg = background(xf)
        price = args.price * max(0.0, 1 - step / args.price_until)
        col = None
        if args.colour_in != "none":                                           # leave-one-out: from the other pairs' outputs only
            cnt = new_colour_counts(xb, yb)
            col = colour_input(cnt.sum(1, keepdim=True) - cnt, args.colour_in).flatten(0, 1)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z = model.leave_one_out(xb, yb).flatten(0, 1).float()
            soft = torch.sigmoid(model.selector(xf, z).float()) * (xf != PAD).float()
        m = ((soft > 0.5).float() + soft - soft.detach()) if step >= args.hard_from else soft
        if args.executor_observed:                                             # diagnosis: the executor gets the observed target as its mask
            m = torch.as_tensor(tb, device=device).float().flatten(0, 1)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            md = m.detach()
            cost = []
            for t in range(args.kt):
                tt = torch.full((len(xf),), t, device=device)
                cost.append(nll(recompose(model.executor(xf, bg, md, tt, col), md, xf, bg), yf).view(b, n).sum(1))
            cost = torch.stack(cost, 1) + price * torch.as_tensor(use / use.sum(), device=device) * 100
            t_star = cost.argmin(1)
        for v in t_star.tolist():
            use[v] += 1
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logp = recompose(model.executor(xf, bg, m, t_star.repeat_interleave(n), col), m, xf, bg)
            there = (xf != PAD).float()
            loss_rec = nll(logp, yf).mean() / (S * S)
            loss = loss_rec + args.m_size * (soft.sum((1, 2)) / there.sum((1, 2)).clamp(min=1)).mean()
            if touched is not None:
                want = torch.as_tensor(tb, device=device).float().flatten(0, 1)
                sc = soft.clamp(1e-6, 1 - 1e-6)
                loss = loss + args.changed_objects * (-(args.pos_weight * want * sc.log() + (1 - want) * (1 - sc).log()) * there).sum() / there.sum()
            if args.agree != "none":                                           # the two halves of the demonstrations should read alike
                agree_loss = agreement(model.read_batch(xb[:, :2], yb[:, :2]).float(), model.read_batch(xb[:, 2:4], yb[:, 2:4]).float(), args.agree, args.agree_tau)
                loss = loss + args.agree_weight * agree_loss
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
        if (step + 1) % args.log_every == 0:
            with torch.no_grad():
                right = (logp.argmax(-1) == yf).flatten(1).all(1).float().mean().item()
                share = (soft.sum((1, 2)) / there.sum((1, 2)).clamp(min=1)).mean().item()
                changed = ((xf != yf).float().sum((1, 2)) / there.sum((1, 2)).clamp(min=1)).mean().item()
                if touched is not None:                                        # the selector's hard mask against the observed target
                    hm = (soft > 0.5).float() * there; wt = torch.as_tensor(tb, device=device).float().flatten(0, 1)
                    iou = ((hm * wt).flatten(1).sum(1) / ((hm + wt) > 0).float().flatten(1).sum(1).clamp(min=1)).mean().item()
                    mexact = (hm == wt).flatten(1).all(1).float().mean().item()
                else:
                    iou = mexact = None
            rec = {"step": step + 1, "loss": round(loss_rec.item(), 4), "pairs exact": round(right, 3), "selected share": round(share, 3),
                   "changed share": round(changed, 3), "mask IoU": round(iou, 3) if iou is not None else None, "mask exact": round(mexact, 3) if mexact is not None else None, "agreement loss": round(agree_loss.item(), 4) if args.agree != "none" else None, "codes used": int((use > 1 + 0.002 * use.sum()).sum()), "seconds": round(time.time() - t0)}
            log.write(json.dumps(rec) + "\n"); log.flush(); print(json.dumps(rec), flush=True)
            use *= 0.9
        if args.save_every and (step + 1) % args.save_every == 0:
            torch.save({"state": model.state_dict(), "args": {k: (str(v) if isinstance(v, Path) else [str(q) for q in v] if isinstance(v, list) else v) for k, v in vars(args).items()}}, args.out / "model.pt")
    torch.save({"state": model.state_dict(), "args": {k: (str(v) if isinstance(v, Path) else [str(q) for q in v] if isinstance(v, list) else v) for k, v in vars(args).items()}}, args.out / "model.pt")


def evaluate(args) -> None:
    import torch
    device = torch.device("cuda")
    saved = torch.load(args.run / "model.pt", map_location=device)
    a = saved["args"]
    model = build(a["kt"], a["d"], a["layers_read"], a["layers_sel"], a["layers_exe"], zdim=a.get("zdim", 32), context=a["context"], rich=a.get("rich", False), reader_objects=a.get("reader_objects", False), coords=a.get("coords", False), exe_coords=a.get("exe_coords", False), exe_loops=a.get("exe_loops", 1), colour_in=a.get("colour_in", "none"), sel_loops=a.get("sel_loops", 1)).to(device)
    model.load_state_dict(saved["state"]); model.eval()
    subsets = json.load(open(args.subsets))
    rows = []
    for split, path in (("evaluation", args.evaluation), ("training", args.training)):
        with np.load(path) as f:
            arc = {k: f[k] for k in f.files}
        names = [str(nm) for nm in arc["names"]]
        A = set(subsets[split]["A (same size, only object cells change)"]); B = set(subsets[split]["B (same size, under half the cells change)"])
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for t, name in enumerate(names):
                dx = torch.as_tensor(arc["demo_inputs"][arc["demo_task"] == t], device=device).long()
                dy = torch.as_tensor(arc["demo_outputs"][arc["demo_task"] == t], device=device).long()
                tx = torch.as_tensor(arc["test_inputs"][arc["test_task"] == t], device=device).long()
                ty = torch.as_tensor(arc["test_outputs"][arc["test_task"] == t], device=device).long()
                z = model.read(dx, dy).float()
                grids = torch.cat([dx, tx]); g = len(grids)
                m = (torch.sigmoid(model.selector(grids, z.expand(g, -1)).float()) > 0.5).float() * (grids != PAD).float()
                bg = background(grids)
                kt = a["kt"]
                ex = grids.repeat_interleave(kt, 0); em = m.repeat_interleave(kt, 0); ebg = bg.repeat_interleave(kt, 0)
                et = torch.arange(kt, device=device).repeat(g)
                logp = recompose(model.executor(ex, ebg, em, et), em, ex, ebg).view(g, kt, S, S, V)
                pred = logp.argmax(-1)
                nd = len(dx)
                fits = (pred[:nd] == dy[:, None]).flatten(2).all(2).all(0)
                loss = nll(logp[:nd].flatten(0, 1), dy.repeat_interleave(kt, 0)).view(nd, kt).sum(0)
                order = [int(i) for i in torch.argsort(loss).tolist() if bool(fits[i])][:2]
                right1 = bool(order) and bool((pred[nd:, order[0]] == ty).flatten(1).all(1).all())
                right2 = right1 or (len(order) > 1 and bool((pred[nd:, order[1]] == ty).flatten(1).all(1).all()))
                share = float((m[nd:].sum() / (tx != PAD).sum().clamp(min=1)).item())
                rows.append({"split": split, "task": name, "A": name in A, "B": name in B, "explained": bool(order), "code": order[0] if order else None,
                             "right": right1, "right in two": right2, "selected share": round(share, 3)})
    res = {}
    for split in ("evaluation", "training"):
        r = [o for o in rows if o["split"] == split]
        for name, sel in (("all", lambda o: True), ("B", lambda o: o["B"]), ("A", lambda o: o["A"])):
            q = [o for o in r if sel(o)]
            res[f"{split}, {name}"] = {"tasks": len(q), "demonstrations explained": round(np.mean([o["explained"] for o in q]), 3),
                                       "right": round(np.mean([o["right"] for o in q]), 3), "right in two attempts": round(np.mean([o["right in two"] for o in q]), 3),
                                       "selected share, mean": round(np.mean([o["selected share"] for o in q]), 3)}
        used = Counter(o["code"] for o in r if o["explained"])
        res[f"{split}, codes"] = {"codes used by explained tasks": len(used), "codes shared by two or more tasks": sum(1 for c in used.values() if c > 1),
                                  "explained tasks on a shared code": sum(c for c in used.values() if c > 1)}
    print(json.dumps(res, indent=1), flush=True)
    (args.run / "eval.json").write_text(json.dumps({"summary": res, "tasks": rows}, indent=1))


def observed_mask(g, y):
    """numpy (S,S) input and output -> the observed target: input objects (4-connected, one colour, not the background, not PAD) that
    hold a changed cell; when the change touches no object, the changed cells"""
    from scipy import ndimage
    ch = (g != y) & (g != PAD)
    out = np.zeros(g.shape, dtype=np.float32)
    vals, cnt = np.unique(g[g != PAD], return_counts=True)
    if len(vals) == 0:
        return out
    bgc = vals[cnt.argmax()]
    for c in vals:
        if c == bgc:
            continue
        lab, n = ndimage.label(g == c)
        for i in range(1, n + 1):
            if ch[lab == i].any():
                out[lab == i] = 1
    return out if out.any() else ch.astype(np.float32)


def evaluate2(args) -> None:
    """Frozen weights, two ways to get the mask, then a search over (transformation code, colour). Path A: z read from the
    demonstrations, masks at thresholds 0.3, 0.5, 0.7. Path B: z starts from the reading and is then optimised alone for --z-steps steps so
    that the selector's masks on the demonstrations match their observed targets; the weights never change. In both, every (threshold,
    colour, code) that reproduces all demonstrations is a candidate; the two with the lowest demonstration NLL answer the test."""
    import torch
    device = torch.device("cuda")
    saved = torch.load(args.run / "model.pt", map_location=device)
    a = saved["args"]
    cin = a.get("colour_in", "none")
    model = build(a["kt"], a["d"], a["layers_read"], a["layers_sel"], a["layers_exe"], zdim=a.get("zdim", 32), context=a["context"], rich=a.get("rich", False),
                  reader_objects=a.get("reader_objects", False), coords=a.get("coords", False), exe_coords=a.get("exe_coords", False),
                  exe_loops=a.get("exe_loops", 1), colour_in=cin, sel_loops=a.get("sel_loops", 1)).to(device)
    model.load_state_dict(saved["state"]); model.eval()
    for prm in model.parameters():
        prm.requires_grad_(False)
    subsets = json.load(open(args.subsets))
    kt, pw = a["kt"], args.z_pos_weight                                        # path B: balanced by default; no size cost here
    rows = []
    for split, path in (("evaluation", args.evaluation), ("training", args.training)):
        if split not in args.splits:
            continue
        with np.load(path) as f:
            arc = {k: f[k] for k in f.files}
        names = [str(nm) for nm in arc["names"]]
        A = set(subsets[split]["A (same size, only object cells change)"]); B = set(subsets[split]["B (same size, under half the cells change)"])
        for ti, name in enumerate(names):
            dxn, dyn = arc["demo_inputs"][arc["demo_task"] == ti].astype(np.int64), arc["demo_outputs"][arc["demo_task"] == ti].astype(np.int64)
            dx, dy = torch.as_tensor(dxn, device=device), torch.as_tensor(dyn, device=device)
            tx = torch.as_tensor(arc["test_inputs"][arc["test_task"] == ti].astype(np.int64), device=device)
            ty = torch.as_tensor(arc["test_outputs"][arc["test_task"] == ti].astype(np.int64), device=device)
            nd = len(dx); grids = torch.cat([dx, tx]); g = len(grids); there = (grids != PAD).float(); bg = background(grids)
            cnt = new_colour_counts(dx, dy)                                    # (nd,10), demonstrations only
            if cin == "arg":
                colours = sorted({int(c) for c in torch.nonzero(cnt.sum(0) > 0).flatten().tolist()}) + [10]
            elif cin == "hist":
                h = torch.cat([colour_input(cnt.sum(0, keepdim=True) - cnt, "hist"), colour_input(cnt.sum(0, keepdim=True), "hist").expand(g - nd, -1)])
                colours = ["hist"]
            else:
                colours = [None]
            want = torch.as_tensor(np.stack([observed_mask(dxn[k], dyn[k]) for k in range(nd)]), device=device)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                z0 = model.read(dx, dy).float()
            out = {}; zs = {}
            for way in (("A", "B", "O") if args.oracle_mask else ("A", "B")):
                z = z0.clone()
                if way == "B":
                    z.requires_grad_(True)
                    opt = torch.optim.Adam([z], lr=args.z_lr)
                    for _ in range(args.z_steps):
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            sc = torch.sigmoid(model.selector(dx, z.expand(nd, -1)).float()).clamp(1e-6, 1 - 1e-6)
                        th = there[:nd]
                        loss = (-(pw * want * sc.log() + (1 - want) * (1 - sc).log()) * th).sum() / th.sum().clamp(min=1)
                        opt.zero_grad(); loss.backward(); opt.step()
                    z = z.detach()
                zs[way] = z
                cands = []
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    soft = torch.sigmoid(model.selector(grids, z.expand(g, -1)).float()) * there
                    if way == "O":                                             # diagnosis only: the observed target of every grid, the test's from its output
                        soft = torch.as_tensor(np.stack([observed_mask(dxn[k], dyn[k]) for k in range(nd)] + [observed_mask(tq, yq) for tq, yq in zip(tx.cpu().numpy(), ty.cpu().numpy())]), device=device) * there
                    for tau in ((0.5,) if way == "O" else (0.5, 0.3, 0.7)):
                        m = (soft > tau).float() * there
                        em = m.repeat_interleave(kt, 0); ex = grids.repeat_interleave(kt, 0); ebg = bg.repeat_interleave(kt, 0)
                        et = torch.arange(kt, device=device).repeat(g)
                        for c in colours:
                            if c is None:
                                col = None
                            elif c == "hist":
                                col = h.repeat_interleave(kt, 0)
                            else:
                                col = torch.full((g * kt,), c, device=device, dtype=torch.long)
                            logp = recompose(model.executor(ex, ebg, em, et, col), em, ex, ebg).view(g, kt, S, S, V)
                            pred = logp.argmax(-1)
                            fits = (pred[:nd] == dy[:, None]).flatten(2).all(2).all(0)
                            loss = nll(logp[:nd].flatten(0, 1), dy.repeat_interleave(kt, 0)).view(nd, kt).sum(0)
                            for t_ in torch.nonzero(fits).flatten().tolist():
                                cands.append((float(loss[t_]), tau, c, t_, pred[nd:, t_]))
                cands.sort(key=lambda q: q[0])
                answers = []
                for q in cands:
                    if not any(bool((q[4] == p_).all()) for p_ in answers):
                        answers.append(q[4])
                    if len(answers) == 2:
                        break
                right1 = bool(answers) and bool((answers[0] == ty).all())
                right2 = right1 or (len(answers) > 1 and bool((answers[1] == ty).all()))
                hard = (soft > 0.5).float() * there                                    # diagnosis only: the test target uses the test output
                tw = torch.as_tensor(np.stack([observed_mask(dxn[k], dyn[k]) for k in range(nd)] + [observed_mask(tq, yq) for tq, yq in zip(tx.cpu().numpy(), ty.cpu().numpy())]), device=device)
                ious = ((hard * tw).flatten(1).sum(1) / ((hard + tw) > 0).float().flatten(1).sum(1).clamp(min=1)).tolist()
                out[way] = {"explained": bool(cands), "right": right1, "right in two": right2, "code": cands[0][3] if cands else None,
                            "share": float((soft[nd:] > 0.5).float().sum() / there[nd:].sum().clamp(min=1)),
                            "demo IoU": float(np.mean(ious[:nd])), "test IoU": float(np.mean(ious[nd:]))}
            # path D: the demonstrations' masks are their observed targets (computed from the demonstrations themselves, no test output),
            # so the (code, colour) search no longer needs the selector to be exact on them; only the test grid's mask comes from the
            # selector, with z of path A or B and the threshold ranked by how well they reproduce the demonstrations' observed targets
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                tc = []
                emd = want.repeat_interleave(kt, 0); exd = dx.repeat_interleave(kt, 0); ebgd = bg[:nd].repeat_interleave(kt, 0)
                etd = torch.arange(kt, device=device).repeat(nd)
                for c in colours:
                    col = None if c is None else (h[:nd].repeat_interleave(kt, 0) if c == "hist" else torch.full((nd * kt,), c, device=device, dtype=torch.long))
                    logp = recompose(model.executor(exd, ebgd, emd, etd, col), emd, exd, ebgd).view(nd, kt, S, S, V)
                    fits = (logp.argmax(-1) == dy[:, None]).flatten(2).all(2).all(0)
                    loss = nll(logp.flatten(0, 1), dy.repeat_interleave(kt, 0)).view(nd, kt).sum(0)
                    tc += [(float(loss[t_]), c, t_) for t_ in torch.nonzero(fits).flatten().tolist()]
                tc.sort(key=lambda q: q[0])
                masks = []
                for wz in ("A", "B"):
                    soft = torch.sigmoid(model.selector(grids, zs[wz].expand(g, -1)).float()) * there
                    for tau in (0.5, 0.3, 0.7):
                        m = (soft > tau).float() * there
                        iou = float(((m[:nd] * want).flatten(1).sum(1) / ((m[:nd] + want) > 0).float().flatten(1).sum(1).clamp(min=1)).mean())
                        if not any(bool((m[nd:] == q[1]).all()) for q in masks):
                            masks.append((iou, m[nd:]))
                masks.sort(key=lambda q: -q[0])
                answers = []
                nt = g - nd
                for _, c, t_ in tc[:3]:
                    for _, mt in masks[:3]:
                        col = None if c is None else (h[nd:] if c == "hist" else torch.full((nt,), c, device=device, dtype=torch.long))
                        pr = recompose(model.executor(tx, bg[nd:], mt, torch.full((nt,), t_, device=device), col), mt, tx, bg[nd:]).argmax(-1)
                        if not any(bool((pr == p_).all()) for p_ in answers):
                            answers.append(pr)
                answers = answers[:2]
                tw_t = torch.as_tensor(np.stack([observed_mask(tq, yq) for tq, yq in zip(tx.cpu().numpy(), ty.cpu().numpy())]), device=device)   # diagnosis only
                mt0 = masks[0][1]
                out["D"] = {"explained": bool(tc), "right": bool(answers) and bool((answers[0] == ty).all()),
                            "right in two": any(bool((a_ == ty).all()) for a_ in answers), "code": tc[0][2] if tc else None,
                            "share": float(mt0.sum() / there[nd:].sum().clamp(min=1)), "demo IoU": masks[0][0],
                            "test IoU": float(((mt0 * tw_t).flatten(1).sum(1) / ((mt0 + tw_t) > 0).float().flatten(1).sum(1).clamp(min=1)).mean()),
                            "test mask exact": bool((mt0 == tw_t).all())}
            # path E: a short sleep on the task's own demonstrations for the selecting side only. A copy of the reader and the selector is
            # trained for --adapt-steps steps with the training loss of the selector (observed targets of the demonstrations, z read
            # leave-one-out, random symmetry and colour permutation); the executor and the codebook stay frozen and shared. The
            # (code, colour) pair is the one of path D. No test output is used.
            if args.adapt_steps and nd >= 2 and tc:                            # only tasks whose demonstrations some (code, colour) reproduces
                import copy
                m2 = copy.deepcopy(model)
                params = [q for n_, q in m2.named_parameters() if not n_.startswith("executor")]
                for q in params:
                    q.requires_grad_(True)
                opt2 = torch.optim.Adam(params, lr=args.adapt_lr)
                rng2 = np.random.default_rng(0)
                wn = want.cpu().numpy()
                for _ in range(args.adapt_steps):
                    xb_, yb_, tb_ = [], [], []
                    for _e in range(args.adapt_batch):
                        sym = int(rng2.integers(8)); perm = np.arange(V); perm[1:10] = 1 + rng2.permutation(9)
                        xb_.append(np.stack([transform(dxn[k], sym, perm) for k in range(nd)])); yb_.append(np.stack([transform(dyn[k], sym, perm) for k in range(nd)]))
                        tb_.append(np.stack([(transform(np.where(dxn[k] == PAD, PAD, wn[k].astype(np.int64)), sym, np.arange(V)) == 1) for k in range(nd)]))
                    xa = torch.as_tensor(np.stack(xb_), device=device); ya = torch.as_tensor(np.stack(yb_), device=device)
                    ta = torch.as_tensor(np.stack(tb_), device=device).float().flatten(0, 1)
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        za = m2.leave_one_out(xa, ya).flatten(0, 1).float()
                        xaf = xa.flatten(0, 1); tha = (xaf != PAD).float()
                        sc = (torch.sigmoid(m2.selector(xaf, za).float()) * tha).clamp(1e-6, 1 - 1e-6)
                    loss = (-(a.get("pos_weight", 1.0) * ta * sc.log() + (1 - ta) * (1 - sc).log()) * tha).sum() / tha.sum()
                    opt2.zero_grad(); loss.backward(); opt2.step()
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    ze = m2.read(dx, dy).float()
                    soft = torch.sigmoid(m2.selector(grids, ze.expand(g, -1)).float()) * there
                    masks = []
                    for tau in (0.5, 0.3, 0.7):
                        m = (soft > tau).float() * there
                        iou = float(((m[:nd] * want).flatten(1).sum(1) / ((m[:nd] + want) > 0).float().flatten(1).sum(1).clamp(min=1)).mean())
                        if not any(bool((m[nd:] == q[1]).all()) for q in masks):
                            masks.append((iou, m[nd:]))
                    masks.sort(key=lambda q: -q[0])
                    answers = []
                    for _, c, t_ in tc[:3]:
                        for _, mt in masks[:3]:
                            col = None if c is None else (h[nd:] if c == "hist" else torch.full((nt,), c, device=device, dtype=torch.long))
                            pr = recompose(model.executor(tx, bg[nd:], mt, torch.full((nt,), t_, device=device), col), mt, tx, bg[nd:]).argmax(-1)
                            if not any(bool((pr == p_).all()) for p_ in answers):
                                answers.append(pr)
                    answers = answers[:2]
                    mt0 = masks[0][1]
                    out["E"] = {"explained": bool(tc), "right": bool(answers) and bool((answers[0] == ty).all()),
                                "right in two": any(bool((a_ == ty).all()) for a_ in answers), "code": tc[0][2] if tc else None,
                                "share": float(mt0.sum() / there[nd:].sum().clamp(min=1)), "demo IoU": masks[0][0],
                                "test IoU": float(((mt0 * tw_t).flatten(1).sum(1) / ((mt0 + tw_t) > 0).float().flatten(1).sum(1).clamp(min=1)).mean()),
                                "test mask exact": bool((mt0 == tw_t).all())}
                del m2
            elif args.adapt_steps:
                out["E"] = dict(out["D"])
            rows.append({"split": split, "task": name, "A": name in A, "B": name in B, **{f"{w} {k}": v for w, d_ in out.items() for k, v in d_.items()}})
    res = {}
    ways = ["A", "B", "D"] + (["E"] if args.adapt_steps else []) + (["O"] if args.oracle_mask else [])
    for split in args.splits:
        r = [o for o in rows if o["split"] == split]
        for way in ways:
            for name, sel in (("all", lambda o: True), ("B", lambda o: o["B"]), ("A", lambda o: o["A"])):
                q = [o for o in r if sel(o)]
                res[f"path {way}, {split}, {name}"] = {"tasks": len(q), "demonstrations explained": round(np.mean([o[f"{way} explained"] for o in q]), 3),
                                                       "right": round(np.mean([o[f"{way} right"] for o in q]), 3), "right in two attempts": round(np.mean([o[f"{way} right in two"] for o in q]), 3),
                                                       "selected share": round(np.mean([o[f"{way} share"] for o in q]), 3),
                                                       "demo mask IoU": round(np.mean([o[f"{way} demo IoU"] for o in q]), 3), "test mask IoU": round(np.mean([o[f"{way} test IoU"] for o in q]), 3)}
                if way in ("D", "E"):
                    res[f"path {way}, {split}, {name}"]["test mask exact"] = round(np.mean([o[f"{way} test mask exact"] for o in q]), 3)
                    res[f"path {way}, {split}, {name}"]["test mask exact among explained"] = round(np.mean([o[f"{way} test mask exact"] for o in q if o[f"{way} explained"]]), 3) if any(o[f"{way} explained"] for o in q) else None
            used = Counter(o[f"{way} code"] for o in r if o[f"{way} explained"])
            res[f"path {way}, {split}, codes"] = {"codes used by explained tasks": len(used), "codes shared by two or more tasks": sum(1 for c in used.values() if c > 1),
                                                  "explained tasks on a shared code": sum(c for c in used.values() if c > 1)}
    print(json.dumps(res, indent=1), flush=True)
    (args.run / args.out_name).write_text(json.dumps({"summary": res, "tasks": rows}, indent=1))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--rearc", type=Path, nargs="+", default=[Path("data/arc/rearc_train_16.npz")], help="one or more task files, e.g. re-ARC and BARC")
    t.add_argument("--file-shares", type=float, nargs="+", help="share of episodes drawn from each task file (default: by task count)")
    t.add_argument("--zdim", type=int, default=32)
    t.add_argument("--sel-loops", type=int, default=1, help="the selector's blocks run this many times with shared weights")
    t.add_argument("--colour-in", choices=["none", "arg", "hist"], default="none", help="colour input to the executor, read from the other pairs' outputs")
    t.add_argument("--kt", type=int, default=32)
    t.add_argument("--d", type=int, default=128)
    t.add_argument("--layers-read", type=int, default=4)
    t.add_argument("--layers-sel", type=int, default=4)
    t.add_argument("--layers-exe", type=int, default=6)
    t.add_argument("--context", action="store_true")
    t.add_argument("--changed-objects", type=float, default=0.0, help="weight of the observed selector target: input objects holding a changed cell")
    t.add_argument("--exe-coords", action="store_true", help="the executor gets row, column and coordinate positions too")
    t.add_argument("--exe-loops", type=int, default=1, help="the executor's blocks run this many times with shared weights")
    t.add_argument("--no-perm", action="store_true", help="no colour permutation of the training episodes (symmetries stay)")
    t.add_argument("--object-pairs-only", action="store_true", help="train only on pairs whose change touches an input object")
    t.add_argument("--executor-observed", action="store_true", help="diagnosis: the executor is trained on the observed target as its mask; codes still by hard EM")
    t.add_argument("--coords", action="store_true", help="reader and selector get row, column and coordinate positions instead of free cell vectors")
    t.add_argument("--pos-weight", type=float, default=1.0, help="weight of the object cells in the observed target's cross-entropy")
    t.add_argument("--reader-objects", action="store_true", help="the reader sees the input objects holding a changed cell (else the changed cells)")
    t.add_argument("--agree", choices=["none", "infonce", "vicreg"], default="none", help="label-free agreement of z read from demonstrations 0-1 and 2-3")
    t.add_argument("--agree-weight", type=float, default=0.2)
    t.add_argument("--agree-tau", type=float, default=0.1)
    t.add_argument("--rich", action="store_true", help="reader pools changed-cell, object-cell and all-cell means; demonstrations attend to each other")
    t.add_argument("--batch", type=int, default=16)
    t.add_argument("--steps", type=int, default=30000)
    t.add_argument("--lr", type=float, default=3e-4)
    t.add_argument("--m-size", type=float, default=0.4)
    t.add_argument("--price", type=float, default=1.0)
    t.add_argument("--price-until", type=int, default=6000)
    t.add_argument("--hard-from", type=int, default=3000)
    t.add_argument("--log-every", type=int, default=200)
    t.add_argument("--save-every", type=int, default=5000)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--out", type=Path, required=True)
    e = sub.add_parser("eval")
    e.add_argument("--run", type=Path, required=True)
    e.add_argument("--evaluation", type=Path, default=Path("data/arc/arc_evaluation_16.npz"))
    e.add_argument("--training", type=Path, default=Path("data/arc/arc_training_16.npz"))
    e.add_argument("--subsets", type=Path, default=Path("data/arc/arc16_subsets.json"))
    e2 = sub.add_parser("eval2", help="frozen: path A (z read) and path B (z optimised to the demonstrations' observed targets), (code, colour) search")
    e2.add_argument("--run", type=Path, required=True)
    e2.add_argument("--evaluation", type=Path, default=Path("data/arc/arc_evaluation_16.npz"))
    e2.add_argument("--training", type=Path, default=Path("data/arc/arc_training_16.npz"))
    e2.add_argument("--subsets", type=Path, default=Path("data/arc/arc16_subsets.json"))
    e2.add_argument("--z-steps", type=int, default=50)
    e2.add_argument("--z-lr", type=float, default=0.05)
    e2.add_argument("--adapt-steps", type=int, default=0, help="path E: steps of a per-task sleep of the reader and selector on the demonstrations' observed targets")
    e2.add_argument("--adapt-lr", type=float, default=3e-4)
    e2.add_argument("--adapt-batch", type=int, default=8)
    e2.add_argument("--splits", nargs="+", default=["evaluation", "training"])
    e2.add_argument("--out-name", default="eval2.json")
    e2.add_argument("--oracle-mask", action="store_true", help="diagnosis: also a path O with the observed target of every grid as the mask")
    e2.add_argument("--z-pos-weight", type=float, default=1.0, help="path B: object-cell weight of the cross-entropy that z is optimised on")
    args = p.parse_args()
    {"train": train, "eval": evaluate, "eval2": evaluate2}[args.cmd](args)


if __name__ == "__main__":
    main()
