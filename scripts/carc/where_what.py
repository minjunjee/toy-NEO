#!/usr/bin/env python3
"""Where to change and what to do as two codes: a controlled test before ARC (docs/reports/2026-12-18-arc-where-what-design.md).

Data. A 10x10 grid holds 2 to 4 objects on background 0. A task is a pair of rules: a selection rule picks some objects (the
largest, the smallest, the red ones, the blue ones, the topmost, the leftmost) and a transformation rule changes the picked objects
(recolour to 5, recolour to 8, flip left-right in its box, flip up-down in its box, erase, move down one cell). Of the 36 pairs, 8
are held out: each selection rule and each transformation rule is seen in training with other partners. An episode has 4
demonstrations and a query.

Model. Two codebooks. A selection code s goes into a small selector that sees only the grid and s and gives each cell a weight;
a transformation code t goes into the executor, which sees only the selected cells (the rest set to the grid's background, its
most common colour; nothing of the original input) and gives the new grid. The cells the selector left out are laid back where
the executor gives background (the recomposition of src/models/neo_carc_masked.py).

Training is hard EM on groups of two pairs of one task. E step, in two stages: the 16 selection codes make masks; the 4 whose
masks best cover the cells that changed, less their size, are kept; every transformation code runs on each kept mask; the pair
(s, t) with the lowest reconstruction loss plus a cost on the selected cells explains the group. Early on a price on how often a
code was chosen spreads the codes. M step: the chosen pair is trained on the group (straight-through hard mask after a warm-up).

Test, weights frozen: for an episode every (s, t) runs on the 4 demonstrations; among the pairs that reproduce all of them the one
selecting fewest cells answers the query. Reported for the training pairs and the held-out pairs, and which codes each rule got.

    python scripts/carc/where_what.py data --out data/carc/where_what.npz
    python scripts/carc/where_what.py train --data data/carc/where_what.npz --out runs/where_what_s0
    python scripts/carc/where_what.py eval --run runs/where_what_s0
"""
from __future__ import annotations

import argparse
import json
import math
import time
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

S = 10
SELECT = ["largest", "smallest", "red", "blue", "topmost", "leftmost"]
CHANGE = ["recolour5", "recolour8", "flip_lr", "flip_ud", "erase", "down1"]
HELD = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 0), (0, 4), (3, 1)]
COLOURS = [1, 2, 3, 4, 6, 7, 9]


# ---------------------------------------------------------------- data

def shape(rng):
    h, w = int(rng.integers(1, 4)), int(rng.integers(1, 4))
    size = int(rng.integers(2, min(6, h * w) + 1)) if h * w >= 2 else 1
    if h * w < 2:
        h, w, size = 1, 2, 2
    cells = {(int(rng.integers(0, h)), int(rng.integers(0, w)))}
    while len(cells) < size:
        r, c = list(cells)[int(rng.integers(0, len(cells)))]
        dr, dc = [(0, 1), (1, 0), (0, -1), (-1, 0)][int(rng.integers(0, 4))]
        if 0 <= r + dr < h and 0 <= c + dc < w:
            cells.add((r + dr, c + dc))
    r0, c0 = min(r for r, _ in cells), min(c for _, c in cells)
    return sorted((r - r0, c - c0) for r, c in cells)


def place(rng, n, force_colour=None):
    """n objects, not touching (4-neighbourhood), on an empty grid: list of (cells, colour)."""
    taken = np.zeros((S, S), dtype=bool)
    objects = []
    for k in range(n):
        for _ in range(100):
            sh = shape(rng)
            h, w = max(r for r, _ in sh) + 1, max(c for _, c in sh) + 1
            r0, c0 = int(rng.integers(0, S - h + 1)), int(rng.integers(0, S - w + 1))
            cells = [(r0 + r, c0 + c) for r, c in sh]
            if any(taken[max(0, r - 1): r + 2, max(0, c - 1): c + 2].any() for r, c in cells):
                continue
            colour = force_colour if (force_colour is not None and k == 0) else int(rng.choice(COLOURS))
            for r, c in cells:
                taken[r, c] = True
            objects.append((cells, colour))
            break
    return objects if len(objects) == n else None


def pick(rule, objects):
    sizes = [len(c) for c, _ in objects]
    tops = [min(r for r, _ in c) for c, _ in objects]
    lefts = [min(cc for _, cc in c) for c, _ in objects]
    if rule == 0:
        m = max(sizes); chosen = [i for i, s in enumerate(sizes) if s == m]
        return chosen if len(chosen) == 1 else None
    if rule == 1:
        m = min(sizes); chosen = [i for i, s in enumerate(sizes) if s == m]
        return chosen if len(chosen) == 1 else None
    if rule in (2, 3):
        want = 2 if rule == 2 else 1
        chosen = [i for i, (_, col) in enumerate(objects) if col == want]
        return chosen if 0 < len(chosen) < len(objects) else None
    vals = tops if rule == 4 else lefts
    m = min(vals); chosen = [i for i, v in enumerate(vals) if v == m]
    return chosen if len(chosen) == 1 else None


def change(rule, objects, chosen):
    """The output grid, or None when the rule does not change every chosen object or leaves the grid."""
    out = np.zeros((S, S), dtype=np.int64)
    for i, (cells, col) in enumerate(objects):
        if i not in chosen:
            for r, c in cells:
                out[r, c] = col
    others = np.zeros((S, S), dtype=bool)
    for i, (cells, _) in enumerate(objects):
        if i not in chosen:
            for r, c in cells:
                others[max(0, r - 1): r + 2, max(0, c - 1): c + 2] = True
    for i in chosen:
        cells, col = objects[i]
        if rule in (0, 1):
            new = [(r, c, 5 if rule == 0 else 8) for r, c in cells]
        elif rule in (2, 3):
            rs, cs = [r for r, _ in cells], [c for _, c in cells]
            new = [((r, min(cs) + max(cs) - c) if rule == 2 else (min(rs) + max(rs) - r, c)) + (col,) for r, c in cells]
            if sorted((r, c) for r, c, _ in new) == sorted(cells):
                return None
        elif rule == 4:
            new = []
        else:
            new = [(r + 1, c, col) for r, c in cells]
            if any(r >= S or others[r, c] for r, c, _ in new):
                return None
        for r, c, v in new:
            out[r, c] = v
    return out


def render(objects):
    g = np.zeros((S, S), dtype=np.int64)
    for cells, col in objects:
        for r, c in cells:
            g[r, c] = col
    return g


def episode(args):
    s, t, seed = args
    rng = np.random.default_rng(seed)
    xs, ys, ms = [], [], []
    while len(xs) < 5:
        force = 2 if s == 2 else 1 if s == 3 else None
        objects = place(rng, int(rng.integers(2, 5)), force)
        if objects is None:
            continue
        chosen = pick(s, objects)
        if chosen is None:
            continue
        y = change(t, objects, chosen)
        if y is None:
            continue
        xs.append(render(objects)); ys.append(y)
        mask = np.zeros((S, S), dtype=np.uint8)
        for i in chosen:
            for r, c in objects[i][0]:
                mask[r, c] = 1
        ms.append(mask)
    return np.stack(xs), np.stack(ys), np.stack(ms)


def data(args) -> None:
    jobs, tags = [], []
    held = set(HELD)
    for s in range(len(SELECT)):
        for t in range(len(CHANGE)):
            n = args.held_episodes if (s, t) in held else args.episodes
            for k in range(n):
                jobs.append((s, t, hash((s, t, k, args.seed)) % (2**32)))
                tags.append((s, t, int((s, t) in held)))
    with Pool(args.workers) as pool:
        got = pool.map(episode, jobs, chunksize=64)
    x = np.stack([g[0] for g in got]).astype(np.uint8); y = np.stack([g[1] for g in got]).astype(np.uint8)
    tags = np.array(tags)
    mask = np.stack([g[2] for g in got]).astype(np.uint8)                      # the chosen objects' cells (diagnosis only; never used by train)
    np.savez_compressed(args.out, x=x, y=y, mask=mask, select=tags[:, 0], change=tags[:, 1], held=tags[:, 2],
                        select_names=np.array(SELECT), change_names=np.array(CHANGE))
    print(json.dumps({"episodes": len(x), "held-out pairs": len(held), "held-out episodes": int(tags[:, 2].sum())}), flush=True)


# ---------------------------------------------------------------- model

def place_embedding(d, coords):
    """Cell positions for a (S*S, d) grid embedding. Default: S*S free vectors, no notion of row or column order. With coords: a row
    embedding plus a column embedding plus a linear map of the normalised coordinates (r/(S-1), c/(S-1)), so that above and left of
    are linear in the input."""
    import torch
    from torch import nn

    class Coords(nn.Module):
        def __init__(self):
            super().__init__()
            self.row, self.col = nn.Embedding(S, d), nn.Embedding(S, d)
            self.lin = nn.Linear(2, d)
            r, c = torch.meshgrid(torch.arange(S), torch.arange(S), indexing="ij")
            self.register_buffer("r", r.flatten(), persistent=False); self.register_buffer("c", c.flatten(), persistent=False)

        def forward(self):
            rc = torch.stack([self.r, self.c], -1).float() / (S - 1)
            return self.row(self.r) + self.col(self.c) + self.lin(rc)

    return Coords() if coords else None


def build_model(ks, kt, d_sel, d_exe, layers_exe, layers_sel=2, coords=False):
    import torch
    from torch import nn

    class Block(nn.Module):
        def __init__(self, d):
            super().__init__()
            self.layer = nn.TransformerEncoderLayer(d, 4, 4 * d, dropout=0.0, batch_first=True, norm_first=True)

        def forward(self, x):
            return self.layer(x)

    class Selector(nn.Module):
        """grid (N,S,S), selection code (N,) -> cell logits (N,S,S). Sees nothing but the grid and the code."""

        def __init__(self):
            super().__init__()
            self.colour = nn.Embedding(10, d_sel)
            self.coords = place_embedding(d_sel, coords)
            if self.coords is None:
                self.place = nn.Parameter(torch.randn(S * S, d_sel) * 0.02)
            self.book = nn.Embedding(ks, d_sel)
            self.blocks = nn.ModuleList([Block(d_sel) for _ in range(layers_sel)])
            self.head = nn.Linear(d_sel, 1)

        def forward(self, grid, s):
            x = self.colour(grid.flatten(1)) + (self.place if self.coords is None else self.coords()) + self.book(s)[:, None]
            for b in self.blocks:
                x = b(x)
            return self.head(x).view(-1, S, S)

    class Executor(nn.Module):
        """selected cells (N,S,S) as a soft weight over the grid's colours, transformation code (N,) -> logits (N,S,S,10)."""

        def __init__(self):
            super().__init__()
            self.colour = nn.Embedding(10, d_exe); self.place = nn.Parameter(torch.randn(S * S, d_exe) * 0.02)
            self.book = nn.Embedding(kt, d_exe)
            self.blocks = nn.ModuleList([Block(d_exe) for _ in range(layers_exe)])
            self.head = nn.Linear(d_exe, 10)

        def forward(self, grid, background, m, t):
            e = m.flatten(1)[..., None] * self.colour(grid.flatten(1)) + (1 - m.flatten(1)[..., None]) * self.colour(background)[:, None]
            code = self.book(t)[:, None]
            x = torch.cat([code, e + self.place + code], dim=1)
            for b in self.blocks:
                x = b(x)
            return self.head(x[:, 1:]).view(-1, S, S, 10)

    class WhereWhat(nn.Module):
        def __init__(self):
            super().__init__()
            self.selector, self.executor = Selector(), Executor()
            self.ks, self.kt = ks, kt

    return WhereWhat()


def background(grid):
    """The most common colour of each grid (N,S,S) -> (N,)."""
    import torch
    return torch.nn.functional.one_hot(grid.flatten(1), 10).sum(1).argmax(-1)


def agreement(za, zb, kind, tau=0.25):
    """Label-free signal that the selection vectors read from two disjoint halves of one episode's demonstrations agree.
    infonce: each half must pick its own episode's other half among the batch (other episodes are the negatives, so two episodes with
    the same rule are pushed apart too). vicreg: the halves are pulled together, while every dimension keeps a spread across the
    batch and dimensions stay uncorrelated; there are no negatives."""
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


def recompose(logits, m, grid, bg):
    """log-probabilities of the output: where the executor gives background, the unselected input is laid back."""
    import torch
    p = torch.softmax(logits.float(), dim=-1)
    one = torch.nn.functional.one_hot(grid, 10).float()
    stays = (1 - m)[..., None] * one + m[..., None] * p
    pb = p.gather(-1, bg[:, None, None, None].expand(-1, S, S, 1))
    return torch.log(((1 - pb) * p + pb * stays).clamp(min=1e-8))


def nll(logp, y):
    return -logp.gather(-1, y[..., None]).squeeze(-1).flatten(1).sum(1)


def train(args) -> None:
    import torch
    torch.manual_seed(args.seed); rng = np.random.default_rng(args.seed)
    device = torch.device("cuda")
    with np.load(args.data) as f:
        x, y, held = f["x"], f["y"], f["held"]
        sel, chg = f["select"], f["change"]
    train_rows = np.flatnonzero(held == 0)
    model = build_model(args.ks, args.kt, args.d_sel, args.d_exe, args.layers, args.sel_layers).to(device)
    g = args.group
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 500) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / args.steps))))
    use_s, use_t = np.ones(args.ks), np.ones(args.kt)
    args.out.mkdir(parents=True, exist_ok=True)
    log = open(args.out / "train.jsonl", "w")
    t0 = time.time()
    for step in range(args.steps):
        rows = rng.choice(train_rows, size=args.batch)
        pairs = np.stack([rng.choice(5, size=g, replace=False) for _ in rows])
        xb = torch.as_tensor(x[rows[:, None], pairs], device=device).long()             # (B,2,S,S)
        yb = torch.as_tensor(y[rows[:, None], pairs], device=device).long()
        b = len(rows)
        xf, yf = xb.flatten(0, 1), yb.flatten(0, 1)
        bg = background(xf)
        price = args.price * max(0.0, 1 - step / args.price_until)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            # stage 1: every selection code makes a mask; keep the top `keep` by coverage of the changed cells less size
            sx = xf.repeat_interleave(args.ks, 0); sc = torch.arange(args.ks, device=device).repeat(len(xf))
            masks = torch.sigmoid(model.selector(sx, sc).float()).view(b, g, args.ks, S, S)
            changed = (xb != yb).float()[:, :, None]
            cover = (masks * changed).flatten(3).sum(3) / changed.flatten(3).sum(3).clamp(min=1)
            size = masks.flatten(3).mean(3)
            score = (cover - args.size_cost * size).mean(1) - price * torch.as_tensor(use_s / use_s.sum(), device=device)
            if step < args.explore_until:                                                  # early: some groups try random selection codes
                score = score + torch.rand_like(score) * args.explore
            top = score.topk(args.keep, dim=1).indices                                     # (B,keep)
            # stage 2: every transformation code on every kept mask
            m = masks.gather(2, top[:, None, :, None, None].expand(-1, g, -1, S, S))      # (B,g,keep,S,S)
            mm = (m > 0.5).float() if step >= args.hard_from else m
            reps = args.keep * args.kt
            ex = xb[:, :, None].expand(-1, -1, reps, -1, -1).reshape(-1, S, S)
            ey = yb[:, :, None].expand(-1, -1, reps, -1, -1).reshape(-1, S, S)
            em = mm[:, :, :, None].expand(-1, -1, -1, args.kt, -1, -1).reshape(-1, S, S)
            et = torch.arange(args.kt, device=device).repeat(b * g * args.keep)
            ebg = bg.view(b, g)[:, :, None].expand(-1, -1, reps).reshape(-1)
            cost = []
            for a in range(0, len(ex), args.rows):
                sl = slice(a, a + args.rows)
                lg = model.executor(ex[sl], ebg[sl], em[sl], et[sl])
                cost.append(nll(recompose(lg, em[sl], ex[sl], ebg[sl]), ey[sl]))
            cost = torch.cat(cost).view(b, g, args.keep, args.kt).sum(1)                   # (B,keep,kt)
            cost = cost + args.e_size * mm.flatten(3).sum(3).sum(1)[:, :, None] + price * torch.as_tensor(use_t / use_t.sum(), device=device) * 100
            best = cost.flatten(1).argmin(1)
            s_star = top.gather(1, (best // args.kt)[:, None]).squeeze(1); t_star = best % args.kt
        for v in s_star.tolist():
            use_s[v] += 1
        for v in t_star.tolist():
            use_t[v] += 1
        with torch.autocast("cuda", dtype=torch.bfloat16):
            sc = s_star.repeat_interleave(g); tc = t_star.repeat_interleave(g)
            soft = torch.sigmoid(model.selector(xf, sc).float())
            mm = ((soft > 0.5).float() + soft - soft.detach()) if step >= args.hard_from else soft
            logp = recompose(model.executor(xf, bg, mm, tc), mm, xf, bg)
            loss_rec = nll(logp, yf).mean() / (S * S)
            loss = loss_rec + args.m_size * soft.mean()
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
        if (step + 1) % args.log_every == 0:
            with torch.no_grad():
                right = (logp.argmax(-1) == yf).flatten(1).all(1).float().mean().item()
            rec = {"step": step + 1, "loss": round(loss_rec.item(), 4), "pairs exact": round(right, 3), "selected share": round(soft.mean().item(), 3),
                   "selection codes used": int((use_s > 1 + 0.002 * use_s.sum()).sum()), "transformation codes used": int((use_t > 1 + 0.002 * use_t.sum()).sum()),
                   "seconds": round(time.time() - t0)}
            log.write(json.dumps(rec) + "\n"); log.flush()
            print(json.dumps(rec), flush=True)
            use_s *= 0.9; use_t *= 0.9
    torch.save({"state": model.state_dict(), "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}}, args.out / "model.pt")


def evaluate(args) -> None:
    import torch
    device = torch.device("cuda")
    saved = torch.load(args.run / "model.pt", map_location=device)
    a = saved["args"]
    model = build_model(a["ks"], a["kt"], a["d_sel"], a["d_exe"], a["layers"], a.get("sel_layers", 2)).to(device)
    model.load_state_dict(saved["state"]); model.eval()
    with np.load(a["data"]) as f:
        x, y, held, sel, chg = f["x"], f["y"], f["held"], f["select"], f["change"]
    rng = np.random.default_rng(1)
    rows = np.concatenate([rng.choice(np.flatnonzero(held == 1), size=min(args.episodes, int((held == 1).sum())), replace=False),
                           rng.choice(np.flatnonzero(held == 0), size=args.episodes, replace=False)])
    ks, kt = a["ks"], a["kt"]
    out = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for i in rows:
            xs = torch.as_tensor(x[i], device=device).long(); ys = torch.as_tensor(y[i], device=device).long()   # (5,S,S): 4 demonstrations, 1 query
            bg = background(xs)
            m = (torch.sigmoid(model.selector(xs.repeat_interleave(ks, 0), torch.arange(ks, device=device).repeat(5)).float()) > 0.5).float().view(5, ks, S, S)
            ex = xs[:, None, None].expand(-1, ks, kt, -1, -1).reshape(-1, S, S)
            em = m[:, :, None].expand(-1, -1, kt, -1, -1).reshape(-1, S, S)
            et = torch.arange(kt, device=device).repeat(5 * ks)
            ebg = bg[:, None].expand(-1, ks * kt).reshape(-1)
            pred = torch.cat([recompose(model.executor(ex[s:s + 4096], ebg[s:s + 4096], em[s:s + 4096], et[s:s + 4096]), em[s:s + 4096], ex[s:s + 4096], ebg[s:s + 4096]).argmax(-1)
                              for s in range(0, len(ex), 4096)]).view(5, ks, kt, S, S)
            fits = (pred[:4] == ys[:4, None, None]).flatten(3).all(3).all(0)               # (ks,kt): reproduces every demonstration
            ok = torch.nonzero(fits)
            answer, choice = False, None
            if len(ok):
                sizes = m[:4].flatten(2).sum(2).sum(0)[ok[:, 0]]
                s_, t_ = ok[sizes.argmin()].tolist()
                answer = bool((pred[4, s_, t_] == ys[4]).all()); choice = (s_, t_)
            out.append({"held": int(held[i]), "select": int(sel[i]), "change": int(chg[i]), "explained": bool(len(ok)), "right": answer, "codes": choice})
    res = {}
    for h, name in ((1, "held-out pairs"), (0, "training pairs")):
        r = [o for o in out if o["held"] == h]
        res[name] = {"episodes": len(r), "demonstrations explained": round(np.mean([o["explained"] for o in r]), 3), "query right": round(np.mean([o["right"] for o in r]), 3)}
    by_s, by_t = defaultdict(Counter), defaultdict(Counter)
    for o in out:
        if o["held"] == 0 and o["codes"]:
            by_s[SELECT[o["select"]]][o["codes"][0]] += 1; by_t[CHANGE[o["change"]]][o["codes"][1]] += 1
    res["selection codes per rule, training pairs"] = {k: dict(v.most_common(3)) for k, v in by_s.items()}
    res["transformation codes per rule, training pairs"] = {k: dict(v.most_common(3)) for k, v in by_t.items()}
    for h, name in ((1, "held-out pairs"), (0, "training pairs")):
        r = [o for o in out if o["held"] == h]
        res[f"query right by selection rule, {name}"] = {SELECT[k]: round(np.mean([o["right"] for o in r if o["select"] == k]), 3) for k in range(len(SELECT)) if any(o["select"] == k for o in r)}
        res[f"query right by transformation rule, {name}"] = {CHANGE[k]: round(np.mean([o["right"] for o in r if o["change"] == k]), 3) for k in range(len(CHANGE)) if any(o["change"] == k for o in r)}
    # purity: the share of a rule's explained training episodes that use the rule's most common code, and how many rules share a code
    purity = {}
    for kind, table, names in (("selection", by_s, SELECT), ("transformation", by_t, CHANGE)):
        top = {k: v.most_common(1)[0] for k, v in table.items() if v}
        purity[kind] = {k: round(c / sum(table[k].values()), 3) for k, (_, c) in top.items()}
        owners = Counter(code for code, _ in top.values())
        purity[kind + " codes that are the top code of two or more rules"] = sum(1 for c in owners.values() if c > 1)
    res["code purity, training pairs"] = purity
    held_rows = [o for o in out if o["held"] == 1]
    # a held-out pair solved with the codes its two rules got on training pairs: the codes compose
    res["held-out right with both training codes"] = round(np.mean([o["right"] and o["codes"] is not None and by_s[SELECT[o["select"]]] and by_t[CHANGE[o["change"]]]
                                                                     and o["codes"][0] == by_s[SELECT[o["select"]]].most_common(1)[0][0] and o["codes"][1] == by_t[CHANGE[o["change"]]].most_common(1)[0][0]
                                                                     for o in held_rows]), 3) if held_rows else None
    res["held-out by pair"] = {f"{SELECT[s]}+{CHANGE[t]}": round(np.mean([o["right"] for o in held_rows if (o["select"], o["change"]) == (s, t)]), 3) for s, t in HELD}
    print(json.dumps(res, indent=1), flush=True)
    (args.run / "eval.json").write_text(json.dumps(res, indent=1))


# ---------------------------------------------------------------- discrete selection codes chosen by the observed target

def observed_objects(x, y):
    """(..., S, S) input and output grids -> the input objects (4-connected cells of one colour other than the grid's most common
    colour) that hold a changed cell. Computed from the pair alone: no rule, no true mask."""
    from scipy import ndimage
    flat_x, flat_y = x.reshape(-1, S, S), y.reshape(-1, S, S)
    out = np.zeros(flat_x.shape, dtype=np.uint8)
    for k in range(len(flat_x)):
        g, ch = flat_x[k], flat_x[k] != flat_y[k]
        bgc = np.bincount(g.flatten(), minlength=10).argmax()
        for c in np.unique(g):
            if c == bgc:
                continue
            lab, n = ndimage.label(g == c)
            for i in range(1, n + 1):
                if ch[lab == i].any():
                    out[k][lab == i] = 1
    return out.reshape(x.shape)


def weighted_bce(soft, want, pos_weight):
    """(..., S, S) cell probabilities against a 0/1 target, object cells weighted pos_weight; mean over cells."""
    sc = soft.clamp(1e-6, 1 - 1e-6)
    return -(pos_weight * want * sc.log() + (1 - want) * (1 - sc).log()).flatten(-2).mean(-1)


def train_obs(args) -> None:
    """Both where and what as discrete codebooks chosen by hard EM. Each episode (all 5 pairs) gets one selection code s and one
    transformation code t. E step for s: the code whose masks best match the observed target of the 5 pairs (object-weighted cross-
    entropy) plus an early usage price; E step for t: the code whose execution on the s mask best reproduces the 5 outputs, as in
    train-read. M step: reconstruction through the mask, the observed-target cross-entropy for the selector, and the selected share."""
    import torch
    torch.manual_seed(args.seed); rng = np.random.default_rng(args.seed)
    device = torch.device("cuda")
    with np.load(args.data) as f:
        x, y, held, true_mask = f["x"], f["y"], f["held"], f["mask"]
    touched = observed_objects(x, y)
    print(json.dumps({"observed target equals the chosen objects (diagnosis)": round(float((touched == true_mask).reshape(len(x) * x.shape[1], -1).all(1).mean()), 3)}), flush=True)
    train_rows = np.flatnonzero(held == 0)
    model = build_model(args.ks, args.kt, args.d_sel, args.d_exe, args.layers, args.sel_layers, coords=args.coords).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s_: min(1.0, (s_ + 1) / 500) * 0.5 * (1 + math.cos(math.pi * min(1.0, s_ / args.steps))))
    use_s, use_t = np.ones(args.ks), np.ones(args.kt)
    args.out.mkdir(parents=True, exist_ok=True)
    log = open(args.out / "train.jsonl", "w")
    t0 = time.time()
    for step in range(args.steps):
        rows = rng.choice(train_rows, size=args.batch)
        xb = torch.as_tensor(x[rows], device=device).long(); yb = torch.as_tensor(y[rows], device=device).long()      # (B,5,S,S)
        want = torch.as_tensor(touched[rows], device=device).float()
        b, n = xb.shape[:2]
        xf, yf = xb.flatten(0, 1), yb.flatten(0, 1)
        bg = background(xf)
        price = args.price * max(0.0, 1 - step / args.price_until)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            sx = xf.repeat_interleave(args.ks, 0); sc = torch.arange(args.ks, device=device).repeat(len(xf))
            masks = torch.sigmoid(model.selector(sx, sc).float()).view(b, n, args.ks, S, S)
            cost_s = weighted_bce(masks, want[:, :, None], args.pos_weight).sum(1)                 # (B,ks)
            cost_s = cost_s + price * torch.as_tensor(use_s / use_s.sum(), device=device) * args.price_scale_s
            s_star = cost_s.argmin(1)
            ms = masks[torch.arange(b, device=device), :, s_star]                                   # (B,n,S,S)
            md = ((ms > 0.5).float() if step >= args.hard_from else ms).flatten(0, 1)
            ex = xf.repeat_interleave(args.kt, 0); em = md.repeat_interleave(args.kt, 0); ebg = bg.repeat_interleave(args.kt, 0)
            et = torch.arange(args.kt, device=device).repeat(len(xf))
            cost_t = torch.cat([nll(recompose(model.executor(ex[a:a + args.rows], ebg[a:a + args.rows], em[a:a + args.rows], et[a:a + args.rows]),
                                              em[a:a + args.rows], ex[a:a + args.rows], ebg[a:a + args.rows]), yf.repeat_interleave(args.kt, 0)[a:a + args.rows])
                                for a in range(0, len(ex), args.rows)]).view(b, n, args.kt).sum(1)
            cost_t = cost_t + price * torch.as_tensor(use_t / use_t.sum(), device=device) * 100
            t_star = cost_t.argmin(1)
        for v in s_star.tolist():
            use_s[v] += 1
        for v in t_star.tolist():
            use_t[v] += 1
        with torch.autocast("cuda", dtype=torch.bfloat16):
            soft = torch.sigmoid(model.selector(xf, s_star.repeat_interleave(n)).float())
            m = ((soft > 0.5).float() + soft - soft.detach()) if step >= args.hard_from else soft
            logp = recompose(model.executor(xf, bg, m, t_star.repeat_interleave(n)), m, xf, bg)
            loss_rec = nll(logp, yf).mean() / (S * S)
            loss_obs = weighted_bce(soft, want.flatten(0, 1), args.pos_weight).mean()
            loss = loss_rec + args.changed_objects * loss_obs + args.m_size * soft.mean()
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
        if (step + 1) % args.log_every == 0:
            with torch.no_grad():
                right = (logp.argmax(-1) == yf).flatten(1).all(1).float().mean().item()
                tm = torch.as_tensor(true_mask[rows], device=device).float().flatten(0, 1)
                mask_exact = ((soft > 0.5).float() == tm).flatten(1).all(1).float().mean().item()
            rec = {"step": step + 1, "loss": round(loss_rec.item(), 4), "observed-target loss": round(loss_obs.item(), 4), "pairs exact": round(right, 3),
                   "selected share": round(soft.mean().item(), 3), "mask equals the chosen objects (diagnosis)": round(mask_exact, 3),
                   "selection codes used": int((use_s > 1 + 0.002 * use_s.sum()).sum()), "transformation codes used": int((use_t > 1 + 0.002 * use_t.sum()).sum()),
                   "seconds": round(time.time() - t0)}
            log.write(json.dumps(rec) + "\n"); log.flush(); print(json.dumps(rec), flush=True)
            use_s *= 0.9; use_t *= 0.9
    torch.save({"state": model.state_dict(), "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}}, args.out / "model.pt")


def eval_obs(args) -> None:
    """Frozen weights. The selection code is the one whose masks best match the observed targets of the 4 demonstrations; the
    transformation code is searched on those masks so that every demonstration is reproduced; the query is answered with both."""
    import torch
    device = torch.device("cuda")
    saved = torch.load(args.run / "model.pt", map_location=device)
    a = saved["args"]
    model = build_model(a["ks"], a["kt"], a["d_sel"], a["d_exe"], a["layers"], a["sel_layers"], coords=a.get("coords", False)).to(device)
    model.load_state_dict(saved["state"]); model.eval()
    with np.load(a["data"]) as f:
        x, y, held, sel, chg, true_mask = f["x"], f["y"], f["held"], f["select"], f["change"], f["mask"]
    rng = np.random.default_rng(1)
    rows = np.concatenate([rng.choice(np.flatnonzero(held == 1), size=min(args.episodes, int((held == 1).sum())), replace=False),
                           rng.choice(np.flatnonzero(held == 0), size=args.episodes, replace=False)])
    touched = observed_objects(x[rows, :4], y[rows, :4])
    ks, kt, out = a["ks"], a["kt"], []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for j, i in enumerate(rows):
            xs = torch.as_tensor(x[i], device=device).long(); ys = torch.as_tensor(y[i], device=device).long()
            masks = torch.sigmoid(model.selector(xs.repeat_interleave(ks, 0), torch.arange(ks, device=device).repeat(5)).float()).view(5, ks, S, S)
            want = torch.as_tensor(touched[j], device=device).float()                               # (4,S,S), demonstrations only
            s_ = int(weighted_bce(masks[:4], want[:, None], a["pos_weight"]).sum(0).argmin())
            m = (masks[:, s_] > 0.5).float()
            if args.true_mask:
                m = torch.as_tensor(true_mask[i], device=device).float()
            bg = background(xs)
            pred = recompose(model.executor(xs.repeat_interleave(kt, 0), bg.repeat_interleave(kt, 0), m.repeat_interleave(kt, 0), torch.arange(kt, device=device).repeat(5)),
                             m.repeat_interleave(kt, 0), xs.repeat_interleave(kt, 0), bg.repeat_interleave(kt, 0)).argmax(-1).view(5, kt, S, S)
            fits = (pred[:4] == ys[:4, None]).flatten(2).all(2).all(0)
            ok = torch.nonzero(fits).flatten().tolist()
            t_ = ok[0] if ok else None
            right = bool(t_ is not None and (pred[4, t_] == ys[4]).all())
            mask_ok = bool((m[4] == torch.as_tensor(true_mask[i, 4], device=device).float()).all())
            out.append({"held": int(held[i]), "select": int(sel[i]), "change": int(chg[i]), "explained": bool(ok), "right": right, "s": s_, "t": t_, "query mask right": mask_ok})
    res = {}
    for h, name in ((1, "held-out pairs"), (0, "training pairs")):
        r = [o for o in out if o["held"] == h]
        res[name] = {"episodes": len(r), "demonstrations explained": round(np.mean([o["explained"] for o in r]), 3), "query right": round(np.mean([o["right"] for o in r]), 3),
                     "query mask equals the chosen objects": round(np.mean([o["query mask right"] for o in r]), 3)}
        res[f"query mask right by selection rule, {name}"] = {SELECT[k]: round(np.mean([o["query mask right"] for o in r if o["select"] == k]), 3) for k in range(len(SELECT)) if any(o["select"] == k for o in r)}
        res[f"query right by selection rule, {name}"] = {SELECT[k]: round(np.mean([o["right"] for o in r if o["select"] == k]), 3) for k in range(len(SELECT)) if any(o["select"] == k for o in r)}
    for key, names, field in (("selection", SELECT, "select"), ("transformation", CHANGE, "change")):
        code = "s" if key == "selection" else "t"
        table = defaultdict(Counter)
        for o in out:
            if o["held"] == 0 and o[code] is not None:
                table[names[o[field]]][o[code]] += 1
        res[f"{key} code purity, training pairs"] = {k: round(v.most_common(1)[0][1] / sum(v.values()), 3) for k, v in table.items()}
        res[f"{key} codes, training pairs"] = {k: dict(v.most_common(3)) for k, v in table.items()}
        by_code = defaultdict(Counter)                                         # the other direction: does a code mix rules?
        for rule, codes in table.items():
            for c, n in codes.items():
                by_code[c][rule] += n
        tot = sum(sum(v.values()) for v in by_code.values())
        res[f"{key}: P(rule | code), training pairs"] = {"episode-weighted": round(sum(v.most_common(1)[0][1] for v in by_code.values()) / max(1, tot), 3),
                                                         "lowest code": round(min(v.most_common(1)[0][1] / sum(v.values()) for v in by_code.values()), 3) if by_code else None,
                                                         "codes": len(by_code)}
    hr = [o for o in out if o["held"] == 1]
    res["held-out by pair"] = {f"{SELECT[s__]}+{CHANGE[t__]}": round(np.mean([o["right"] for o in hr if (o["select"], o["change"]) == (s__, t__)]), 3) for s__, t__ in HELD}
    print(json.dumps(res, indent=1), flush=True)
    (args.run / ("eval_obs_truemask.json" if args.true_mask else "eval_obs.json")).write_text(json.dumps(res, indent=1))


# ---------------------------------------------------------------- reading the selection from the demonstrations

def build_read_model(kt, d=128, layers_prog=2, layers_sel=4, layers_exe=4, zdim=32, rich=False, reader_objects=False, coords=False):
    """A selection programmer reads each demonstration as its input grid and the cells that changed (never the output colours) and
    pools the pairs into a selection vector z; the selector sees a grid and z; the executor is the one of build_model, with a
    transformation codebook of kt codes."""
    import torch
    from torch import nn

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.layer = nn.TransformerEncoderLayer(d, 4, 4 * d, dropout=0.0, batch_first=True, norm_first=True)

        def forward(self, x):
            return self.layer(x)

    class Reader(nn.Module):
        """input grids (N,S,S) and changed cells (N,S,S) -> one vector per pair (N,d)."""

        def __init__(self):
            super().__init__()
            self.colour = nn.Embedding(10, d); self.change = nn.Embedding(2, d)
            self.coords = place_embedding(d, coords)
            if self.coords is None:
                self.place = nn.Parameter(torch.randn(S * S, d) * 0.02)
            self.blocks = nn.ModuleList([Block() for _ in range(layers_prog)])

        def forward(self, grid, changed):
            x = self.colour(grid.flatten(1)) + self.change(changed.flatten(1)) + (self.place if self.coords is None else self.coords())
            for b in self.blocks:
                x = b(x)
            if not rich:
                return x.mean(1)
            # three means, so the few changed cells are not drowned by the background: changed cells, object cells, every cell
            ch = changed.flatten(1).float()[..., None]
            fg = (grid.flatten(1) != background(grid)[:, None]).float()[..., None]
            return torch.cat([(x * ch).sum(1) / ch.sum(1).clamp(min=1), (x * fg).sum(1) / fg.sum(1).clamp(min=1), x.mean(1)], dim=-1)

    class SelectorZ(nn.Module):
        def __init__(self):
            super().__init__()
            self.colour = nn.Embedding(10, d)
            self.coords = place_embedding(d, coords)
            if self.coords is None:
                self.place = nn.Parameter(torch.randn(S * S, d) * 0.02)
            self.cond = nn.Linear(zdim, d)
            self.blocks = nn.ModuleList([Block() for _ in range(layers_sel)])
            self.head = nn.Linear(d, 1)

        def forward(self, grid, z):
            x = self.colour(grid.flatten(1)) + (self.place if self.coords is None else self.coords()) + self.cond(z)[:, None]
            for b in self.blocks:
                x = b(x)
            return self.head(x).view(-1, S, S)

    class ReadModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.reader = Reader()
            width = 3 * d if rich else d
            # with rich reading the demonstrations attend to each other before they are pooled, so a property of the changed object can be
            # compared across pairs (is it the largest in every one?)
            self.across = nn.TransformerEncoder(nn.TransformerEncoderLayer(width, 4, 2 * width, dropout=0.0, batch_first=True, norm_first=True), 2,
                                                enable_nested_tensor=False) if rich else None
            self.pool = nn.Sequential(nn.Linear(width, d), nn.GELU(), nn.Linear(d, zdim))
            self.selector = SelectorZ()
            self.executor = build_model(1, kt, 64, d, layers_exe).executor
            self.kt = kt

        def changed(self, x, y):
            """What the reader is told changed. Default: the changed cells. With reader_objects: the input objects that hold a changed cell
            (4-connected cells of one colour other than the background), so the reader sees where the change happened but not what it
            was; a move, a flip and a recolour of the same object look alike."""
            ch = (x != y)
            if not reader_objects:
                return ch.long()
            fg = x != background(x.flatten(0, -3) if x.dim() > 3 else x).view(*x.shape[:-2], 1, 1)
            flag = (ch & fg).float()
            for _ in range(12):                                                   # objects here span at most 3x3 cells
                nb = flag.clone()
                nb[..., 1:, :] = torch.maximum(nb[..., 1:, :], flag[..., :-1, :] * (x[..., 1:, :] == x[..., :-1, :]))
                nb[..., :-1, :] = torch.maximum(nb[..., :-1, :], flag[..., 1:, :] * (x[..., :-1, :] == x[..., 1:, :]))
                nb[..., :, 1:] = torch.maximum(nb[..., :, 1:], flag[..., :, :-1] * (x[..., :, 1:] == x[..., :, :-1]))
                nb[..., :, :-1] = torch.maximum(nb[..., :, :-1], flag[..., :, 1:] * (x[..., :, :-1] == x[..., :, 1:]))
                flag = nb * fg
            return flag.long()

        def leave_one_out(self, x, y):
            """(B,P,S,S) pairs -> (B,P,zdim): for each pair, z read from the other pairs."""
            b, n = x.shape[:2]
            e = self.reader(x.flatten(0, 1), self.changed(x, y).flatten(0, 1)).view(b, n, -1)
            if self.across is None:
                return self.pool((e.sum(1, keepdim=True) - e) / (n - 1))
            out = []
            for j in range(n):                                                    # pair j's z from the others, which attend to each other
                keep = [i for i in range(n) if i != j]
                out.append(self.pool(self.across(e[:, keep]).mean(1)))
            return torch.stack(out, 1)

        def read(self, x, y):
            """(B,K,S,S) demonstrations -> (B,zdim) from all of them."""
            b, n = x.shape[:2]
            e = self.reader(x.flatten(0, 1), self.changed(x, y).flatten(0, 1)).view(b, n, -1)
            return self.pool(e.mean(1) if self.across is None else self.across(e).mean(1))

    return ReadModel()


def train_read(args) -> None:
    import torch
    torch.manual_seed(args.seed); rng = np.random.default_rng(args.seed)
    device = torch.device("cuda")
    with np.load(args.data) as f:
        x, y, held, true_mask = f["x"], f["y"], f["held"], f["mask"]
    train_rows = np.flatnonzero(held == 0)
    touched = None
    if args.changed_objects:
        # observed target for the selector, from the pair itself: the input's objects (4-connected cells of one colour other than the
        # background) that hold at least one changed cell. No rule and no true mask is used.
        from scipy import ndimage
        touched = np.zeros(x.shape, dtype=np.uint8)
        for e in range(len(x)):
            for k in range(x.shape[1]):
                g, ch = x[e, k], x[e, k] != y[e, k]
                bgc = np.bincount(g.flatten(), minlength=10).argmax()
                for c in np.unique(g):
                    if c == bgc:
                        continue
                    lab, n = ndimage.label(g == c)
                    for i in range(1, n + 1):
                        if ch[lab == i].any():
                            touched[e, k][lab == i] = 1
        print(json.dumps({"observed target equals the chosen objects (diagnosis)": round(float((touched == true_mask).reshape(len(x) * x.shape[1], -1).all(1).mean()), 3)}), flush=True)
    model = build_read_model(args.kt, args.d, args.layers_prog, args.sel_layers, args.layers, rich=args.rich, reader_objects=args.reader_objects, coords=args.coords).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 500) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / args.steps))))
    use_t = np.ones(args.kt)
    args.out.mkdir(parents=True, exist_ok=True)
    log = open(args.out / "train.jsonl", "w")
    t0 = time.time()
    for step in range(args.steps):
        rows = rng.choice(train_rows, size=args.batch)
        xb = torch.as_tensor(x[rows], device=device).long(); yb = torch.as_tensor(y[rows], device=device).long()   # (B,5,S,S)
        b, n = xb.shape[:2]
        xf, yf = xb.flatten(0, 1), yb.flatten(0, 1)
        bg = background(xf)
        price = args.price * max(0.0, 1 - step / args.price_until)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z = model.leave_one_out(xb, yb).flatten(0, 1).float()
            soft = torch.sigmoid(model.selector(xf, z).float())
        m = ((soft > 0.5).float() + soft - soft.detach()) if step >= args.hard_from else soft
        if args.executor_true_mask:                                                        # diagnosis: the executor gets the chosen objects, codes still by hard EM
            m = torch.as_tensor(true_mask[rows], device=device).float().flatten(0, 1)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):              # E step: the code that explains all pairs of the episode
            md = m.detach()
            ex = xf.repeat_interleave(args.kt, 0); em = md.repeat_interleave(args.kt, 0); ebg = bg.repeat_interleave(args.kt, 0)
            et = torch.arange(args.kt, device=device).repeat(len(xf))
            cost = torch.cat([nll(recompose(model.executor(ex[a:a + args.rows], ebg[a:a + args.rows], em[a:a + args.rows], et[a:a + args.rows]),
                                            em[a:a + args.rows], ex[a:a + args.rows], ebg[a:a + args.rows]), yf.repeat_interleave(args.kt, 0)[a:a + args.rows])
                              for a in range(0, len(ex), args.rows)]).view(b, n, args.kt).sum(1)
            cost = cost + price * torch.as_tensor(use_t / use_t.sum(), device=device) * 100
            t_star = cost.argmin(1)
        for v in t_star.tolist():
            use_t[v] += 1
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logp = recompose(model.executor(xf, bg, m, t_star.repeat_interleave(n)), m, xf, bg)
            loss_rec = nll(logp, yf).mean() / (S * S)
            loss = loss_rec + args.m_size * soft.mean()
            if touched is not None:
                want = torch.as_tensor(touched[rows], device=device).float().flatten(0, 1)
                sc = soft.clamp(1e-6, 1 - 1e-6)                                                # cross-entropy written out: the fused one refuses autocast
                loss = loss + args.changed_objects * -(args.pos_weight * want * sc.log() + (1 - want) * (1 - sc).log()).mean()
            if args.agree != "none":                                                           # the two halves of the demonstrations should read alike
                za = model.read(xb[:, :2], yb[:, :2]).float(); zb_ = model.read(xb[:, 2:4], yb[:, 2:4]).float()
                agree_loss = agreement(za, zb_, args.agree, args.agree_tau)
                loss = loss + args.agree_weight * agree_loss
            if args.cover:                                                                     # observed help: cover the input cells that changed
                want = ((xf != yf) & (xf != bg[:, None, None])).float()
                loss = loss + args.cover * -(want * torch.log(soft.clamp(min=1e-6))).sum() / want.sum().clamp(min=1)
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
        if (step + 1) % args.log_every == 0:
            with torch.no_grad():
                right = (logp.argmax(-1) == yf).flatten(1).all(1).float().mean().item()
                tm = torch.as_tensor(true_mask[rows], device=device).float().flatten(0, 1)
                mask_exact = ((soft > 0.5).float() == tm).flatten(1).all(1).float().mean().item()      # diagnosis only, never trained on
            rec = {"step": step + 1, "loss": round(loss_rec.item(), 4), "pairs exact": round(right, 3), "selected share": round(soft.mean().item(), 3),
                   "agreement loss": round(agree_loss.item(), 4) if args.agree != "none" else None, "mask equals the chosen objects (diagnosis)": round(mask_exact, 3), "transformation codes used": int((use_t > 1 + 0.002 * use_t.sum()).sum()),
                   "seconds": round(time.time() - t0)}
            log.write(json.dumps(rec) + "\n"); log.flush(); print(json.dumps(rec), flush=True)
            use_t *= 0.9
    torch.save({"state": model.state_dict(), "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}}, args.out / "model.pt")


def eval_read(args) -> None:
    import torch
    device = torch.device("cuda")
    saved = torch.load(args.run / "model.pt", map_location=device)
    a = saved["args"]
    model = build_read_model(a["kt"], a["d"], a["layers_prog"], a["sel_layers"], a["layers"], rich=a.get("rich", False), reader_objects=a.get("reader_objects", False), coords=a.get("coords", False)).to(device)
    model.load_state_dict(saved["state"]); model.eval()
    with np.load(a["data"]) as f:
        x, y, held, sel, chg, true_mask = f["x"], f["y"], f["held"], f["select"], f["change"], f["mask"]
    rng = np.random.default_rng(1)
    rows = np.concatenate([rng.choice(np.flatnonzero(held == 1), size=min(args.episodes, int((held == 1).sum())), replace=False),
                           rng.choice(np.flatnonzero(held == 0), size=args.episodes, replace=False)])
    kt, out = a["kt"], []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for i in rows:
            xs = torch.as_tensor(x[i], device=device).long(); ys = torch.as_tensor(y[i], device=device).long()
            z = model.read(xs[None, :4], ys[None, :4]).float().expand(5, -1)                      # read from the 4 demonstrations only
            m = (torch.sigmoid(model.selector(xs, z).float()) > 0.5).float()
            if args.true_mask:                                                                 # diagnosis: the chosen objects given, only the code is searched
                m = torch.as_tensor(true_mask[i], device=device).float()
            bg = background(xs)
            pred = recompose(model.executor(xs.repeat_interleave(kt, 0), bg.repeat_interleave(kt, 0), m.repeat_interleave(kt, 0), torch.arange(kt, device=device).repeat(5)),
                             m.repeat_interleave(kt, 0), xs.repeat_interleave(kt, 0), bg.repeat_interleave(kt, 0)).argmax(-1).view(5, kt, S, S)
            fits = (pred[:4] == ys[:4, None]).flatten(2).all(2).all(0)                         # (kt,)
            ok = torch.nonzero(fits).flatten().tolist()
            t_ = ok[0] if ok else None
            right = bool(t_ is not None and (pred[4, t_] == ys[4]).all())
            mask_ok = bool((m[4] == torch.as_tensor(true_mask[i, 4], device=device).float()).all())
            out.append({"held": int(held[i]), "select": int(sel[i]), "change": int(chg[i]), "explained": bool(ok), "right": right, "t": t_, "query mask right": mask_ok})
    res = {}
    for h, name in ((1, "held-out pairs"), (0, "training pairs")):
        r = [o for o in out if o["held"] == h]
        res[name] = {"episodes": len(r), "demonstrations explained": round(np.mean([o["explained"] for o in r]), 3), "query right": round(np.mean([o["right"] for o in r]), 3),
                     "query mask equals the chosen objects": round(np.mean([o["query mask right"] for o in r]), 3)}
        res[f"query right by selection rule, {name}"] = {SELECT[k]: round(np.mean([o["right"] for o in r if o["select"] == k]), 3) for k in range(len(SELECT)) if any(o["select"] == k for o in r)}
        res[f"query mask right by selection rule, {name}"] = {SELECT[k]: round(np.mean([o["query mask right"] for o in r if o["select"] == k]), 3) for k in range(len(SELECT)) if any(o["select"] == k for o in r)}
        res[f"query right by transformation rule, {name}"] = {CHANGE[k]: round(np.mean([o["right"] for o in r if o["change"] == k]), 3) for k in range(len(CHANGE)) if any(o["change"] == k for o in r)}
    by_t = defaultdict(Counter)
    for o in out:
        if o["held"] == 0 and o["t"] is not None:
            by_t[CHANGE[o["change"]]][o["t"]] += 1
    res["transformation code purity, training pairs"] = {k: round(v.most_common(1)[0][1] / sum(v.values()), 3) for k, v in by_t.items()}
    res["transformation codes, training pairs"] = {k: dict(v.most_common(3)) for k, v in by_t.items()}
    # the other direction: for each code, the share of its episodes that come from its majority transformation, P(rule | code). The
    # number above is the share of a rule's episodes on its top code, which falls when a rule is split over codes; this one falls only
    # when a code mixes rules
    by_code = defaultdict(Counter)
    for rule, codes in by_t.items():
        for c, n in codes.items():
            by_code[c][rule] += n
    tot = sum(sum(v.values()) for v in by_code.values())
    res["P(rule | code), training pairs"] = {"episode-weighted": round(sum(v.most_common(1)[0][1] for v in by_code.values()) / max(1, tot), 3),
                                              "lowest code": round(min(v.most_common(1)[0][1] / sum(v.values()) for v in by_code.values()), 3) if by_code else None,
                                              "codes": len(by_code)}
    major = {k: v.most_common(1)[0][0] for k, v in by_t.items()}
    hr = [o for o in out if o["held"] == 1]
    res["held-out right with the training code of its transformation"] = round(np.mean([o["right"] and o["t"] == major.get(CHANGE[o["change"]]) for o in hr]), 3) if hr else None
    res["held-out by pair"] = {f"{SELECT[s_]}+{CHANGE[t_]}": round(np.mean([o["right"] for o in hr if (o["select"], o["change"]) == (s_, t_)]), 3) for s_, t_ in HELD}
    print(json.dumps(res, indent=1), flush=True)
    (args.run / ("eval_truemask.json" if args.true_mask else "eval.json")).write_text(json.dumps(res, indent=1))


def probe_read(args) -> None:
    """Which part holds the selection back: a linear classifier reads the selection rule from z alone. z is read from the 4
    demonstrations of an episode, as at test. Trained on episodes of the training pairs, measured on other training-pair episodes and
    on the held-out pairs. If the rule is linearly in z, the reader did its part and the selector does not use z; if not, the reader."""
    import torch
    device = torch.device("cuda")
    saved = torch.load(args.run / "model.pt", map_location=device)
    a = saved["args"]
    model = build_read_model(a["kt"], a["d"], a["layers_prog"], a["sel_layers"], a["layers"], rich=a.get("rich", False), reader_objects=a.get("reader_objects", False), coords=a.get("coords", False)).to(device)
    model.load_state_dict(saved["state"]); model.eval()
    with np.load(a["data"]) as f:
        x, y, held, sel = f["x"], f["y"], f["held"], f["select"]
    rng = np.random.default_rng(2)
    tr = rng.permutation(np.flatnonzero(held == 0))
    fit, test_tr, test_held = tr[:6000], tr[6000:8000], np.flatnonzero(held == 1)
    def zs(rows):
        out = []
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for k in range(0, len(rows), 256):
                r = rows[k:k + 256]
                out.append(model.read(torch.as_tensor(x[r, :4], device=device).long(), torch.as_tensor(y[r, :4], device=device).long()).float())
        return torch.cat(out)
    zf, zt, zh = zs(fit), zs(test_tr), zs(test_held)
    mu, sd = zf.mean(0), zf.std(0) + 1e-6
    lin = torch.nn.Linear(zf.shape[1], len(SELECT)).to(device)
    opt = torch.optim.Adam(lin.parameters(), lr=1e-2)
    lab = torch.as_tensor(sel[fit], device=device).long()
    for _ in range(2000):
        loss = torch.nn.functional.cross_entropy(lin((zf - mu) / sd), lab)
        opt.zero_grad(); loss.backward(); opt.step()
    res = {}
    for name, z_, rows in (("fit", zf, fit), ("other training-pair episodes", zt, test_tr), ("held-out pairs", zh, test_held)):
        with torch.no_grad():
            pred = lin((z_ - mu) / sd).argmax(-1).cpu().numpy()
        res[name] = {"all": round(float((pred == sel[rows]).mean()), 3),
                     **{SELECT[k]: round(float((pred[sel[rows] == k] == k).mean()), 3) for k in range(len(SELECT)) if (sel[rows] == k).any()}}
    print(json.dumps(res, indent=1), flush=True)
    (args.run / "probe.json").write_text(json.dumps(res, indent=1))


def reader_oracle(args) -> None:
    """Can the reader hold the selection rule at all? The reader and its pooling are trained alone, with the rule's name as the answer
    (a linear head on z, cross-entropy), on 4 demonstrations of training-pair episodes; measured on held-out pairs. High: the reader can
    carry the rule and hard EM did not make it; low: the reader cannot."""
    import torch
    torch.manual_seed(0); rng = np.random.default_rng(0)
    device = torch.device("cuda")
    with np.load(args.data) as f:
        x, y, held, sel = f["x"], f["y"], f["held"], f["select"]
    model = build_read_model(8, 128, args.layers_prog, 4, 4, rich=args.rich).to(device)
    head = torch.nn.Linear(32, len(SELECT)).to(device)
    params = list(model.reader.parameters()) + list(model.pool.parameters()) + list(head.parameters()) + (list(model.across.parameters()) if model.across is not None else [])
    opt = torch.optim.AdamW(params, lr=3e-4, weight_decay=0.01)
    tr, te = np.flatnonzero(held == 0), np.flatnonzero(held == 1)
    for step in range(args.steps):
        r = rng.choice(tr, size=64)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z = model.read(torch.as_tensor(x[r, :4], device=device).long(), torch.as_tensor(y[r, :4], device=device).long()).float()
            loss = torch.nn.functional.cross_entropy(head(z), torch.as_tensor(sel[r], device=device).long())
        opt.zero_grad(); loss.backward(); opt.step()
        if (step + 1) % 1000 == 0:
            print(json.dumps({"step": step + 1, "loss": round(loss.item(), 4)}), flush=True)
    res = {}
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for name, rows in (("other training-pair episodes", rng.choice(tr, size=2000, replace=False)), ("held-out pairs", te)):
            pred = np.concatenate([head(model.read(torch.as_tensor(x[rows[k:k + 256], :4], device=device).long(), torch.as_tensor(y[rows[k:k + 256], :4], device=device).long()).float()).argmax(-1).cpu().numpy()
                                   for k in range(0, len(rows), 256)])
            res[name] = {"all": round(float((pred == sel[rows]).mean()), 3), **{SELECT[k]: round(float((pred[sel[rows] == k] == k).mean()), 3) for k in range(len(SELECT)) if (sel[rows] == k).any()}}
    print(json.dumps(res, indent=1), flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "reader_oracle.json").write_text(json.dumps(res, indent=1))


def oracle(args) -> None:
    """Each part alone with the answer given: the selector learns the chosen cells from the grid and the selection rule's index; the
    executor learns the output from the grid, the true mask and the transformation rule's index. Accuracy per rule on the held-out pairs'
    grids. Tells whether a part can represent the rules at all, apart from how the E step assigns codes."""
    import torch
    torch.manual_seed(0); rng = np.random.default_rng(0)
    device = torch.device("cuda")
    with np.load(args.data) as f:
        x, y, mask, held, sel, chg = f["x"], f["y"], f["mask"], f["held"], f["select"], f["change"]
    model = build_model(len(SELECT), len(CHANGE), args.d_sel, args.d_exe, args.layers, args.sel_layers).to(device)
    tr, te = np.flatnonzero(held == 0), np.flatnonzero(held == 1)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
    t0 = time.time()
    for step in range(args.steps):
        rows = rng.choice(tr, size=64); k = rng.integers(0, 5, size=64)
        xb = torch.as_tensor(x[rows, k], device=device).long(); yb = torch.as_tensor(y[rows, k], device=device).long()
        mb = torch.as_tensor(mask[rows, k], device=device).float()
        s_ = torch.as_tensor(sel[rows], device=device).long(); t_ = torch.as_tensor(chg[rows], device=device).long()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            ls = torch.nn.functional.binary_cross_entropy_with_logits(model.selector(xb, s_).float(), mb)
            bg = background(xb)
            le = nll(recompose(model.executor(xb, bg, mb, t_), mb, xb, bg), yb).mean() / (S * S)
        opt.zero_grad(set_to_none=True); (ls + le).backward(); opt.step()
        if (step + 1) % 1000 == 0:
            print(json.dumps({"step": step + 1, "selector loss": round(ls.item(), 4), "executor loss": round(le.item(), 4), "seconds": round(time.time() - t0)}), flush=True)
    res = {"selector, mask exact, by selection rule": {}, "executor with the true mask, output exact, by transformation rule": {}}
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        xs = torch.as_tensor(x[te].reshape(-1, S, S), device=device).long(); ys = torch.as_tensor(y[te].reshape(-1, S, S), device=device).long()
        ms = torch.as_tensor(mask[te].reshape(-1, S, S), device=device).float()
        ss = torch.as_tensor(np.repeat(sel[te], 5), device=device).long(); ts = torch.as_tensor(np.repeat(chg[te], 5), device=device).long()
        mp = (torch.sigmoid(model.selector(xs, ss).float()) > 0.5).float()
        sel_ok = (mp == ms).flatten(1).all(1).cpu().numpy()
        out = recompose(model.executor(xs, background(xs), ms, ts), ms, xs, background(xs)).argmax(-1)
        exe_ok = (out == ys).flatten(1).all(1).cpu().numpy()
    sr, tr_ = np.repeat(sel[te], 5), np.repeat(chg[te], 5)
    for k, n in enumerate(SELECT):
        res["selector, mask exact, by selection rule"][n] = round(float(sel_ok[sr == k].mean()), 3) if (sr == k).any() else None
    for k, n in enumerate(CHANGE):
        res["executor with the true mask, output exact, by transformation rule"][n] = round(float(exe_ok[tr_ == k].mean()), 3) if (tr_ == k).any() else None
    print(json.dumps(res, indent=1), flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "oracle.json").write_text(json.dumps(res, indent=1))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("data")
    d.add_argument("--episodes", type=int, default=2000, help="per training pair")
    d.add_argument("--held-episodes", type=int, default=300, help="per held-out pair")
    d.add_argument("--workers", type=int, default=48)
    d.add_argument("--seed", type=int, default=0)
    d.add_argument("--out", type=Path, required=True)
    t = sub.add_parser("train")
    t.add_argument("--data", type=Path, required=True)
    t.add_argument("--ks", type=int, default=16)
    t.add_argument("--kt", type=int, default=32)
    t.add_argument("--keep", type=int, default=4)
    t.add_argument("--d-sel", type=int, default=64)
    t.add_argument("--d-exe", type=int, default=128)
    t.add_argument("--layers", type=int, default=4)
    t.add_argument("--sel-layers", type=int, default=2)
    t.add_argument("--group", type=int, default=2, help="pairs of one task in a group; one (s, t) must explain all of them")
    t.add_argument("--batch", type=int, default=32)
    t.add_argument("--rows", type=int, default=8192)
    t.add_argument("--steps", type=int, default=20000)
    t.add_argument("--lr", type=float, default=3e-4)
    t.add_argument("--size-cost", type=float, default=0.5, help="stage 1: mask score is coverage of changed cells less this times the selected share")
    t.add_argument("--e-size", type=float, default=0.05, help="E step: cost per selected cell (in nats)")
    t.add_argument("--m-size", type=float, default=0.02, help="M step: cost on the selected share")
    t.add_argument("--price", type=float, default=1.0)
    t.add_argument("--price-until", type=int, default=4000)
    t.add_argument("--explore", type=float, default=0.5)
    t.add_argument("--explore-until", type=int, default=3000)
    t.add_argument("--hard-from", type=int, default=2000)
    t.add_argument("--log-every", type=int, default=100)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--out", type=Path, required=True)
    e = sub.add_parser("eval")
    e.add_argument("--run", type=Path, required=True)
    e.add_argument("--episodes", type=int, default=400)
    o = sub.add_parser("oracle")
    o.add_argument("--data", type=Path, required=True)
    o.add_argument("--d-sel", type=int, default=64)
    o.add_argument("--d-exe", type=int, default=128)
    o.add_argument("--layers", type=int, default=4)
    o.add_argument("--sel-layers", type=int, default=2)
    o.add_argument("--steps", type=int, default=8000)
    o.add_argument("--out", type=Path, required=True)
    r = sub.add_parser("train-read", help="the selection read from the demonstrations (build_read_model)")
    r.add_argument("--data", type=Path, required=True)
    r.add_argument("--kt", type=int, default=32)
    r.add_argument("--d", type=int, default=128)
    r.add_argument("--layers-prog", type=int, default=2)
    r.add_argument("--sel-layers", type=int, default=4)
    r.add_argument("--layers", type=int, default=4)
    r.add_argument("--batch", type=int, default=32)
    r.add_argument("--rows", type=int, default=8192)
    r.add_argument("--steps", type=int, default=20000)
    r.add_argument("--lr", type=float, default=3e-4)
    r.add_argument("--m-size", type=float, default=0.02)
    r.add_argument("--changed-objects", type=float, default=0.0, help="weight of an observed selector target: the input objects that hold a changed cell")
    r.add_argument("--reader-objects", action="store_true", help="the reader sees the input objects holding a changed cell instead of the changed cells")
    r.add_argument("--coords", action="store_true", help="reader and selector get row, column and normalised-coordinate embeddings instead of free cell vectors")
    r.add_argument("--pos-weight", type=float, default=1.0, help="weight of the object cells in the observed selector target's cross-entropy")
    r.add_argument("--agree", choices=["none", "infonce", "vicreg"], default="none", help="label-free agreement of z read from demonstrations 0-1 and 2-3")
    r.add_argument("--agree-weight", type=float, default=0.2)
    r.add_argument("--agree-tau", type=float, default=0.25)
    r.add_argument("--executor-true-mask", action="store_true", help="diagnosis: the executor is trained on the chosen objects; the transformation code is still chosen by hard EM")
    r.add_argument("--rich", action="store_true", help="reader pools changed-cell, object-cell and all-cell means, and the pairs attend to each other")
    r.add_argument("--cover", type=float, default=0.0, help="weight of the observed help: cover the input cells that changed")
    r.add_argument("--price", type=float, default=1.0)
    r.add_argument("--price-until", type=int, default=4000)
    r.add_argument("--hard-from", type=int, default=1000)
    r.add_argument("--log-every", type=int, default=100)
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--out", type=Path, required=True)
    pr = sub.add_parser("probe-read", help="a linear classifier reads the selection rule from z")
    pr.add_argument("--run", type=Path, required=True)
    ro = sub.add_parser("reader-oracle", help="the reader trained alone with the rule's name as the answer")
    ro.add_argument("--data", type=Path, default=Path("data/carc/where_what_m.npz"))
    ro.add_argument("--layers-prog", type=int, default=4)
    ro.add_argument("--rich", action="store_true")
    ro.add_argument("--steps", type=int, default=6000)
    ro.add_argument("--out", type=Path, required=True)
    to = sub.add_parser("train-obs", help="selection and transformation codebooks by hard EM; selection codes chosen by the observed target")
    to.add_argument("--data", type=Path, required=True)
    to.add_argument("--ks", type=int, default=16)
    to.add_argument("--kt", type=int, default=32)
    to.add_argument("--d-sel", type=int, default=128)
    to.add_argument("--d-exe", type=int, default=128)
    to.add_argument("--layers", type=int, default=4)
    to.add_argument("--sel-layers", type=int, default=4)
    to.add_argument("--coords", action="store_true")
    to.add_argument("--batch", type=int, default=32)
    to.add_argument("--rows", type=int, default=8192)
    to.add_argument("--steps", type=int, default=20000)
    to.add_argument("--lr", type=float, default=3e-4)
    to.add_argument("--changed-objects", type=float, default=1.0, help="weight of the observed-target cross-entropy in the M step")
    to.add_argument("--pos-weight", type=float, default=8.0)
    to.add_argument("--m-size", type=float, default=0.4)
    to.add_argument("--price", type=float, default=1.0)
    to.add_argument("--price-until", type=int, default=4000)
    to.add_argument("--price-scale-s", type=float, default=10.0, help="usage price on selection codes, in units of the summed observed-target loss")
    to.add_argument("--hard-from", type=int, default=3000)
    to.add_argument("--log-every", type=int, default=100)
    to.add_argument("--seed", type=int, default=0)
    to.add_argument("--out", type=Path, required=True)
    eo = sub.add_parser("eval-obs")
    eo.add_argument("--run", type=Path, required=True)
    eo.add_argument("--episodes", type=int, default=400)
    eo.add_argument("--true-mask", action="store_true")
    er = sub.add_parser("eval-read")
    er.add_argument("--run", type=Path, required=True)
    er.add_argument("--episodes", type=int, default=400)
    er.add_argument("--true-mask", action="store_true", help="diagnosis: give the executor the chosen objects instead of the selector's mask")
    args = p.parse_args()
    {"data": data, "train": train, "eval": evaluate, "oracle": oracle, "train-read": train_read, "eval-read": eval_read, "probe-read": probe_read, "reader-oracle": reader_oracle, "train-obs": train_obs, "eval-obs": eval_obs}[args.cmd](args)


if __name__ == "__main__":
    main()
