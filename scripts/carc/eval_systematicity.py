#!/usr/bin/env python3
"""The systematicity task of Compositional-ARC answered with the weights frozen and no gradient step, by a hard EM step model.

An episode gives 12 study pairs and asks for the outputs of 10 query inputs. Of every pair only the attended object passes
through the model (scripts/carc/prepare_carc.py: the object that changed; for a query, the object the episode has not shown to
stay); the objects that stay are laid back over the answer. Then, per episode:

  1. every code of the codebook is run on every study pair; a code that reproduces a pair exactly explains it;
  2. the `--pool` codes that explain the most study pairs are the episode's codes, and every ordered pair of them is run on every
     study pair as well. With `--merge`, codes that make the same grids from every study input of the episode count as one code,
     so that several codes of one transformation do not fill the pool;
  3. a theory is a sequence of up to three different codes of the pool. It explains a study pair when one of its codes, or two
     of them in the theory's order, reproduce the pair. The theories that explain the most study pairs are kept, the shortest
     of those;
  4. each kept theory (at most `--keep`) is run in full on the query's attended object, and the answers vote.

Step 4 applies the whole theory to the query: that every rule of the episode applies to the query's object is how this
benchmark's queries are built, and is not inferred here. Nothing uses which study pair shows which transformation.

Reported: queries answered exactly, per query and for the first query of every episode (the paper scores language models on
one query an episode); the same by the kinds of the three transformations; how many study pairs the chosen theory explains;
and, from the true transformations (never used above), how pure the codes are on the pairs that show one transformation.

    python scripts/carc/eval_systematicity.py --run runs/carc10_neo_em_s0 --file data/carc/carc1860_test_episodes.npz
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts" / "arc"))
sys.path.insert(0, str(REPO / "scripts" / "carc"))
from evals.arc import autocast  # noqa: E402
from evaluate import load_run  # noqa: E402
from prepare_carc import attend, stays  # noqa: E402


def cut(args):
    """One episode's grids as the model sees them."""
    sx, sy, qx = args
    known = stays(list(zip(sx, sy)))
    layers, targets, picked, rest = [], [], [], []
    for x, y in zip(sx, sy):
        layer, other, _ = attend(x, y, known)
        layers.append(layer); targets.append(np.where(other != 0, 0, y))
    for x in qx:
        layer, other, _ = attend(x, None, known)
        picked.append(layer); rest.append(other)
    return np.stack(layers), np.stack(targets), np.stack(picked), np.stack(rest)


@torch.no_grad()
def run(model, grid, context, code, piece: int = 16384):
    out = []
    for s in range(0, len(grid), piece):
        with autocast(grid.device):
            out.append(model.run_code(model.encoder(grid[s: s + piece]), context[s: s + piece], code[s: s + piece]).argmax(dim=-1))
    return torch.cat(out)


@torch.no_grad()
def answer(model, sl, st, sc, ql, qc, pool: int, keep: int, merge: bool = False):
    """Study layers, targets, contexts (E,12,S,S); query layers and contexts (E,10,S,S) -> answers for the attended object
    (E,10,S,S), per episode the study pairs the theory explains and its length, and the code that explains each study pair alone."""
    e, n, size = sl.shape[0], sl.shape[1], sl.shape[-1]
    k, device = model.size, sl.device
    p = min(pool, k)
    first = run(model, sl[:, :, None].expand(-1, -1, k, -1, -1).reshape(-1, size, size), sc[:, :, None].expand(-1, -1, k, -1, -1).reshape(-1, size, size),
                torch.arange(k, device=device).repeat(e * n)).view(e, n, k, size, size)
    alone = (first == st[:, :, None]).flatten(3).all(dim=3)                                   # (E,n,K)
    count = alone.sum(dim=1)                                                                  # (E,K)
    if merge:                                                                                 # codes that make the same grids from every study input are one code here
        weight = torch.randn(n * size * size, device=device, dtype=torch.float64)
        mark = torch.round((first.permute(0, 2, 1, 3, 4).reshape(e, k, -1).double() * weight).sum(dim=2) * 1e6)
        twin = (mark[:, :, None] == mark[:, None, :]) & torch.tril(torch.ones(k, k, dtype=torch.bool, device=device), diagonal=-1)
        count = count.masked_fill(twin.any(dim=2), 0)
    top = count.topk(p, dim=1)
    codes, live = top.indices, top.values > 0                                                 # (E,p)
    kept = first.gather(2, codes[:, None, :, None, None].expand(-1, n, -1, size, size))       # (E,n,p,S,S)
    second = run(model, kept[:, :, :, None].expand(-1, -1, -1, p, -1, -1).reshape(-1, size, size),
                 sc[:, :, None, None].expand(-1, -1, p, p, -1, -1).reshape(-1, size, size),
                 codes[:, None, None, :].expand(-1, n, p, -1).reshape(-1)).view(e, n, p, p, size, size)
    one = alone.gather(2, codes[:, None, :].expand(-1, n, -1)) & live[:, None, :]             # (E,n,p)
    two = (second == st[:, :, None, None]).flatten(4).all(dim=4) & live[:, None, :, None] & live[:, None, None, :]
    eye = torch.eye(p, dtype=torch.bool, device=device)
    s1 = one.sum(dim=1).masked_fill(~live, -1)                                                # (E,p)
    s2 = (one[:, :, :, None] | one[:, :, None, :] | two).sum(dim=1).masked_fill(~(live[:, :, None] & live[:, None, :]) | eye, -1)
    three = (one[:, :, :, None, None] | one[:, :, None, :, None] | one[:, :, None, None, :] | two[:, :, :, :, None] | two[:, :, :, None, :] | two[:, :, None, :, :])
    same = eye[:, :, None] | eye[:, None, :] | eye[None, :, :]
    s3 = three.sum(dim=1).masked_fill(~(live[:, :, None, None] & live[:, None, :, None] & live[:, None, None, :]) | same, -1)
    best = torch.maximum(torch.maximum(s1.flatten(1).max(dim=1).values, s2.flatten(1).max(dim=1).values), s3.flatten(1).max(dim=1).values)
    rows_grid, rows_ctx, rows_code, owner, lengths = [], [], [], [], torch.zeros(e, dtype=torch.long)
    theories = []
    for i in range(e):
        chosen = []
        if best[i] > 0:
            for length, score in ((1, s1[i]), (2, s2[i]), (3, s3[i])):
                hits = torch.nonzero(score == best[i])
                if len(hits):
                    chosen = [codes[i][h].tolist() for h in hits[:keep]]
                    lengths[i] = length
                    break
        theories.append(chosen)
    width = max((len(t) for t in theories), default=0)
    out = ql.clone()
    if width:
        q = ql.shape[1]
        # every kept theory of every episode on its ten queries, step by step
        index = [(i, j) for i, t in enumerate(theories) for j in range(len(t))]
        ep = torch.tensor([i for i, _ in index], device=device)
        grid = ql[ep].reshape(-1, size, size)
        ctx = qc[ep].reshape(-1, size, size)
        longest = int(lengths.max())
        program = torch.tensor([theories[i][j] + [-1] * (longest - len(theories[i][j])) for i, j in index], device=device)   # (T,longest)
        for step in range(longest):
            code = program[:, step].repeat_interleave(q)
            on = code >= 0
            if on.any():
                grid = grid.clone()
                grid[on] = run(model, grid[on], ctx[on], code[on])
        made = grid.view(len(index), q, size, size).cpu().numpy()
        at = 0
        for i, t in enumerate(theories):
            if not t:
                continue
            block = made[at: at + len(t)]; at += len(t)
            for j in range(q):
                tally = Counter(block[c, j].tobytes() for c in range(len(t)))
                winner = tally.most_common(1)[0][0]
                out[i, j] = torch.from_numpy(np.frombuffer(winner, dtype=block.dtype).reshape(size, size).copy()).to(device)
    explained = best.clamp(min=0)
    single = torch.where(alone.any(dim=2), alone.float().argmax(dim=2), torch.full_like(alone[:, :, 0], -1, dtype=torch.long))
    return out, explained.cpu(), lengths, single.cpu(), [len(t) for t in theories]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--file", type=Path, required=True)
    parser.add_argument("--episodes", type=int)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--pool", type=int, default=6)
    parser.add_argument("--keep", type=int, default=6)
    parser.add_argument("--merge", action="store_true", help="codes that make the same grids from every study input of an episode count as one code of its pool")
    parser.add_argument("--processes", type=int, default=64)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    device = torch.device("cuda")
    model, config, step = load_run(args.run, device, args.checkpoint)
    with np.load(args.file) as f:
        sx, sy, qx, qy, true, names = (f[k][: args.episodes] if k != "names" else f[k] for k in ("study_x", "study_y", "query_x", "query_y", "transformations", "names"))
    with Pool(args.processes) as pool:
        parts = pool.map(cut, zip(sx, sy, qx), chunksize=32)
    t = lambda a: torch.from_numpy(np.ascontiguousarray(a)).long().to(device)  # noqa: E731
    right, explained, lengths, singles, ties = [], [], [], [], []
    for s in range(0, len(sx), args.batch):
        block = parts[s: s + args.batch]
        sl, st, ql, qr = (t(np.stack([b[i] for b in block])) for i in range(4))
        made, expl, length, single, tie = answer(model, sl, st, t(sx[s: s + args.batch]), ql, t(qx[s: s + args.batch]), args.pool, args.keep, args.merge)
        final = torch.where(qr != 0, qr, made)
        right.append((final == t(qy[s: s + args.batch])).flatten(2).all(dim=2).cpu())
        explained.append(expl); lengths.append(length); singles.append(single); ties += tie
    right, explained, lengths, singles = torch.cat(right).numpy(), torch.cat(explained).numpy(), torch.cat(lengths).numpy(), torch.cat(singles).numpy()
    kinds = [" + ".join(sorted(str(names[k]).split(":")[0] for k in row)) for row in true]
    by_kind = defaultdict(list)
    for kind, r in zip(kinds, right):
        by_kind[kind].append(r.mean())
    # codes against the true transformation on the six pairs that show one transformation (two per indicator, in the file's order)
    table = defaultdict(Counter)
    for row, code in zip(true, singles[:, :6]):
        for slot in range(6):
            if code[slot] >= 0:
                table[int(code[slot])][int(row[slot // 2])] += 1
    seen = sum(sum(c.values()) for c in table.values())
    out = {"run": args.run.name, "step": step, "file": args.file.name, "episodes": len(sx), "pool": args.pool, "keep": args.keep, "merge": args.merge,
           "queries right": float(right.mean()), "first query of an episode right": float(right[:, 0].mean()),
           "episodes with every query right": float(right.all(axis=1).mean()),
           "by the kinds of the three transformations": {k: float(np.mean(v)) for k, v in sorted(by_kind.items())},
           "study pairs the theory explains, mean of 12": float(explained.mean()), "episodes whose theory explains all 12": float((explained == 12).mean()),
           "length of the theory": {int(k): int(v) for k, v in sorted(Counter(lengths.tolist()).items())},
           "theories tied, mean": float(np.mean(ties)),
           "pairs of one transformation explained by one code": float((singles[:, :6] >= 0).mean()),
           "codes used on them": len(table), "purity of those codes": float(sum(max(c.values()) for c in table.values()) / max(1, seen))}
    print(json.dumps(out, indent=1))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({**out, "right": right.astype(int).tolist()}))


if __name__ == "__main__":
    main()
