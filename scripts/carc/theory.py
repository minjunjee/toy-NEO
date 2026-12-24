"""Shared pieces of the Compositional-ARC evaluation: codes that explain an episode's study pairs, theories over them, and
which of a theory's codes each study pair shows.

A theory is a sequence of up to three different codes of an episode's pool. It explains a study pair when one of its codes, or
two of them in the theory's order, reproduce the pair exactly. `member` reads off, for a theory and a study pair, which codes
the pair shows: 1 when every way the theory explains the pair uses the code, 0 when none does, 2 when some do and some do not
(a transformation that leaves the pair's object as it is cannot be told from one that was not applied), -1 for a pair the theory
does not explain.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from evals.arc import autocast  # noqa: E402


@torch.no_grad()
def run(model, grid, context, code, piece: int = 16384):
    out = []
    for s in range(0, len(grid), piece):
        with autocast(grid.device):
            out.append(model.run_code(model.encoder(grid[s: s + piece]), context[s: s + piece], code[s: s + piece]).argmax(dim=-1))
    return torch.cat(out) if out else grid[:0]


@torch.no_grad()
def explain(model, sl, st, sc, pool: int, merge: bool):
    """Study layers, targets, contexts (E,n,S,S) -> the episode's codes (E,p), which of them are live (E,p), which study pairs
    each reproduces alone (E,n,p) and which each ordered pair of them reproduces (E,n,p,p)."""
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
    return codes, live, one, two


def theories(one, two, live, keep: int, counted=None):
    """Per episode the theories (tuples of pool positions) that explain the most study pairs, the shortest of those, at most
    `keep`; and how many pairs they explain. `counted` (E,n) leaves study pairs out of the count."""
    e, n, p = one.shape
    device = one.device
    w = torch.ones(e, n, dtype=torch.bool, device=device) if counted is None else counted
    eye = torch.eye(p, dtype=torch.bool, device=device)
    s1 = (one & w[:, :, None]).sum(dim=1).masked_fill(~live, -1)
    s2 = ((one[:, :, :, None] | one[:, :, None, :] | two) & w[:, :, None, None]).sum(dim=1).masked_fill(~(live[:, :, None] & live[:, None, :]) | eye, -1)
    three = (one[:, :, :, None, None] | one[:, :, None, :, None] | one[:, :, None, None, :] | two[:, :, :, :, None] | two[:, :, :, None, :] | two[:, :, None, :, :])
    same = eye[:, :, None] | eye[:, None, :] | eye[None, :, :]
    s3 = (three & w[:, :, None, None, None]).sum(dim=1).masked_fill(~(live[:, :, None, None] & live[:, None, :, None] & live[:, None, None, :]) | same, -1)
    best = torch.maximum(torch.maximum(s1.flatten(1).max(dim=1).values, s2.flatten(1).max(dim=1).values), s3.flatten(1).max(dim=1).values)
    chosen = []
    for i in range(e):
        found = []
        if best[i] > 0:
            for score in (s1[i], s2[i], s3[i]):
                hits = torch.nonzero(score == best[i])
                if len(hits):
                    found = [tuple(h) for h in hits[:keep].tolist()]
                    break
        chosen.append(found)
    return chosen, best.clamp(min=0)


def member(one: np.ndarray, two: np.ndarray, theory: tuple) -> np.ndarray:
    """one (n,p), two (n,p,p) of an episode, a theory of pool positions -> (n,3) which codes each study pair shows (see the module's text);
    slots past the theory's length hold 0."""
    n, length = one.shape[0], len(theory)
    out = np.zeros((n, 3), dtype=np.int8)
    for i in range(n):
        ways = [(j,) for j in range(length) if one[i, theory[j]]] + [(j, k) for j in range(length) for k in range(j + 1, length) if two[i, theory[j], theory[k]]]
        if not ways:
            out[i] = -1
            continue
        for j in range(length):
            inside = [j in way for way in ways]
            out[i, j] = 1 if all(inside) else 2 if any(inside) else 0
    return out


def own_frame(grid: torch.Tensor) -> torch.Tensor:
    """(N,S,S) grids of one object each -> the object moved to the top-left corner."""
    n, size = grid.shape[0], grid.shape[-1]
    on = grid != 0
    top = on.any(dim=2).int().argmax(dim=1)
    left = on.any(dim=1).int().argmax(dim=1)
    steps = torch.arange(size, device=grid.device)
    rows = (steps[None, :] + top[:, None]) % size
    cols = (steps[None, :] + left[:, None]) % size
    return grid.gather(1, rows[:, :, None].expand(-1, -1, size)).gather(2, cols[:, None, :].expand(-1, size, -1))


def cut(args):
    """One episode's grids as the model sees them: study layers, targets, objects that stay; query layers and objects that stay."""
    sys.path.insert(0, str(REPO / "scripts" / "carc"))
    from prepare_carc import attend, stays
    sx, sy, qx, whole = args
    if whole:                                       # nothing cut out: whole grids in, whole grids out
        return sx, sy, np.zeros_like(sx), qx, np.zeros_like(qx)
    known = stays(list(zip(sx, sy)))
    layers, targets, beside, picked, rest = [], [], [], [], []
    for x, y in zip(sx, sy):
        layer, other, _ = attend(x, y, known)
        layers.append(layer); targets.append(np.where(other != 0, 0, y)); beside.append(other)
    for x in qx:
        layer, other, _ = attend(x, None, known)
        picked.append(layer); rest.append(other)
    return np.stack(layers), np.stack(targets), np.stack(beside), np.stack(picked), np.stack(rest)
