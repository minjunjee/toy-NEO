#!/usr/bin/env python3
"""The floor and the ceiling of the depth test bed (data from scripts/carc/depth_tasks.py) for a frozen step model, no programmer.

Ceiling: every transformation is mapped to the code that reproduces it most often on fresh objects (one step, nothing of the
original input seen), and each task's true program is run with those codes; a task counts when all three study pairs come out
exactly, and its queries are scored the same way.

Floor: a beam over codes guided only by how many cells the current grids differ from the study outputs. At every depth each of
the `--beam` programs is extended by every code, run on the three study inputs at once (one expansion), and the `--beam` closest
are kept; the search stops at the first program that reproduces all three, or when `--budget` expansions are spent. Reported per
task length and budget: tasks solved on the study pairs, queries right with the program found.

    python scripts/carc/depth_search.py --run runs/carc10_hard_neo_em_k32_nc_s0 --tasks data/carc/depth_tasks.npz
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src")); sys.path.insert(0, str(REPO / "scripts" / "arc")); sys.path.insert(0, str(REPO / "scripts" / "carc"))
from evaluate import load_run  # noqa: E402
from theory import run  # noqa: E402
import depth_tasks as dt  # noqa: E402


@torch.no_grad()
def apply(model, grids: torch.Tensor, codes: torch.Tensor) -> torch.Tensor:
    return run(model, grids, torch.zeros_like(grids), codes)


def code_map(model, k: int, device, objects: int = 400, seed: int = 1) -> tuple[list[int], list[float]]:
    rng = np.random.default_rng(seed)
    best, rate = [], []
    for i in range(len(dt.TRANSFORMS)):
        xs, ys = [], []
        while len(xs) < objects:
            o = dt.random_object(rng)
            if o is None:
                continue
            s = dt.step(o, i)
            if s is not None:
                xs.append(dt.grid(o)); ys.append(dt.grid(s))
        x, y = torch.tensor(np.stack(xs), device=device).long(), torch.tensor(np.stack(ys), device=device).long()
        made = apply(model, x.repeat_interleave(k, 0), torch.arange(k, device=device).repeat(len(x))).view(len(x), k, 10, 10)
        hit = (made == y[:, None]).flatten(2).all(dim=2).float().mean(dim=0)
        best.append(int(hit.argmax())); rate.append(float(hit.max()))
    return best, rate


def beam_search(model, sx, sy, qx, k, width, budget, max_len, device):
    """sx, sy (3,S,S), qx (2,S,S) -> (solved, program, query grids, expansions)."""
    progs = [[]]; grids = sx[None]                                              # (W,3,S,S)
    spent = 0
    for depth in range(max_len):
        w = len(progs)
        if spent + w * k > budget:
            break
        cand = apply(model, grids.repeat_interleave(k, 0).flatten(0, 1), torch.arange(k, device=device).repeat_interleave(3).repeat(w)).view(w * k, 3, 10, 10)
        spent += w * k
        dist = (cand != sy[None]).flatten(1).sum(dim=1)
        exact = torch.nonzero(dist == 0).flatten()
        if len(exact):
            j = int(exact[0]); prog = progs[j // k] + [j % k]
            q = qx
            for c in prog:
                q = apply(model, q, torch.full((len(q),), c, device=device))
            return True, prog, q, spent
        keep = dist.argsort()[:width]
        progs = [progs[int(j) // k] + [int(j) % k] for j in keep]; grids = cand[keep]
    return False, None, None, spent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--beam", type=int, default=8)
    parser.add_argument("--budgets", type=int, nargs="+", default=[256, 1024, 4096])
    parser.add_argument("--per-length", type=int, default=100)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    device = torch.device("cuda")
    model, _, step = load_run(args.run, device)
    k = model.size
    best, rate = code_map(model, k, device)
    out = {"run": args.run.name, "step": step, "transformation to code, one-step exact %": {dt.NAMES[i]: [best[i], round(100 * rate[i], 1)] for i in range(len(best))}}
    with np.load(args.tasks) as f:
        d = {key: f[key] for key in f.files}
    t = lambda a: torch.tensor(a, device=device).long()  # noqa: E731
    for length in sorted(set(d["length"].tolist())):
        idx = np.flatnonzero(d["length"] == length)[: args.per_length]
        oracle_study, oracle_query = [], []
        for e in idx:
            prog = [best[i] for i in d["program"][e][:length]]
            s, q = t(d["study_x"][e]), t(d["query_x"][e])
            for c in prog:
                s = apply(model, s, torch.full((3,), c, device=device)); q = apply(model, q, torch.full((2,), c, device=device))
            oracle_study.append(bool((s == t(d["study_y"][e])).all())); oracle_query.append(float((q == t(d["query_y"][e])).flatten(1).all(dim=1).float().mean()))
        row = {"tasks": len(idx), "ceiling: true program with mapped codes, study all right %": round(100 * np.mean(oracle_study), 1),
               "ceiling: queries right %": round(100 * np.mean(oracle_query), 1)}
        for budget in args.budgets:
            solved, query = [], []
            for e in idx:
                ok, prog, q, spent = beam_search(model, t(d["study_x"][e]), t(d["study_y"][e]), t(d["query_x"][e]), k, args.beam, budget, length + 2, device)
                solved.append(ok); query.append(float((q == t(d["query_y"][e])).flatten(1).all(dim=1).float().mean()) if ok else 0.0)
            row[f"cell-distance beam {args.beam}, budget {budget}: study solved %"] = round(100 * np.mean(solved), 1)
            row[f"cell-distance beam {args.beam}, budget {budget}: queries right %"] = round(100 * np.mean(query), 1)
        out[f"length {length}"] = row
        print(f"length {length}: {json.dumps(row)}", flush=True)
    if args.out:
        args.out.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
