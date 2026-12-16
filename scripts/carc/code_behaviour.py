#!/usr/bin/env python3
"""What every code of a frozen grid-only step model does, in terms of the harder variant's transformations: on fresh one-object
grids (scripts/carc/depth_tasks.py), the share of objects a code reproduces for each single transformation and for each ordered
pair of different transformations; a code is reported with its best single and its best pair when either is at least 50%.

    python scripts/carc/code_behaviour.py --run runs/carc10_hard_neo_em_k32_nc_s0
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--objects", type=int, default=300)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    device = torch.device("cuda")
    model, _, _ = load_run(args.run, device)
    k = model.size
    rng = np.random.default_rng(3)
    objs = []
    while len(objs) < args.objects:
        o = dt.random_object(rng)
        if o is not None:
            objs.append(o)
    x = torch.tensor(np.stack([dt.grid(o) for o in objs]), device=device).long()
    made = run(model, x.repeat_interleave(k, 0), torch.zeros_like(x).repeat_interleave(k, 0), torch.arange(k, device=device).repeat(len(x))).view(len(x), k, 10, 10).cpu().numpy()
    names = {i: dt.NAMES[i] for i in dt.DISTINCT}
    single, pair = {}, {}
    for i in dt.DISTINCT:
        tgt = [dt.step(o, i) for o in objs]
        ok = np.array([t is not None for t in tgt])
        g = np.stack([dt.grid(t) if t is not None else np.zeros((10, 10), np.uint8) for t in tgt])
        single[i] = ((made == g[:, None]).reshape(len(objs), k, -1).all(axis=2) & ok[:, None]).sum(axis=0) / max(1, ok.sum())
        for j in dt.DISTINCT:
            if j == i:
                continue
            t2 = [dt.step(t, j) if t is not None else None for t in tgt]
            ok2 = np.array([t is not None for t in t2])
            if ok2.sum() < 30:
                continue
            g2 = np.stack([dt.grid(t) if t is not None else np.zeros((10, 10), np.uint8) for t in t2])
            pair[(i, j)] = ((made == g2[:, None]).reshape(len(objs), k, -1).all(axis=2) & ok2[:, None]).sum(axis=0) / ok2.sum()
    out = {}
    for c in range(k):
        bs = max(single, key=lambda i: single[i][c]); bp = max(pair, key=lambda ij: pair[ij][c])
        row = {"best single": [names[bs], round(100 * float(single[bs][c]), 1)], "best pair": [names[bp[0]] + " then " + names[bp[1]], round(100 * float(pair[bp][c]), 1)]}
        if row["best single"][1] >= 50 or row["best pair"][1] >= 50:
            out[c] = row
    for c, row in out.items():
        print(c, json.dumps(row))
    if args.out:
        args.out.write_text(json.dumps({str(c): r for c, r in out.items()}, indent=1))


if __name__ == "__main__":
    main()
