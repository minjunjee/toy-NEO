#!/usr/bin/env python3
"""Two diagnostics for an unmarked Compositional-ARC run, on validation episodes cut by the rule (no training).

1. Confusion of the true transformations of one-transformation study pairs against the codes that reproduce them: for each
   transformation, the codes that reproduce at least 5% of its pairs, with their shares, and, where a transformation is split over
   two main codes, how the pairs only the first reproduces differ from those only the second reproduces (object colour and size).
2. Where a chain fails on two-transformation study pairs. A reference run trained with marked pairs (its chains reproduce 99%)
   gives, for every such pair, the order of the episode's two rules and the intermediate grid. With the rule codes of the run under
   test (the code reproducing both one-transformation pairs of a rule), each failing pair is put in one place: a rule without such
   a code; the first step's grid differs from the reference's; the first step is right but the second is wrong; and, of the last,
   whether some other code would have made the second step right (the rule is split by the grids it is given).

    python scripts/carc/code_confusion.py --run runs/carc10_theory24_k16_nc_len_s0 --no-context --reference runs/carc10_neo_em_k16_s0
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
sys.path.insert(0, str(REPO / "src")); sys.path.insert(0, str(REPO / "scripts" / "arc")); sys.path.insert(0, str(REPO / "scripts" / "carc"))
from evaluate import load_run  # noqa: E402
from theory import cut, run  # noqa: E402


def every_code(model, grids, ctx, k):
    n, size = grids.shape[0], grids.shape[-1]
    return run(model, grids[:, None].expand(-1, k, -1, -1).reshape(-1, size, size), ctx[:, None].expand(-1, k, -1, -1).reshape(-1, size, size),
               torch.arange(k, device=grids.device).repeat(n)).view(n, k, size, size)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--no-context", action="store_true")
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--file", type=Path, default=REPO / "data/carc/carc1860_val_episodes.npz")
    parser.add_argument("--episodes", type=int, default=1000)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    device = torch.device("cuda")
    model, _, _ = load_run(args.run, device)
    ref, _, _ = load_run(args.reference, device)
    with np.load(args.file) as f:
        sx, sy, qx, true, names = f["study_x"][: args.episodes], f["study_y"][: args.episodes], f["query_x"][: args.episodes], f["transformations"][: args.episodes], [str(n) for n in f["names"]]
    with Pool(32) as pool:
        parts = pool.map(cut, [(a, b, c, False) for a, b, c in zip(sx, sy, qx)], chunksize=32)
    t = lambda a: torch.from_numpy(np.ascontiguousarray(a)).long().to(device)  # noqa: E731
    k, kr = model.size, ref.size
    share = defaultdict(Counter); total = Counter(); only = defaultdict(lambda: defaultdict(list))
    where = Counter(); positions = Counter()
    for e in range(len(sx)):
        layer, goal = t(parts[e][0]), t(parts[e][1])                                   # (12,S,S)
        ctx_ref = t(np.repeat(sx[e][None], 1, 0))[0]
        ctx = torch.zeros_like(t(sx[e])) if args.no_context else t(sx[e])
        hit = (every_code(model, layer[:6], ctx[:6], k) == goal[:6, None]).flatten(2).all(dim=2)          # (6,K)
        rhit = (every_code(ref, layer[:6], ctx_ref[:6], kr) == goal[:6, None]).flatten(2).all(dim=2)
        for g in range(3):
            h = int(true[e, g])
            for i in (2 * g, 2 * g + 1):
                total[h] += 1
                for c in torch.nonzero(hit[i]).flatten().tolist():
                    share[h][c] += 1
                codes = torch.nonzero(hit[i]).flatten().tolist()
                if len(codes) == 1:
                    obj = parts[e][0][i]; cells = obj[obj > 0]
                    only[h][codes[0]].append((int(np.bincount(cells, minlength=10).argmax()) if len(cells) else 0, int(len(cells))))
        both = hit[0::2] & hit[1::2]; rboth = rhit[0::2] & rhit[1::2]                  # (3,K)
        code = [int(both[g].float().argmax()) if both[g].any() else -1 for g in range(3)]
        rcode = [int(rboth[g].float().argmax()) if rboth[g].any() else -1 for g in range(3)]
        if min(rcode) < 0:
            where["reference has no code for a rule"] += 6; continue
        for i in range(6, 12):
            x, y = layer[i:i + 1], goal[i:i + 1]
            found = None
            for a in range(3):                                                         # the reference's order and intermediate grid
                for b in range(3):
                    if a == b:
                        continue
                    g1 = run(ref, x, ctx_ref[i:i + 1], torch.tensor([rcode[a]], device=device))
                    if bool((run(ref, g1, ctx_ref[i:i + 1], torch.tensor([rcode[b]], device=device)) == y).all()):
                        found = (a, b, g1); break
                if found:
                    break
            if not found:
                where["reference chain fails"] += 1; continue
            a, b, g1 = found
            positions[(i, a, b)] += 1
            if code[a] < 0 or code[b] < 0:
                where["a rule has no code"] += 1; continue
            c = ctx[i:i + 1]
            m1 = run(model, x, c, torch.tensor([code[a]], device=device))
            if not bool((m1 == g1).all()):
                where["first step differs from the reference's grid"] += 1; continue
            m2 = run(model, m1, c, torch.tensor([code[b]], device=device))
            if bool((m2 == y).all()):
                where["right"] += 1; continue
            other = (every_code(model, m1, c, k) == y[:, None]).flatten(2).all(dim=2)[0]
            where["second step wrong, another code would be right" if bool(other.any()) else "second step wrong, no code right"] += 1
    conf = {}
    for h in sorted(total):
        top = sorted(((c, n / total[h]) for c, n in share[h].items() if n / total[h] >= 0.05), key=lambda v: -v[1])
        row = {"pairs": total[h], "codes reproducing at least 5%": [[c, round(100 * s, 1)] for c, s in top]}
        if len(top) >= 2:
            for c, _ in top[:2]:
                v = only[h][c]
                if v:
                    row[f"pairs only code {c} reproduces"] = {"count": len(v), "main colours": Counter(col for col, _ in v).most_common(3), "mean cells": round(float(np.mean([s for _, s in v])), 1)}
        conf[names[h]] = row
    n = sum(where.values())
    out = {"confusion": conf, "two-transformation pairs": {key: [v, round(100 * v / n, 1)] for key, v in where.most_common()},
           "rule order at each position (position, first rule slot, second rule slot)": {str(key): v for key, v in sorted(positions.items())}}
    print(json.dumps(out, indent=1, default=str))
    if args.out:
        args.out.write_text(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
