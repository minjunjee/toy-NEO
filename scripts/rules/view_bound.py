#!/usr/bin/env python3
"""How many of the 62 test rules a known set covers when a known part may be used in another view of the grid: turned or flipped, or with
two colours swapped. Exact, with the parts of the world itself on 40 pairs of each rule; no learner is involved. A bound to know before
giving a learner such views.

    python scripts/rules/view_bound.py
"""
import json
import sys
from itertools import combinations
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import world as w  # noqa: E402

S = w.S
index = np.arange(100).reshape(S, S)
TURNS = {"as it is": index, "flip lr": index[:, ::-1], "flip ud": index[::-1], "rot 180": index[::-1, ::-1], "transpose": index.T, "rot 90": np.rot90(index, -1), "rot 270": np.rot90(index), "antitranspose": index[::-1, ::-1].T}
SWAPS = {"": None, **{f"{a}<->{b}": (a, b) for a, b in combinations(range(1, 10), 2)}}
VIEWS = [("as it is", "")] + [(t, "") for t in TURNS if t != "as it is"] + [("as it is", s) for s in SWAPS if s]
SPOT = {o.mask: i for i, o in enumerate(w.SPOTS)}
def turned(mask, inverse):                                               # cells k of the grid land on inverse[k]
    return sum(1 << int(inverse[k]) for k in w.cells_of(mask))
def cases(job):
    (where, what), objs, ys = job
    objects = [[(int(s), int(c)) for s, c in row if s >= 0] for row in objs]
    picks = [w.chosen(where, o) for o in objects]
    out = {"where": {}, "what": {}}
    for t, s in VIEWS:
        perm = TURNS[t].reshape(-1); inverse = np.argsort(perm); swap = np.arange(10)
        if SWAPS[s]: a, b = SWAPS[s]; swap[[a, b]] = [b, a]
        seen = [[(SPOT[turned(w.SPOTS[i].mask, inverse)], int(swap[c])) for i, c in o] for o in objects]
        goal = [swap[y[perm]].astype(np.uint8).tobytes() for y in ys]
        for a in range(len(w.WHERE)):
            if all(w.chosen(a, o) == p for o, p in zip(seen, picks)): out["where"].setdefault(a, (t, s))
        for b in range(len(w.WHAT)):
            if all(w.outcome(b, o, p) == g for o, p, g in zip(seen, picks, goal)): out["what"].setdefault(b, (t, s))
    return out
if __name__ == "__main__":
    info = json.load(open("data/rules/rules.json")); z = np.load("data/rules/test.npz")
    rules, kinds = [tuple(r) for r in z["rules"].tolist()], z["kinds"].tolist()
    with Pool(62) as pool: found = pool.map(cases, [(r, z["objects"][i][:40], z["y"][i][:40]) for i, r in enumerate(rules)], chunksize=1)
    for r, k, f in zip(rules, kinds, found):
        side = {"new what": "what", "new where": "where"}.get(k)
        if side:
            names = w.WHAT if side == "what" else w.WHERE
            print(f"{k}: {w.WHERE[r[0]]} + {w.WHAT[r[1]]}:", ", ".join(f"{names[p]} in view {' '.join(x for x in v if x)}" for p, v in list(f[side].items())[:4]), "..." if len(f[side]) > 4 else "")
    print("\nshare of test rules whose two parts are covered, % (without views -> with views), seeds 0 1 2")
    for kind in info["tests"]:
        for R in (8, 32, 64, 128, 256, 512):
            row = []
            for seed in (0, 1, 2):
                have = w.known(info, R, seed); A = {r[0] for r in have}; B = {r[1] for r in have}
                i = [j for j, k in enumerate(kinds) if k == kind]
                plain = np.mean([rules[j][0] in A and rules[j][1] in B for j in i]); viewed = np.mean([bool(A & set(found[j]["where"])) and bool(B & set(found[j]["what"])) for j in i])
                row.append(f"{100 * plain:3.0f} -> {100 * viewed:3.0f}")
            print(f"  {kind:12s} known {R:3d}: ", " | ".join(row))
