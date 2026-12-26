"""The questions of the moved-parts mark: squares of four rules {w1, w2} x {d1, d2} on two sets of grids (host H, donor D).
    python -B squares.py          writes data/squares.npz

On every grid all four rules mean something and give four different answers. A set is three shown grids and one asked grid.
type 0: all four rules trained, d1 and d2 of different kinds; 1: they differ in the colour only; 2: in the direction only;
type 3: three trained, the fourth (w2, d2) never trained.
"""
import json, os
from multiprocessing import Pool
import numpy as np
from world import *


def one(args):
    seed, typ, trained, cells = args
    rng = np.random.default_rng(seed); trained = set(map(tuple, trained)); nd = len(DO)
    while True:
        w = rng.choice(len(WHICH), 2, replace=False); d = rng.choice(nd, 2, replace=False)
        rules = [(int(a), int(b)) for a in w for b in d]
        if not all(valid_rule(*r) for r in rules): continue
        ok = [r in trained for r in rules]; same = KIND[d[0]] == KIND[d[1]]
        if typ == 3:
            if ok != [True, True, True, False] or same or cells[w[1], KINDS.index(KIND[d[1]])]: continue
        else:
            if not all(ok): continue
            if typ == 0 and same: continue
            if typ == 1 and not (same and KIND[d[0]] in ("paint", "frame", "fill")): continue
            if typ == 2 and not (same and KIND[d[0]] in ("slide", "extend")): continue
        X, Y, S = [], [], []; tries = 0
        rival = np.zeros((2, len(WHICH)), int)
        while len(X) < 8 and tries < 4000:
            tries += 1
            n, th = scene(rng)
            if len(th) < 3: continue
            f = features(n, th); ch = choices(f)
            if ch[w[0]] is None or ch[w[1]] is None or ch[w[0]] == ch[w[1]]: continue
            g = draw(n, th); ys = [act(n, th, f, ch[a], b) for a, b in rules]
            if len({y.tobytes() for y in ys} | {g.tobytes()}) < 5: continue
            if len(X) % 4 == 0: rival[:] = 0
            if len(X) % 4 < 3:                                   # among the three shown grids no other "which" fits all
                r = np.array([[c == ch[a] for c in ch] for a in w]); r[[0, 1], w] = False
                if len(X) % 4 == 2 and (rival + r).max() > 2: continue
                rival += r
            X.append(g); Y.append(ys)
            S.append([np.any([m[0] for m, k in zip(th, ch[a]) if k], 0) for a in w])
        if len(X) == 8: return np.array(X), np.array(Y), np.array(S), rules, typ


def main():
    R = json.load(open(f"{HERE}/data/rules.json"))
    trained = [(r["which"], r["do"]) for r in R["rules"] if r["which"] >= 0 and not r["held"]]; cells = np.array(R["trained_cells"])
    types = [0] * 700 + [1] * 300 + [2] * 300 + [3] * 700
    with Pool(24) as p: q = p.map(one, [(50000 + i, t, trained, cells) for i, t in enumerate(types)], chunksize=4)
    X = np.array([a[0] for a in q], np.uint8).reshape(-1, 2, 4, N, N)                    # square, host/donor, 3 shown + 1 asked
    Y = np.array([a[1] for a in q], np.uint8).reshape(-1, 2, 4, 4, N, N)                 # ..., rule (w1d1, w1d2, w2d1, w2d2)
    S = np.array([a[2] for a in q], bool).reshape(-1, 2, 4, 2, N, N)
    np.savez_compressed(f"{HERE}/data/squares.npz", x=X, y=Y, sel=S, rules=np.array([a[3] for a in q]), type=np.array([a[4] for a in q]))
    print(X.shape, Y.shape, np.bincount([a[4] for a in q]))


if __name__ == "__main__": main()
