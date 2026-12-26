"""The same squares as mysquares.py for the changed world (its own rules; 3 shown and 4 asked grids a side).   python -B mysquares2.py"""
import json, sys, numpy as np
from multiprocessing import Pool
sys.path.insert(0, "../changed_world")
import world as Z
J = json.load(open("../changed_world/data/rules.json")); T = {(r["which"], r["do"]) for r in J["rules"] if r["which"] >= 0 and not r["held"]}; H = {(r["which"], r["do"]) for r in J["rules"] if r["which"] >= 0 and r["held"]}
nw, nd = len(Z.WHICH), len(Z.DO); K = Z.KIND
Q0 = [(a, b, c, d) for a in range(nw) for b in range(nw) for c in range(nd) for d in range(nd) if a != b and K[c] != K[d] and {(a, c), (a, d), (b, c), (b, d)} <= T]
Q3 = [(a, b, c, d) for a in range(nw) for b in range(nw) for c in range(nd) for d in range(nd) if a != b and K[c] != K[d] and {(a, c), (a, d), (b, c)} <= T and (b, d) in H]


def one(job):
    seed, kind = job; rng = np.random.default_rng(888000 + seed); L = (Q0, Q3)[kind == 3]
    while True:
        a, b, c, d = L[rng.integers(len(L))]; X, Y = [], []; tries = 0; same = None
        while len(X) < 14 and tries < 3000:
            tries += 1; n, th = Z.scene(rng)
            if len(th) < 3: continue
            f = Z.features(n, th); ch = Z.choices(f)
            if ch[a] is None or ch[b] is None or ch[a] == ch[b]: continue
            g = Z.draw(n, th); ys = [Z.act(n, th, f, ch[u], e) for u in (a, b) for e in (c, d)]
            if len({y.tobytes() for y in ys} | {g.tobytes()}) < 5: continue
            i = len(X) % 7
            if i < 3:
                m = np.array([[z == ch[u] for z in ch] for u in (a, b)]); new = m if i == 0 else same & m
                if i == 2 and new.sum() > 2: continue
                same = new
            X.append(g); Y.append(ys)
        if len(X) == 14: return np.array(X, np.uint8), np.array(Y, np.uint8), (a, b, c, d), kind


if __name__ == "__main__":
    print("quadruples: all trained", len(Q0), "; fourth never trained", len(Q3))
    with Pool(24) as P: r = P.map(one, [(i, 0) for i in range(700)] + [(5000 + i, 3) for i in range(500)], chunksize=5)
    X = np.array([a[0] for a in r]).reshape(-1, 2, 7, 144); Y = np.array([a[1] for a in r]).reshape(-1, 2, 7, 4, 144)
    np.savez_compressed("mysquares2.npz", x=X, y=Y, rule=np.array([a[2] for a in r]), kind=np.array([a[3] for a in r])); print(X.shape, Y.shape, "different", len({tuple(a[2]) for a in r if a[3] == 0}), len({tuple(a[2]) for a in r if a[3] == 3}))
