"""Own fresh squares: four rules {w1,w2} x {d1,d2} on two sets of grids (host, donor), each 3 shown and 4 asked grids.   python -B mysquares.py
All ordered quadruples that qualify are listed first and drawn uniformly. kind 0: all four trained, other kinds of doing; kind 3: (w2,d2) never trained."""
import json, sys, numpy as np
from multiprocessing import Pool
sys.path.insert(0, "../same_world")
import world                                    # only its random scenes
from ownrules import *
J = json.load(open("../same_world/data/rules.json")); DO = J["do"]; KIND = J["kind"]; T = {(r["which"], r["do"]) for r in J["rules"] if r["which"] >= 0 and not r["held"]}; HELD = {(r["which"], r["do"]) for r in J["rules"] if r["which"] >= 0 and r["held"]}
Q0 = [(a, b, c, d) for a in range(18) for b in range(18) for c in range(len(DO)) for d in range(len(DO)) if a != b and KIND[c] != KIND[d] and {(a, c), (a, d), (b, c), (b, d)} <= T]
Q3 = [(a, b, c, d) for a in range(18) for b in range(18) for c in range(len(DO)) for d in range(len(DO)) if a != b and KIND[c] != KIND[d] and {(a, c), (a, d), (b, c)} <= T and (b, d) in HELD]
SHOWN, ASKED = 3, 4


def one(job):
    seed, kind = job; rng = np.random.default_rng(777000 + seed)
    while True:
        a, b, c, d = (Q0, Q3)[kind == 3][rng.integers(len((Q0, Q3)[kind == 3]))]; X, Y = [], []; tries = 0; same = {a: [], b: []}
        while len(X) < 2 * (SHOWN + ASKED) and tries < 3000:
            tries += 1; n, th0 = world.scene(rng)
            if len(th0) < 3: continue
            g = world.draw(n, th0).astype(int); n, th = things(g); ch, ab = chosen(n, th); sa, sb = ch[W[a]], ch[W[b]]
            if sa is None or sb is None or sa == sb: continue
            ys = [do(g, n, th, ab, s, DO[e]) for s in (sa, sb) for e in (c, d)]
            if len({y.tobytes() for y in ys} | {g.tobytes()}) < 5: continue
            i = len(X) % (SHOWN + ASKED)
            if i == 0: same = {a: [], b: []}
            if i < SHOWN:
                new = {v: same[v] + [{w for w in W if ch[w] == s}] for v, s in ((a, sa), (b, sb))}
                if i == SHOWN - 1 and any(len(set.intersection(*new[v])) > 1 for v in new): continue
                same = new
            X.append(g); Y.append(ys)
        if len(X) == 2 * (SHOWN + ASKED): return np.array(X, np.uint8), np.array(Y, np.uint8), (a, b, c, d), kind


if __name__ == "__main__":
    print("quadruples: all trained", len(Q0), "; fourth never trained", len(Q3))
    with Pool(24) as P: r = P.map(one, [(i, 0) for i in range(700)] + [(5000 + i, 3) for i in range(500)], chunksize=5)
    X = np.array([a[0] for a in r]).reshape(-1, 2, 7, 100); Y = np.array([a[1] for a in r]).reshape(-1, 2, 7, 4, 100)
    np.savez_compressed("mysquares.npz", x=X, y=Y, rule=np.array([a[2] for a in r]), kind=np.array([a[3] for a in r])); print(X.shape, Y.shape)
