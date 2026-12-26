"""Counted: which fixed rule finds the truly chosen things? design 1's `changed` against design 3's `cut`, on the hand-made ARC-size tasks (the chosen cells are known from the library) """
import sys, os, pickle, collections, numpy as np
H0 = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H0)
M = "/tmp/claude-1005/-home-minjun-dev-probefree-darkhole-/6fc75ba4-ff2e-53f3-9940-d34b112b8298/scratchpad/many_tasks/final/marks"; sys.path.insert(0, M); os.chdir(M)
from rule import changed
from cut import cut
import random
from hand import *
Q = pickle.load(open(H0 + "/squares.pkl", "rb")); K = collections.defaultdict(list)
def owned(x, y):
    th, ow, ok = cut(x.astype(int), y.astype(int)); u = np.unique(ow); return np.isin(th, u[u > 0]) if ok else None
for t, v in random.Random(0).sample(sorted(Q["tasks"].items(), key=str), 1200):
    s, d = Q["names"][t]
    for x, y, m in v[:2]:
        V = ops.View(x); ts = V.which(s); 
        if ts is None: continue
        c = np.zeros(x.size, bool)
        for q in ts: c[q.cells] = True
        c = c.reshape(x.shape); o = owned(x, y); K[d[0] + (" " + d[1] if d[0] == "paint" else "")].append(((m == c).all(), o is not None and (o == c).all(), o is None))
for k, v in K.items(): print(k, len(v), "exactly the chosen cells: changed", round(100 * np.mean([a for a, _, _ in v]), 1), "cut", round(100 * np.mean([b for _, b, _ in v]), 1), "cannot be cut", round(100 * np.mean([b for _, _, b in v]), 1))
