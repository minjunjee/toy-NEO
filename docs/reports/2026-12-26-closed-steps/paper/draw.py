import sys, os, json, random, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/../arc"); from rule import changed, things; from paste import edited
R = "/data/minjun_dev/toy-NEO/arc/ARC-AGI/data/training/"
show = lambda v, m=False: ["".join("." if c == 0 else ("#" if m else str(int(c))) for c in w) for w in v]  # noqa: E731
for t, n in (("810b9b61", 1), ("a5313dff", 0), ("a5313dff", 1), ("a5313dff", 2), ("3631a71a", 0), ("6c434453", 0), ("05f2a901", 0), ("7b6016b9", 0)):
    p = json.load(open(R + t + ".json"))["train"][n]; x, y = np.array(p["input"]), np.array(p["output"]); m = changed(x, y); b = np.bincount(x.ravel(), minlength=10).argmax(); k = things(x, b)[1]
    print("==", t, n, x.shape, "things", k, "marked cells", m.sum(), "of", (x != b).sum(), "colours marked", np.unique(x[m]), "ground", b, "cells changed", (x != y).sum(), "of these on ground", ((x != y) & (x == b)).sum())
    if x.shape[1] > 15: continue
    for i in range(30):
        a, c, u = edited(x, y, m, x, random.Random(i), 1., 0.)
        if u.any(): break
    for q in zip(show(x), show(m, True), show(a), show(c)): print("   ", "   ".join(q))
