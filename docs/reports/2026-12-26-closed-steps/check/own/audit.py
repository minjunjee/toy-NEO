"""Are the stored tasks and squares what the rules say, by my own reading of the rules?"""
import json, sys, numpy as np
from multiprocessing import Pool
from ownrules import *
w = dict(np.load("../same_world/data/world.npz")); q = dict(np.load("../same_world/data/squares.npz")); J = json.load(open("../same_world/data/rules.json")); R, DO = J["rules"], J["do"]
def task(i):
    r = R[w["new_rule"][i]]; out = [0, 0, 0]
    if r["which"] < 0: return out
    for p in range(5):
        g = w["new_x"][i, p]; n, th = things(g); ch, a = chosen(n, th); s = ch[W[r["which"]]]; out[0] += 1
        if s is None: continue
        out[1] += int((do(g, n, th, a, s, DO[r["do"]]) == w["new_y"][i, p]).all()); m = np.zeros((S, S), bool)
        for t in s:
            for c in th[t][0]: m[c] = True
        out[2] += int((m == w["new_sel"][i, p]).all())
    return out
def sq(i):
    ok = n_ = 0
    for h in range(2):
        for p in range(4):
            g = q["x"][i, h, p]; n, th = things(g); ch, a = chosen(n, th)
            for j, (u, v) in enumerate(q["rules"][i]): n_ += 1; s = ch[W[u]]; ok += s is not None and (do(g, n, th, a, s, DO[v]) == q["y"][i, h, p, j]).all()
    return n_, int(ok)
if __name__ == "__main__":
    with Pool(16) as P: print("new tasks: grids, answers as I read the rule, chosen cells likewise", np.sum(P.map(task, range(len(w["new_x"]))), 0)); print("squares: answers, as I read them", np.sum(P.map(sq, range(len(q["x"]))), 0))
