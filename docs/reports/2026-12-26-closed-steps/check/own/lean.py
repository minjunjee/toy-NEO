"""Never-met rules that a trained rule also explains (all three shown pairs and both asked answers).   -> ../same_world/lean.npy (True = no trained rule does)"""
import json, sys, numpy as np
from multiprocessing import Pool
from ownrules import *
w = dict(np.load("../same_world/data/world.npz")); J = json.load(open("../same_world/data/rules.json")); R, DO = J["rules"], J["do"]; TR = [(r["which"], r["do"]) for r in R if r["which"] >= 0 and not r["held"]]
def task(i):
    r = R[w["new_rule"][i]]
    if not r["held"]: return 0, 0, 0, 0
    fit = np.ones((len(TR), 5), bool)
    for p in range(5):
        g = w["new_x"][i, p].astype(int); n, th = things(g); ch, a = chosen(n, th)
        for j, (u, v) in enumerate(TR):
            if (fit[j, :min(p, 3)]).all(): s = ch[W[u]]; fit[j, p] = s is not None and (do(g, n, th, a, s, DO[v]) == w["new_y"][i, p]).all()
            else: fit[j, p] = False
    shown = fit[:, :3].all(1); return 1, int(shown.any()), int((shown & fit[:, 3]).any()), int((shown & fit[:, 3:].all(1)).any())
if __name__ == "__main__":
    with Pool(24) as P: r = np.array(P.map(task, range(len(w["new_x"])), chunksize=8))
    print("never-met tasks, a trained rule fits the shown pairs, also the first asked, also both asked:", r.sum(0)); lean = ~(r[:, 1] > 0); np.save("../same_world/lean.npy", lean)
    bad = np.unique(w["new_rule"][r[:, 1] > 0], return_counts=True); print([(R[i]["name"], int(n)) for i, n in zip(*bad)])
