"""Grid families for hand-made tasks: the inputs of never-trained BARC tasks, 5 a task, and what every operation of our library makes of each (as numbers). A hand-made task is one operation on the grids of one family.
Writes families.npz (task numbers, table [family, grid, operation]) and families.pkl (the grids)"""
import os, pickle, random, sys, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np
sys.path.insert(0, "/data/minjun_dev/toy-NEO/arc/external/mdlARC_neo_bank/src"); H = Path(__file__).resolve().parent
import bank, ops
def fit(g): n = np.bincount(np.array(g).ravel(), minlength=10); return 16 <= n.sum() <= 200 and (n == n.max()).sum() == 1 and n.max() < n.sum() and n[0] == n.max()     # black is the background, as in nearly all of BARC
def row(g): return bank.row(np.array(g, np.int8), bank._OPS)
if __name__ == "__main__":
    T = pickle.load(open(H / "tasks.pkl", "rb")); order = list(range(len(T))); random.Random("families v2").shuffle(order); fam = []; t0 = time.time(); os.nice(10); used = set()
    for i in order:
        g = []; [g.append(x) for x, _ in T[i]["pairs"] if fit(x) and x not in g]
        if len(g) >= 5: fam.append((i, g[:5]))
        if len(fam) == 2000: break
    with Pool(16) as p: rows = np.stack(p.map(row, [g for _, gs in fam for g in gs], 8)).reshape(len(fam), 5, -1)
    np.savez(H / "families.npz", task=np.array([i for i, _ in fam]), table=rows); pickle.dump(fam, open(H / "families.pkl", "wb")); print(len(fam), "families", rows.shape, "defined", (rows > 0).mean().round(3), round(time.time() - t0), "s")
