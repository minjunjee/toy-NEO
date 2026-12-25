"""How much of the lost score belongs to the 80 views that were drawn? P(won | k right of 80) counted from the runs' official answers and stored views, then applied to 80 fresh views. For describing."""
from an import *; import a4
core = a4.core; QT, w = a4.QT, a4.w; K = ["plain", "six", "replaced", "added"]
old = {k: np.array([sum(x[0] for x in core.answers(core.BEST[k])[q] if x[1]) for q in QT]) if False else None for k in K}
for k in K:
    a = core.answers(core.BEST[k]); old[k] = np.array([sum(x[0] for x in a[q] if x[1]) for q in QT])
W_ = {k: a4.won(core.BEST[k]) for k in K}; edges = [0, 1, 2, 3, 4, 6, 8, 11, 16, 24, 32, 81]
def table(ks):
    a, b = np.concatenate([old[k] for k in ks]), np.concatenate([W_[k] for k in ks]); p = np.zeros(81)
    for lo, hi in zip(edges, edges[1:]): m = (a >= lo) & (a < hi); p[lo:hi] = b[m].mean()
    return p
p = table(K); print("won % by right views of 80:", {f"{lo}-{hi - 1}": round(100 * float(p[lo])) for lo, hi in zip(edges, edges[1:])})
new = {k: np.load(C / f"out/views80-{FULL[k]}-e330.npy").sum(1) for k in K if (C / f"out/views80-{FULL[k]}-e330.npy").exists()}
val = {}
for k in K:
    val[k] = (100 * W_[k], 100 * p[old[k]], 100 * p[new[k]] if k in new else None)
    print(f"{k:9} official {(val[k][0] * w).sum():.2f}  from its stored views by the table {(val[k][1] * w).sum():.2f}" + (f"  from 80 fresh views {(val[k][2] * w).sum():.2f}  right share stored {100*(old[k]/80*w).sum():.1f} fresh {100*(new[k]/80*w).sum():.1f}  questions with 0-7 right: {(old[k]<8).sum()} stored, {(new[k]<8).sum()} fresh; rank correlation {np.corrcoef(core.rankdata(old[k]), core.rankdata(new[k]))[0,1]:.3f}" if k in new else ""))
t = np.array([core.INDEX[q[0]] for q in QT]); per = lambda v: np.bincount(t, v / np.bincount(t)[t]) / 100
for a in ("replaced", "added"):
    for b in ("plain", "six"):
        print(f"{a} less {b}: official {show(per(val[a][0] - val[b][0]))}  stored views {show(per(val[a][1] - val[b][1]))}" + (f"  fresh views {show(per(val[a][2] - val[b][2]))}" if a in new and b in new else ""))
if len(new) == 4: print("both practised less both plain: official", show(per(val["added"][0] + val["replaced"][0] - val["plain"][0] - val["six"][0]) / 2), " stored", show(per(val["added"][1] + val["replaced"][1] - val["plain"][1] - val["six"][1]) / 2), " fresh", show(per(val["added"][2] + val["replaced"][2] - val["plain"][2] - val["six"][2]) / 2))
