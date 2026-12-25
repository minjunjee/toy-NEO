"""An estimate of the score from 16 views, for epochs that were never evaluated. DESCRIPTION: uses the evaluation answers. P(won | k of 16 views right) is counted from the finished runs' official answers (each run predicted from the others)."""
from an import *
sys.path.insert(0, str(C.parent / "lost")); import core
QT = [(t, i) for t in core.T for i in range(len(core.EV[t]["out"]))]; pos = {q: n for n, q in enumerate(QT)}; T = SET == "test"; qi = np.array([pos[k[1], k[2]] if k[0] == "test" else -1 for k in KEY]); w = np.array([1 / len(core.EV[t]["out"]) for t, _ in QT]) / 400
def k16(z): return np.bincount(qi[T], z["right"][T], minlength=len(QT)).astype(int)
def won(run):
    import json; sub = json.loads((core.folder(run) / "submission.json").read_text()); return np.array([core.EV[t]["out"][i] in (sub[t][i]["attempt_1"], sub[t][i]["attempt_2"]) for t, i in QT], float)
fin = {k: (k16(load(k, 330)), won(r)) for k, r in core.BEST.items() if load(k, 330)}
def table(ks):
    a = np.concatenate([fin[k][0] for k in ks]); b = np.concatenate([fin[k][1] for k in ks]); edges = [0, 1, 2, 3, 5, 8, 12, 17]
    p = np.zeros(17)
    for lo, hi in zip(edges, edges[1:]): m = (a >= lo) & (a < hi); p[lo:hi] = b[m].mean() if m.any() else np.nan
    return p
ALL = table(list(fin))
def est(z, p=ALL): return float((p[k16(z)] * w).sum() * 100)
if __name__ == "__main__":
    print("won % by views right of 16:", {f"{lo}-{hi}": round(100 * ALL[lo], 1) for lo, hi in ((0, 0), (1, 1), (2, 2), (3, 4), (5, 7), (8, 11), (12, 16))})
    for k in fin:
        o = [j for j in fin if j != k]; print(f"{k:9} official {100 * (fin[k][1] * w).sum():.2f}  estimated from the others' table {est(load(k, 330), table(o)) if o else float('nan'):.2f}")
    print("estimated score by epoch")
    for r in FULL: print(f"{r:10}", "  ".join(f"e{e} {est(load(r, e)):.1f}" for e in (50, 100, 130, 131, 150, 200, 250, 300, 330) if load(r, e)))
