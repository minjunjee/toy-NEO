import pickle, glob, os, sys, numpy as np
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); from rule import things
M = "/tmp/claude-1005/-home-minjun-dev-probefree-darkhole-/6fc75ba4-ff2e-53f3-9940-d34b112b8298/scratchpad/many_tasks/final/marks"; sys.path.insert(0, M); os.chdir(M); HERE_ = H
from hand import *
H = HERE_; SEL = [o[1] for o in OPS if o[0] == "erase"]; SEL = [s for s in SEL if s.split("|")[-1] not in ("any", "figure", "=0")]; D = pickle.load(open(H + "/data.pkl", "rb"))["held"]
def cells(x, s):
    try: ts = ops.View(x).which(s)
    except Exception: return None
    if ts is None: return None
    c = np.zeros(x.size, bool)
    for t in ts: c[t.cells] = True
    return c.reshape(x.shape)
T = {}; [T.update(pickle.load(open(f, "rb"))) for f in glob.glob(f"{H}/logs/uses_paste_*.pkl")]; fit = {k: [s for s in SEL if all((c := cells(x, s)) is not None and (c == m).all() for x, _, m in D[k][1][:3])] for k in T}
def auc(u, t, x):
    f = x != np.bincount(x, minlength=10).argmax(); p, q = u[t & f], u[~t & f]; return (p[:, None] > q[None]).mean() + .5 * (p[:, None] == q[None]).mean() if len(p) and len(q) else np.nan
for name, ks in (("all", sorted(T)), ("nameable on the shown pairs", [k for k in sorted(T) if fit[k]]), ("not nameable", [k for k in sorted(T) if not fit[k]])):
    A = np.array([[auc(T[k][0][:, j], T[k][1], T[k][2]) for j in range(4)] for k in ks]); d = A[:, 0] - A[:, 1:].mean(1); ok = ~np.isnan(d); R = np.array([[((T[k][0][:, j] > 0) == T[k][1]).all() for j in range(4)] for k in ks])
    big = []
    for k in ks:
        x, t = T[k][2].reshape(T[k][3]), T[k][1].reshape(T[k][3]); lab, n = things(x, np.bincount(x.ravel(), minlength=10).argmax()); z = np.array([(lab == i).sum() for i in range(1, n + 1)]); big.append(n > 0 and ((lab == z.argmax() + 1) == t).all())
    print(f"{name} ({len(ks)}): marked above unmarked, own code {100 * A[ok, 0].mean():.1f}, another task's code {100 * A[ok, 1:].mean():.1f}, difference {100 * d[ok].mean():.1f} +- {100 * d[ok].std() / ok.sum() ** .5:.1f}; exactly right: own {100 * R[:, 0].mean():.1f}, another's {100 * R[:, 1:].mean():.1f}; always the largest thing {100 * np.mean(big):.1f};",
          "a fitting library choice %.1f" % (100 * np.mean([np.mean([((c := cells(D[k][1][3][0], s)) is not None and (c == D[k][1][3][2]).all()) for s in fit[k]]) if fit[k] else 0 for k in ks])))
