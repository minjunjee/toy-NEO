"""Reason (b) task by task: does the fit of a task's own demonstrations IN THIS RUN say whether this run wins it, beside how hard the task is in general (a term of its own for each task)? Final checkpoints. Then: how much of the practised runs' loss goes with it."""
from an import *
sys.path.insert(0, str(C.parent / "lost")); import core
K = ["plain", "six", "replaced", "added"]; S = np.stack([core.score(core.BEST[k]) for k in K]); L = np.stack([by_task(load(k, 330)["right"], "loo") for k in K]); O = np.stack([by_task(load(k, 330)["right"], "one") for k in K]); X = np.stack([by_task(load(k, 330)["right"], "test") for k in K])
half = [np.stack([by_task(load(k, 330)["right"], "loo", np.isin(VIEW, v)) for k in K]) for v in ((0, 1), (2, 3))]
c = lambda a: a - a.mean(0, keepdims=True); P = np.array([0, 0, 1, 1.])[:, None] * np.ones((1, 400))
def fit(y, xs, w=slice(None)):
    A = np.stack([c(x)[:, w].ravel() for x in xs], 1); return np.linalg.lstsq(A, c(y)[:, w].ravel(), rcond=None)[0]
rel = np.corrcoef(c(half[0]).ravel(), c(half[1]).ravel())[0, 1]; rel = 2 * rel / (1 + rel); print(f"how much of LOO's differences between runs, within a task, is not chance of the 4 views (split halves, stepped up): {rel:.2f}")
rng = np.random.default_rng(0); draws = [rng.integers(0, 400, 400) for _ in range(2000)]
for name, y in (("official score", S), ("16 views", X)):
    a = np.array([[*fit(y, [P], w), *fit(y, [P, L], w)] for w in [slice(None)] + draws]); lo, hi = np.percentile(a[1:], (2.5, 97.5), 0); r = a[0]
    print(f"{name}: practised less not practised {100*r[0]:.1f} [{100*lo[0]:.1f}, {100*hi[0]:.1f}]; with the run's own LOO beside it {100*r[1]:.1f} [{100*lo[1]:.1f}, {100*hi[1]:.1f}]; one task's LOO from 0 to 100% adds {100*r[2]:.0f} points [{100*lo[2]:.0f}, {100*hi[2]:.0f}]")
    print(f"     the part of the loss that goes with the fall in LOO task by task: {100*(r[0]-r[1]):.1f} points; corrected for the noise in LOO about {100*(r[0]-r[1])/rel:.1f}")
g = np.stack([core.per_task(lambda t, i, a=core.answers(core.BEST["vector"]): sum(x[0] for x in a[t, i] if x[1]) / 80)])[0]; loov = load("vector", 330)
print("fall of LOO, FEW etc. by how hard the task is for the free vector (share of its 80 views): practised less not practised")
for lo, hi in ((-1, .02), (.02, .15), (.15, .4), (.4, .8), (.8, 1.1)):
    m = (g > lo) & (g <= hi); d = lambda y: (y[2:].mean(0) - y[:2].mean(0))[m]; print(f"  {max(lo,0):.2f}-{min(hi,1):.2f} tasks {m.sum():3}  LOO {show(d(L))} (from {100*L[:2].mean(0)[m].mean():.0f})  16 views {show(d(X))} (from {100*X[:2].mean(0)[m].mean():.0f})  score {show(d(S))} (from {100*S[:2].mean(0)[m].mean():.0f})")
