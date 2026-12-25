"""(d) control: do the tasks that share codes with operations in the REPLACED run also lose more in the ADDED run, whose programs there share none?"""
from an import *; import a5
sys.path.insert(0, str(C.parent / "lost")); import core
S = {k: core.score(q) for k, q in core.BEST.items()}
def share(r):
    m = np.load(C / f"out/more-{FULL[r]}-e330.npz"); ops, o = m["op_codes"], m["op"]; allop = set()
    for k in np.unique(o): c = ops[o == k]; allop |= {q for q in range(512) if (c == q).any(1).mean() >= 1/3}
    ev = a5.programs(load(r, 330))[0]; return np.array([np.mean([np.isin(c, list(allop)).mean() for c in ev[t]]) for t in core.T])
x = share("replaced"); has = x > 0; print("tasks whose program in the replaced run holds an operation's code", has.sum())
for a, b in (("replaced", "plain"), ("replaced", "six"), ("added", "plain"), ("added", "six"), ("six", "plain"), ("vector", "plain")):
    d = S[a] - S[b]; r = np.random.default_rng(0); f = lambda m: np.array([d[m][r.integers(0, m.sum(), m.sum())].mean() for _ in range(4000)]); q = 100 * (f(has) - f(~has)); print(f"  {a} less {b}: with {show(d[has])}  without {show(d[~has])}  difference {100*(d[has].mean()-d[~has].mean()):.1f} [{np.percentile(q,2.5):.1f}, {np.percentile(q,97.5):.1f}]")
