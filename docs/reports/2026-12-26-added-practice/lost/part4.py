"""The base setting, where practice helps a little: what is gained, and is it what is lost in the best setting?"""
from features import *
from part3 import looked, KINDS
from basekinds import G, use
runs = sorted({r for a, b in G.values() for r in a + b}); S = {r: score(r) for r in runs}; L = {r: looked(r) for r in runs}
O = {r: per_task(lambda t, i: sum(n for n, ok, _ in L[r][t, i] if ok) / 80) for r in runs}; N = {r: per_task(lambda t, i: any(ok for _, ok, _ in L[r][t, i])) for r in runs}
m = lambda D, rs: np.mean([D[r] for r in rs], 0)  # noqa: E731
print("BASE SETTING: practised less plain, points, 95% over tasks. The controls are shared between rows 1 and 2, and between 3 and 4")
d2, d1 = {}, {}
for k, (a, b) in G.items():
    d2[k], d1[k] = m(S, b) - m(S, a), m(O, b) - m(O, a); print(f"  {k:22} {100*m(S,a).mean():.2f} -> {100*m(S,b).mean():.2f} two answers {show(d2[k],2):22} one view {show(d1[k],2):22} right one anywhere {show(m(N,b)-m(N,a),2)}")
    if len(a) == len(b) == 2: print(f"  {'':22} seed 42 alone {show(S[b[0]]-S[a[0]],2)}, seed 43 alone {show(S[b[1]]-S[a[1]],2)}")
g2 = np.mean([d2[k] for k in use], 0); g1 = np.mean([d1[k] for k in use], 0); plain2 = np.mean([m(S, G[k][0]) for k in use], 0)
print("  mean of the four kinds of training that replace or add practice from the start:", show(g2, 2), "one view", show(g1, 2))
Z = np.load(HERE / "best.npz"); b2 = (Z["S_replaced"] + Z["S_added"] - Z["S_plain"] - Z["S_six"]) / 2; b1 = (Z["one_replaced"] + Z["one_added"] - Z["one_plain"] - Z["one_six"]) / 2
print("\nWHICH TASKS CHANGE (at least a third of the way, mean of the four kinds)")
gain, loss = [t for i, t in enumerate(T) if g2[i] >= 1/3], [t for i, t in enumerate(T) if g2[i] <= -1/3]; print("  gained", len(gain), gain, "\n  lost", len(loss), loss)
print("\nARE THEY THE SAME TASKS AS IN THE BEST SETTING")
rng = np.random.default_rng(0)
def corr(a, b): a, b = rankdata(a), rankdata(b); return np.corrcoef(a, b)[0, 1]
def test(a, b, n=5000): c = corr(a, b); return c, np.mean([abs(corr(rng.permutation(a), b)) >= abs(c) for _ in range(n)])
mask = np.ones(400, bool)
for name, a, b in (("two answers", g2, b2), ("one view", g1, b1)): c, p = test(a, b); print(f"  {name}: rank correlation over 400 tasks of the change in base and the change in best {c:+.3f} p={p:.3f}")
for k in use + ["NEO, practice first"]: c, p = test(d1[k], b1); print(f"    one view, {k:22} {c:+.3f} p={p:.3f}")
lo, wo = b2 <= -.5, b2 >= .5; gb, lb = g2 >= 1/3, g2 <= -1/3
print(f"  best: lost at least half {lo.sum()}, gained {wo.sum()}; base: gained {gb.sum()}, lost {lb.sum()}")
for n1, x in (("lost in best", lo), ("gained in best", wo)):
    for n2, y in (("gained in base", gb), ("lost in base", lb)): print(f"    {n1} and {n2}: {int((x&y).sum())}, by chance {x.sum()*y.sum()/400:.1f}", [T[i] for i in np.flatnonzero(x & y)])
print(f"  change in base on the tasks lost in best: {show(g2[lo],1)} (one view {show(g1[lo],1)}); on the others {show(g2[~lo],1)} (one view {show(g1[~lo],1)})")
print(f"  change in best on the tasks gained in base: {show(b2[gb],1)} (one view {show(b1[gb],1)}); on the others {show(b2[~gb],1)} (one view {show(b1[~gb],1)})")
# a pair of settings may agree only because both change where a task is undecided: compare inside the undecided tasks
p1 = (Z["one_plain"] + Z["one_six"]) / 2; q1 = np.mean([m(O, G[k][0]) for k in use], 0); u = (p1 > .02) & (p1 < .8) & (q1 > .02) & (q1 < .8); c, p = test(g1[u], b1[u]); print(f"  only the {u.sum()} tasks undecided in both settings (plain right in 2 to 80% of the views): one view {c:+.3f} p={p:.3f}")
print("\nWHAT THE CHANGED TASKS LOOK LIKE (base; same features as part 2): rank correlation with the change")
tests = []; 
for k in NUM + YES:
    x = np.array([F[t][0].get(k, F[t][1].get(k)) for t in T], float); ok = ~np.isnan(x); r = []
    for d, n in ((g2, "two answers"), (g1, "one view")): c, p = test(x[ok], d[ok], 2000); r.append((c, p)); tests.append((p, k, n, round(float(c), 3)))
    if k in YES: y = ok & (x == 1); e = f"with it ({int(y.sum())}) {100*g2[y].mean():+.1f}, one view {100*g1[y].mean():+.1f}; without {100*g2[ok&~y].mean():+.1f}, {100*g1[ok&~y].mean():+.1f}"
    else: q = np.nanpercentile(x, (33.3, 66.7)); e = "thirds " + " / ".join(f"{100*g2[z].mean():+.1f}" for z in (ok&(x<=q[0]), ok&(x>q[0])&(x<=q[1]), ok&(x>q[1]))) + ", one view " + " / ".join(f"{100*g1[z].mean():+.1f}" for z in (ok&(x<=q[0]), ok&(x>q[0])&(x<=q[1]), ok&(x>q[1])))
    print(f"  {k:75} two answers {r[0][0]:+.3f} p={r[0][1]:.3f}, one view {r[1][0]:+.3f} p={r[1][1]:.3f} | {e}")
print(f"  {len(tests)} comparisons, {sum(t[0] < .05 for t in tests)} below 0.05, {0.05*len(tests):.1f} by chance; smallest", sorted(tests)[:5])
print("\nWRONG ANSWERS, base: share of the 80 views %, mean over plain runs -> practised (pairs of the four kinds)")
for q in KINDS + ["wrong"]:
    s = {r: per_task(lambda t, i: sum(n for n, ok, w in L[r][t, i] if not ok and (q == "wrong" or q in w)) / 80) for r in runs}; d = np.mean([m(s, G[k][1]) - m(s, G[k][0]) for k in use], 0)
    print(f"  {q:50} {100*np.mean([m(s, G[k][0]).mean() for k in use]):6.2f} -> {100*np.mean([m(s, G[k][1]).mean() for k in use]):6.2f}   {show(d, 2)}")
for nm, f in (("different answers of 80", lambda c: len(c)), ("largest share", lambda c: c[0][0] / 80)):
    s = {r: per_task(lambda t, i: f(L[r][t, i])) for r in runs}; d = np.mean([m(s, G[k][1]) - m(s, G[k][0]) for k in use], 0); b = boot(d); print(f"  {nm:50} {np.mean([m(s, G[k][0]).mean() for k in use]):6.2f} -> {np.mean([m(s, G[k][1]).mean() for k in use]):6.2f}   {b[0]/100:.2f} [{b[1]/100:.2f}, {b[2]/100:.2f}]")
print("\nAT LEAST SO MANY RIGHT VIEWS, base, practised less plain (points)")
for k in use: print(f"  {k:22}", "  ".join(f">={h}: {100*np.mean([(per_task(lambda t, i: sum(n for n, ok, _ in L[r][t, i] if ok) >= h)).mean() for r in G[k][1]]) - 100*np.mean([(per_task(lambda t, i: sum(n for n, ok, _ in L[r][t, i] if ok) >= h)).mean() for r in G[k][0]]):+.1f}" for h in (1, 4, 8, 16, 32, 64)))
np.savez(HERE / "base.npz", g2=g2, g1=g1, b2=b2, b1=b1, **{f"d1_{k}": v for k, v in d1.items()}, **{f"d2_{k}": v for k, v in d2.items()})
