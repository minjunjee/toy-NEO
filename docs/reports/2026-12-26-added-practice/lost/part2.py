from features import *
Z = np.load(HERE / "best.npz"); g = lambda k: Z[k]  # noqa: E731
pl2, pr2 = (g("S_plain") + g("S_six")) / 2, (g("S_replaced") + g("S_added")) / 2; d2 = pr2 - pl2; d1 = (g("one_replaced") + g("one_added") - g("one_plain") - g("one_six")) / 2; p1 = (g("one_plain") + g("one_six")) / 2
both = (g("S_plain") == 1) & (g("S_six") == 1); lostany = both & (pr2 < 1); lostboth = both & (g("S_replaced") < 1) & (g("S_added") < 1); kept = both & (pr2 == 1)
print(f"solved by both plain runs {both.sum()}: kept by both practised {kept.sum()}, lost by one or both {lostany.sum()}, by both {lostboth.sum()}")
print("one view of the plain runs (mean of the two, % right): kept", f"{100*p1[kept].mean():.1f}, lost by one or both {100*p1[lostany].mean():.1f}, by both {100*p1[lostboth].mean():.1f}, all 400 {100*p1.mean():.1f}")
rng = np.random.default_rng(0); tests = []
def compare(name, x, among="numbers"):
    """x: a value a task, or yes/no. Loss in points of the two answers over tasks with and without it; and lost against kept."""
    x = np.asarray(x, float); ok = ~np.isnan(x); r = lambda v: np.argsort(np.argsort(v, kind="stable"), kind="stable")  # noqa: E731
    pass
    def corr(a, b): a, b = rankdata(a), rankdata(b); return np.corrcoef(a, b)[0, 1]
    c, c1 = corr(x[ok], d2[ok]), corr(x[ok], d1[ok]); pc = np.mean([abs(corr(rng.permutation(x[ok]), d2[ok])) >= abs(c) for _ in range(2000)]); pc1 = np.mean([abs(corr(rng.permutation(x[ok]), d1[ok])) >= abs(c1) for _ in range(2000)])
    a, b = x[ok & lostany], x[ok & kept]; m = np.median if among == "numbers" else np.mean; auc = np.mean([(p > b).mean() + .5 * (p == b).mean() for p in a])
    pool = np.concatenate([a, b]); ra = rankdata(pool); s0 = abs(ra[:len(a)].mean() - ra.mean()); pk = np.mean([abs(rng.permutation(ra)[:len(a)].mean() - ra.mean()) >= s0 - 1e-9 for _ in range(4000)])
    tests.append((pc, name + ", two answers")); tests.append((pc1, name + ", one view")); tests.append((pk, name + ", lost against kept"))
    if among == "numbers":
        q = np.nanpercentile(x, (33.3, 66.7)); parts = [ok & (x <= q[0]), ok & (x > q[0]) & (x <= q[1]), ok & (x > q[1])]
        print(f"{name:50} lowest / middle / highest third: change of two answers " + " / ".join(show(d2[p]) for p in parts) + " | of one view " + " / ".join(f"{100*d1[p].mean():.1f}" for p in parts) + f" | rank corr. {c:+.3f} p={pc:.3f}, {c1:+.3f} p={pc1:.3f} | median lost {m(a):.1f} kept {m(b):.1f}, p={pk:.3f}")
    else:
        y, n = ok & (x == 1), ok & (x == 0)
        print(f"{name:75} {int(y.sum()):3} tasks: change {show(d2[y]):20} others {show(d2[n]):20} | one view {100*d1[y].mean():5.1f} others {100*d1[n].mean():5.1f} | p={pc:.3f}, {pc1:.3f} | share among lost {100*a.mean():.0f}% ({int(a.sum())} of {len(a)}), kept {100*b.mean():.0f}% ({int(b.sum())} of {len(b)}), p={pk:.3f}")
print("\nNUMBERS")
for k in NUM: compare(k, [F[t][0][k] for t in T])
print("\nYES OR NO")
for k in YES: compare(k, [F[t][1][k] for t in T], "yes")
print(f"\n{len(tests)} comparisons ({len(NUM)+len(YES)} features, three tests each). By chance {0.05*len(tests):.1f} would come below 0.05; seen {sum(p < .05 for p, _ in tests)}. Smallest:", sorted(tests)[:8], f"| the bar for {len(tests)} comparisons is {0.05/len(tests):.5f}")
print("\nWHAT DOES TELL A LOST TASK: how sure the plain runs were (share of right views, mean of the two plain)")
e = [0, .1, .2, .35, .6, .9, 1.01]
for lo, hi in zip(e, e[1:]):
    q = both & (p1 >= lo) & (p1 < hi); print(f"  {lo:.2f}-{min(hi,1):.2f}: solved by both plain {q.sum():3}, lost by one or both {int((q & lostany).sum()):2} ({100*(q & lostany).sum()/max(q.sum(),1):.0f}%), by both {int((q & lostboth).sum())}")
print("\nTHE TASKS LOST BY BOTH, and won by both:")
import json as J
L = J.load(open(HERE / "lost.json"))
for n in ("lost", "won"):
    for t in L[n]:
        i = INDEX[t]; f = F[t]; print(f"  {n} {t} right views plain {80*g('one_plain')[i]:.0f} six {80*g('one_six')[i]:.0f} replaced {80*g('one_replaced')[i]:.0f} added {80*g('one_added')[i]:.0f} vector {80*g('one_vector')[i]:.0f} | demos {f[0]['demonstrations']} tokens {f[0]['tokens of the demonstrations and the question']:.0f} largest {f[0]['cells of the largest grid shown']} |", [k for k in YES if f[1][k]])
