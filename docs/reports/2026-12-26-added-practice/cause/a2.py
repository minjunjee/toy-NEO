"""Final checkpoints: does the fall in LOO say which tasks are lost? Evaluation answers used to describe."""
from an import *
sys.path.insert(0, str(C.parent / "lost")); import core
EV = sorted({t for s, t in zip(SET, TASK) if s == "loo"}); assert EV == core.T
S = {k: core.score(r) for k, r in core.BEST.items()}; V = {k: core.per_task(lambda t, i, a=core.answers(r): sum(x[0] for x in a[t, i] if x[1]) / 80) for k, r in core.BEST.items()}
have = [k for k in core.BEST if load(k, 330)]; L = {k: by_task(load(k, 330)["right"], "loo") for k in have}; T = {k: by_task(load(k, 330)["right"], "test") for k in have}; O = {k: by_task(load(k, 330)["right"], "one") for k in have}
r = lambda a, b: np.corrcoef(core.rankdata(a), core.rankdata(b))[0, 1]
for k in have: print(f"{k:9} score {100*S[k].mean():.2f} 80 views {100*V[k].mean():.1f} 16 views {100*T[k].mean():.1f} loo {100*L[k].mean():.1f} | over tasks, rank correlation: 16 with 80 views {r(T[k], V[k]):.3f}, loo with 80 views {r(L[k], V[k]):.2f}, loo with score {r(L[k], S[k]):.2f}, one with 80 views {r(O[k], V[k]):.2f}")
    # score and test by fit on the task's own demonstrations
for k in have:
    print(k, "by LOO of the task:", "  ".join(f"{lo:.2f}-{hi:.2f}: n {((L[k]>=lo)&(L[k]<hi)).sum()} views {100*V[k][(L[k]>=lo)&(L[k]<hi)].mean():.0f} score {100*S[k][(L[k]>=lo)&(L[k]<hi)].mean():.0f}" for lo, hi in ((0, .125), (.125, .375), (.375, .625), (.625, .875), (.875, 1), (1, 1.01))))
for a in ("added", "replaced"):
    for b in ("plain", "six"):
        if a in have and b in have:
            dl, ds, dv = L[a] - L[b], S[a] - S[b], V[a] - V[b]; print(f"{a} - {b}: correlation of the change in LOO with change in score {r(dl, ds):.2f}, with change in 80 views {r(dl, dv):.2f}")
            for n, m in (("LOO falls by more than .2", dl < -.2), ("within .2", abs(dl) <= .2), ("rises by more than .2", dl > .2)): print(f"   {n:28} tasks {m.sum():3}  change in score {100*ds[m].mean():6.1f} (adds {100*ds[m].sum()/400:5.2f} points)  change in 80 views {100*dv[m].mean():6.1f} (adds {100*dv[m].sum()/400:5.2f})")
if "six" in have:
    print("control, no practice in either: six - plain", r(L["six"] - L["plain"], S["six"] - S["plain"]), r(L["six"] - L["plain"], V["six"] - V["plain"]))
