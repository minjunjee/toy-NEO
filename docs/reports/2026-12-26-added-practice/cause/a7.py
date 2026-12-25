"""Reasons (b), (f), (g): at which epoch does the plain run stand where a practised run stands at epoch e, and what would the plain run score at the practised run's fit? Interpolation between plain checkpoints on straight lines."""
from an import *; import a4
E = (50, 100, 150, 200, 250, 300, 330)
def row(r):
    out = {}
    for e in E:
        z = load(r, e)
        if z: out[e] = {s: 100 * by_task(z["right"], s).mean() for s in SETS} | {"score": a4.est(z)}
    return out
R = {r: row(r) for r in ("plain", "six", "replaced", "added", "vector")}
def when(base, s, v):                                                       # epoch at which the base run has value v
    es = [0] + sorted(base); vs = [0.0] + [base[e][s] for e in sorted(base)]
    for a, b, x, y in zip(es, es[1:], vs, vs[1:]):
        if x <= v <= y: return a + (b - a) * (v - x) / (y - x)
    return float("nan")
for r in ("replaced", "added", "six", "vector"):
    if not R[r]: continue
    print(f"\n{r}: the epoch at which plain has the same value (in brackets: divided by the epoch)")
    for e in sorted(R[r]): print(f"  e{e:3}", "  ".join(f"{s} {when(R['plain'], s, R[r][e][s]):5.0f} ({when(R['plain'], s, R[r][e][s]) / e:.2f})" for s in ("loo", "few", "new", "test", "score")))
print("\nAt equal fit: the plain run's value where its LOO equals the practised run's, against the practised run's own")
for base in ("plain", "six"):
    if len(R[base]) < 3: continue
    for r in ("replaced", "added"):
        for e in sorted(R[r]):
            for fit in ("loo",):
                es = sorted(R[base]); x = [R[base][q][fit] for q in es]; v = {s: np.interp(R[r][e][fit], x, [R[base][q][s] for q in es]) for s in ("test", "score", "unseen", "new")}
                same = R[base].get(e); print(f"  {r:9} e{e:3} against {base}: " + "  ".join(f"{s}: own {R[r][e][s]:.1f}, {base} at the same fit {v[s]:.1f}, {base} at the same epoch {same[s] if same else float('nan'):.1f}" for s in ("test", "score")))
