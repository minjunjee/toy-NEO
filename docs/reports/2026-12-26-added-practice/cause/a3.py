"""Where on the scale from hard to easy do right views change? Tasks sorted by a run that is NOT in the comparison. Stored answers of the evaluation, for describing."""
from an import *
sys.path.insert(0, str(C.parent / "lost")); import core
A = {k: core.answers(r) for k, r in core.BEST.items()}; S = {k: core.score(r) for k, r in core.BEST.items()}; V = {k: core.per_task(lambda t, i: sum(x[0] for x in A[k][t, i] if x[1]) / 80) for k in A}
def line(name, a, b, by):
    d = V[a] - V[b]; s = S[a] - S[b]; g = np.array([V[k] for k in by]).mean(0); cut = [(-1, .02), (.02, .15), (.15, .4), (.4, .8), (.8, 1.1)]
    print(f"{name}, tasks sorted by the share of right views in {'+'.join(by)}")
    for lo, hi in cut:
        m = (g > lo) & (g <= hi); print(f"   {max(lo,0):.2f}-{min(hi,1):.2f}: tasks {m.sum():3}  views {show(d[m])}  score {show(s[m])}  adds to the score {100*s[m].sum()/400:5.2f}")
line("added - plain", "added", "plain", ["six", "vector"]); line("replaced - plain", "replaced", "plain", ["six", "vector"]); line("added - six", "added", "six", ["plain", "vector"]); line("replaced - six", "replaced", "six", ["plain", "vector"]); line("CONTROL six - plain", "six", "plain", ["vector"]); 
