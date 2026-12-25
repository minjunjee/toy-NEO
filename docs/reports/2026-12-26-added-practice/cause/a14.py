"""How well does a cheap number at an epoch follow the known scores of the five finished runs?"""
from an import *
K = ["vector", "plain", "six", "replaced", "added"]; S = np.array([73.25, 67.5, 67.5, 62.125, 61.625])
for e in (50, 100, 200, 300, 330):
    for s in ("loo", "one", "few", "new", "unseen", "test"):
        z = [load(r, e) for r in K]
        if any(x is None for x in z): continue
        x = np.array([100 * by_task(q["right"], s).mean() for q in z]); r = np.corrcoef(x, S)[0, 1]; b, a = np.polyfit(x, S, 1)
        out = [S[i] - np.polyval(np.polyfit(np.delete(x, i), np.delete(S, i), 1), x[i]) for i in range(5)]
        r4 = np.corrcoef(x[1:], S[1:])[0, 1]
        print(f"e{e:3} {s:6} " + " ".join(f"{v:5.1f}" for v in x) + f"  correlation with the score over 5 runs {r:.2f}, over the 4 runs with a list of codes {r4:.2f}; one point is worth {b:.2f} points of score; score of a run foretold from the other four, mean miss {np.abs(out).mean():.1f}, worst {np.abs(out).max():.1f}")
