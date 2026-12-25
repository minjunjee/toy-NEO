from features import *
from basekinds import G, use
Z = np.load(HERE / "best.npz"); rng = np.random.default_rng(0)
def O(r): a = answers(r); return per_task(lambda t, i: sum(n for n, ok, *_ in a[t, i] if ok) / 80)
def c(a, b):
    r = np.corrcoef(a, b)[0, 1]; i = rng.integers(0, 400, (4000, 400)); q = [np.corrcoef(a[j], b[j])[0, 1] for j in i]; return f"{r:+.3f} [{np.percentile(q,2.5):+.3f}, {np.percentile(q,97.5):+.3f}]"
print("DO THE TWO PRACTISED RUNS LOSE THE SAME TASKS? correlation over 400 tasks of two changes that share no run (0: each run loses its own)")
for n in ("one", "S"):
    g = {k: Z[f"{n}_{k}"] for k in ("plain", "six", "replaced", "added")}; print(f"  {'one view' if n == 'one' else 'two answers'}: (replaced-plain) with (added-six) {c(g['replaced']-g['plain'], g['added']-g['six'])}; (replaced-six) with (added-plain) {c(g['replaced']-g['six'], g['added']-g['plain'])}; control, nothing in common expected: (plain-six) with (replaced-added) {c(g['plain']-g['six'], g['replaced']-g['added'])}")
R6 = ["repro_rearc", "rearc_s43", "rearc_s44", "rearc_s45", "rearc_s46", "rearc_s47"]; o = [O(r) for r in R6]
v = [np.corrcoef(o[a]-o[b], o[p]-o[q])[0, 1] for a, b, p, q in itertools.permutations(range(6), 4) if a < b and a < p]; print(f"  same for four seeds of one kind (model without NEO, best setting): mean {np.mean(v):+.3f}, middle 95% {np.percentile(v,2.5):+.3f} to {np.percentile(v,97.5):+.3f}, {len(v)} ways (they overlap)")
b = {r: O(r) for k in use for s in G[k] for r in s}
print("  base setting, practice, changes that share no run:")
for x, y in itertools.combinations(use, 2):
    if set(G[x][0]) & set(G[y][0]): continue
    f = lambda k: np.mean([b[r] for r in G[k][1]], 0) - np.mean([b[r] for r in G[k][0]], 0); print(f"    {x} / {y}: {c(f(x), f(y))}")
print(f"    NEO seed 42 / NEO seed 43: {c(b[G['NEO'][1][0]]-b[G['NEO'][0][0]], b[G['NEO'][1][1]]-b[G['NEO'][0][1]])}; all six 22 kinds seed 42 / 43: {c(b[G['all six, 22 kinds'][1][0]]-b[G['all six, 22 kinds'][0][0]], b[G['all six, 22 kinds'][1][1]]-b[G['all six, 22 kinds'][0][1]])}")
print("PERMUTED LABELS within a task (each task's four values keep their place in no order): how often is the mean loss this large? two answers", end=" ")
M = np.array([Z["S_plain"], Z["S_six"], Z["S_replaced"], Z["S_added"]]); obs = (M[2] + M[3] - M[0] - M[1]).mean() / 2; n = 0
for _ in range(20000): p = rng.permuted(M, axis=0); n += abs((p[2] + p[3] - p[0] - p[1]).mean() / 2) >= abs(obs) - 1e-12
print((n + 1) / 20001, "(tasks as the unit; says nothing about a whole run's drift)")
base = 0.6675 * 0.67 * (1 - .615) * (1 - .6075) * 400; print(f"won by both plain and lost by both practised if the runs had nothing in common, not even which tasks are hard: {base:.1f}")
# net over patterns: where do the 5.6 points come from
W = (M == 1).astype(int); f = lambda z: 100 * z.sum() / 400; d = (M[2] + M[3] - M[0] - M[1]) / 2
print("where the -5.62 points come from: tasks both plain win", round(f(d[(M[0] == 1) & (M[1] == 1)]), 2), "| one of them wins", round(f(d[(M[0] == 1) != (M[1] == 1)]), 2), "| neither", round(f(d[(M[0] < 1) & (M[1] < 1)]), 2))
