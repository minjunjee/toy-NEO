from core import *
from math import comb, sqrt
S = {k: score(r) for k, r in BEST.items()}; A = {k: answers(r) for k, r in BEST.items()}
one = {k: per_task(lambda t, i: sum(n for n, ok, *_ in A[k][t, i] if ok) / 80) for k in BEST}
seen = {k: per_task(lambda t, i: any(ok for n, ok, *_ in A[k][t, i])) for k in BEST}
print("run        two answers              one view of 80            right one anywhere in 80   tasks whole")
for k in BEST: print(f"{k:9} {show(S[k],2):26} {show(one[k],2):26} {show(seen[k],2):26} {int((S[k]==1).sum())}")
print("\nplain votes, no filter by the demonstrations and ... are in part3")
def sign(a, b):
    """two-sided exact sign test on tasks that differ"""
    p, q = int((a > b).sum()), int((a < b).sum()); n = p + q; return p, q, min(1, 2 * sum(comb(n, j) for j in range(min(p, q) + 1)) / 2 ** n)
print("\nPAIRED DIFFERENCES, first less second, points, 95% over tasks (10,000 draws); tasks better / worse; sign test")
for a, b in itertools.combinations(BEST, 2):
    p, q, s = sign(S[a], S[b]); print(f"{a:9}- {b:9} two answers {show(S[a]-S[b],2):24} better {p:3} worse {q:3} p={s:.4f} | one view {show(one[a]-one[b],2):24} | anywhere {show(seen[a]-seen[b],2)}")
pl, pr = (S["plain"] + S["six"]) / 2, (S["replaced"] + S["added"]) / 2
print("mean of the two practised less mean of the two plain:", show(pr - pl, 2), "| one view", show((one["replaced"] + one["added"] - one["plain"] - one["six"]) / 2, 2), "| anywhere", show((seen["replaced"] + seen["added"] - seen["plain"] - seen["six"]) / 2, 2))

# --- patterns of four runs
names = ["plain", "six", "replaced", "added"]; W = np.array([S[k] == 1 for k in names]).astype(int)          # 4 x 400, whole tasks
pat = collections.Counter("".join(map(str, c)) for c in W.T)
print("\nPATTERNS (plain, six, replaced, added), 1 = whole task solved:", {k: pat[k] for k in sorted(pat, key=lambda s: (-s.count("1"), s))})
def matrices(W, draws, seed=0, burn=20000, thin=3000):
    """0/1 tables with the same number of runs right for every task and the same number of tasks right for every run (swaps)"""
    rng = np.random.default_rng(seed); M = W.copy(); R, C = M.shape
    def swap(n):
        for r1, r2 in rng.integers(0, R, (n, 2)):
            if r1 == r2: continue
            a = np.flatnonzero((M[r1] == 1) & (M[r2] == 0)); b = np.flatnonzero((M[r1] == 0) & (M[r2] == 1))
            if len(a) == 0 or len(b) == 0: continue
            # exchange a random part of the disagreeing columns, keeping both row sums ("curveball")
            u = np.concatenate([a, b]); rng.shuffle(u); M[r1, u] = 0; M[r2, u] = 1; M[r1, u[:len(a)]] = 1; M[r2, u[:len(a)]] = 0
    swap(burn // 100)
    for _ in range(draws): swap(30); yield M
def chance(W, draws=4000, **k):
    c = collections.defaultdict(list)
    for M in matrices(W, draws, **k):
        code = M[0] * 8 + M[1] * 4 + M[2] * 2 + M[3]; n = np.bincount(code, minlength=16)
        for i in range(16): c[format(i, "04b")].append(n[i])
    return c
c = chance(W)
print("  chance = tables with every task's number of right runs and every run's score kept (nothing else): mean [2.5, 97.5], share of tables with at least the count")
for k in ("1100", "0011", "1010", "1001", "0110", "0101"):
    v = np.array(c[k]); print(f"    {k}: seen {pat[k]:3}  chance {v.mean():5.1f} [{np.percentile(v,2.5):.0f}, {np.percentile(v,97.5):.0f}]  p(at least) {np.mean(v >= pat[k]):.4f}")
n2 = sum(v for k, v in pat.items() if k.count("1") == 2); print(f"  tasks with exactly two of four right: {n2}; if all four runs were of one kind, each of the six ways would hold {n2/6:.1f}")
# independent runs, each task with its own chance estimated from other plain-like seeds is in part1b
lost = [t for i, t in enumerate(T) if W[:, i].tolist() == [1, 1, 0, 0]]; won = [t for i, t in enumerate(T) if W[:, i].tolist() == [0, 0, 1, 1]]
print("lost by both practised, won by both plain:", len(lost), lost, "\nthe reverse:", len(won), won)
print("lost also by the free vector:", sum(S["vector"][INDEX[t]] < 1 for t in lost), "| won also by it:", sum(S["vector"][INDEX[t]] == 1 for t in won))
json.dump(dict(lost=lost, won=won), open(HERE / "lost.json", "w"))
np.savez(HERE / "best.npz", **{f"S_{k}": S[k] for k in BEST}, **{f"one_{k}": one[k] for k in BEST}, **{f"seen_{k}": seen[k] for k in BEST})
