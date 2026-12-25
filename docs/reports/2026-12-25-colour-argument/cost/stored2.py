"""Added after the first table of stored.py was seen: a looser test. `where`: the size stays and exactly the same cells change, whatever is written there.
`any` = write, all or where. The points of the gap in tasks with a new colour, with intervals. Only describes the 400 evaluation tasks."""
import pickle
from groups import *


def loose(x, a, y):
    w = tests(x, a, y)
    if where(x, a, y): w.add("where")
    if w & {"write", "all", "where"}: w.add("any")
    return w


def where(x, a, y):
    return shape(a) == shape(y) == shape(x) and all((p != q) == (p != z) for r, s, u in zip(x, a, y) for p, q, z in zip(r, s, u))


ev = evaluation(); T = sorted(ev); G = {t: demo_group(ev[t]["train"]) for t in T}; KINDS = ("new", "painted", "write", "all"); rng = random.Random(0)
RUNS = list(SHORT); S = {r: stored(r) for r in RUNS}; C = {r: {} for r in RUNS}                    # C[run][task, i] = [(votes, right, tests, input copy, grid)]
for r in RUNS:
    for (t, i), (cands, asked) in S[r].items():
        x, y = ev[t]["test"][i], ev[t]["out"][i]
        C[r][t, i] = [(n, a == y, frozenset() if a == y else frozenset(loose(x, a, y)), cp or a == x, a) for a, n, cp in cands]
A = {r: {k: v[1] for k, v in S[r].items()} for r in RUNS}
per_task = lambda f: {t: float(np.mean([f(t, i) for i in range(len(ev[t]["out"]))])) for t in T}  # noqa: E731


def two(c, mend=None):
    """Is the true answer one of the two with the most votes? Ties share the places. mend: wrong answers that pass this test count as votes for the true one."""
    v = [(n, ok or (mend is not None and mend in w and not cp)) for n, ok, w, cp, _ in c if not cp or ok]; mine = sum(n for n, ok in v if ok); others = sorted((n for n, ok in v if not ok), reverse=True)
    if not mine: return 0.0
    above, ties = sum(n > mine for n in others), sum(n == mine for n in others)
    return 1.0 if above + ties < 2 else 0.0 if above >= 2 else (2 - above) / (ties + 1)



two_of = {r: per_task(lambda t, i: two(C[r][t, i])) for r in RUNS}
print("share of the wrong answers that pass, and points of the two answers when mended")
for r in RUNS:
    f = lambda k: per_task(lambda t, i: sum(n for n, ok, w, cp, _ in C[r][t, i] if k in w and not cp) / A[r][t, i])  # noqa: E731, B023
    wrong = 1 - np.mean([np.mean([sum(n for n, ok, *_ in C[r][t, i] if ok) / A[r][t, i] for i in range(len(ev[t]["out"]))]) for t in T])
    print(f"  {SHORT[r]:16} " + "  ".join(f"{k} {100 * np.mean(list(f(k).values())) / wrong:.1f}%, +{show({t: v - two_of[r][t] for t, v in per_task(lambda t, i: two(C[r][t, i], k)).items()}, 2)}" for k in ("write", "where", "any")))
both = lambda j: {t: (two_of[PAIRS[0][j]][t] + two_of[PAIRS[1][j]][t]) / 2 for t in T}  # noqa: E731
one = {r: per_task(lambda t, i: sum(n for n, ok, *_ in C[r][t, i] if ok) / A[r][t, i]) for r in RUNS}; both1 = lambda j: {t: (one[PAIRS[0][j]][t] + one[PAIRS[1][j]][t]) / 2 for t in T}  # noqa: E731
print("points of NEO's gap to the six vectors in the 120 tasks with a new colour and in the 280 without (all 400 tasks drawn again)")
for name, a, b in (("two seeds, two answers", both(0), both(1)), ("two seeds, one view", both1(0), both1(1)), ("best, two answers", two_of["neo_on_arc_rearc_s42"], two_of["neo_once_rearc"]), ("best, one view", one["neo_on_arc_rearc_s42"], one["neo_once_rearc"]),
                   ("all six 42, two answers", two_of["neo_on_arc_base_all6_s42"], two_of["neo_on_arc_base_vectors_s42"]), ("all six 42, one view", one["neo_on_arc_base_all6_s42"], one["neo_on_arc_base_vectors_s42"])):
    n = {t: b[t] - a[t] if G[t] in ("1", "2+") else 0 for t in T}; m = {t: b[t] - a[t] if G[t] not in ("1", "2+") else 0 for t in T}; print(f"  {name:24} with {show(n, 2)}   without {show(m, 2)}   together {show({t: b[t] - a[t] for t in T}, 2)}")
print("one of the two submitted answers passes, among the tasks lost to the six vectors (or the one vector)")
for a, b in PAIRS:
    lost = [t for t in T if two_of[a][t] < 1 and two_of[b][t] == 1]; hit = collections.defaultdict(list)
    for t in lost:
        for i in range(len(ev[t]["out"])):
            if two(C[a][t, i]) < 1:
                w = set().union(*[c[2] for c in sorted((c for c in C[a][t, i] if not c[3]), key=lambda c: -c[0])[:2]])
                for k in ("write", "where", "any"):
                    if k in w: hit[k].append(t)
    print(f"  {SHORT[a]}: lost {len(lost)} | " + " | ".join(f"{k} {len(set(v))} {sorted(set(v))}" for k, v in hit.items()))

print("chance for `where`: another task's wrong answer of the same size, 20 draws | the answer turned")
for r in RUNS:
    size = collections.defaultdict(list)
    for (t, i), c in C[r].items():
        for n, ok, w, cp, a in c:
            if not ok and not cp: size[shape(a)].append((t, a))
    n1 = h1 = n2 = h2 = 0
    for (t, i), c in C[r].items():
        x, y = ev[t]["test"][i], ev[t]["out"][i]; W = sum(n for n, ok, w, cp, a in c if not ok and not cp and shape(a) == shape(y) == shape(x))
        pool = [a for u, a in size[shape(y)] if u != t] if W else []
        if pool: n1 += W; h1 += W * np.mean([where(x, rng.choice(pool), y) for _ in range(20)])
        for n, ok, w, cp, a in c:
            b = [z for z in (turned(a, q) for q in range(1, 8)) if shape(z) == shape(a) and z != a and z != y] if not ok and not cp and shape(a) == shape(y) == shape(x) else []
            if b: n2 += n; h2 += n * where(x, rng.choice(b), y)
    print(f"  {SHORT[r]:16} {100 * h1 / n1:.2f} | {100 * h2 / n2:.2f}")
print("two seeds together: points when mended, and in which tasks")
for k in ("write", "where", "any"):
    d = {t: np.mean([np.mean([two(C[r][t, i], k) for i in range(len(ev[t]["out"]))]) - two_of[r][t] for r in ("neo_on_arc_base_s42", "neo_on_arc_base_s43")]) for t in T}; v = {t: np.mean([np.mean([two(C[r][t, i], k) for i in range(len(ev[t]["out"]))]) - two_of[r][t] for r in ("neo_on_arc_base_vectors_s42", "neo_on_arc_base_vectors_s43")]) for t in T}
    print(f"  {k:6} NEO +{show(d, 2)}, six vectors +{show(v, 2)}, NEO beyond the six vectors {show({t: d[t] - v[t] for t in T}, 2)} | by group " + ", ".join(f"{g} {100 * sum(d[t] for t in T if G[t] == g) / 400:.2f}" for g in ("0", "0 told apart", "1", "2+")))
print("right in one view, tasks with new colours: how much of the wrong is colour alone (`write`), NEO two seeds / vectors two seeds")
for g in ("1", "2+"):
    for pair in (("neo_on_arc_base_s42", "neo_on_arc_base_s43"), ("neo_on_arc_base_vectors_s42", "neo_on_arc_base_vectors_s43")):
        tot = [[sum(n for n, ok, w, cp, _ in C[r][t, i] if ok), sum(n for n, ok, w, cp, _ in C[r][t, i] if "write" in w and not cp), sum(n for n, ok, w, cp, _ in C[r][t, i] if "where" in w and not cp), A[r][t, i]] for r in pair for (t, i) in C[r] if G[t] == g]; s = np.sum(tot, 0)
        print(f"  {g:3} {SHORT[pair[0]][:7]:8} right {100 * s[0] / s[3]:.1f}  wrong colours alone {100 * s[1] / s[3]:.1f}  right cells, any colours {100 * s[2] / s[3]:.1f}  answers {s[3]}")
