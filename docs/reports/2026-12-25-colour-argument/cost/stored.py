"""Parts 1 and 2 on the stored answers of the 400 evaluation tasks. Only describes; nothing is chosen on it."""
import pickle
from groups import *
ev = evaluation(); T = sorted(ev); G = {t: demo_group(ev[t]["train"]) for t in T}; KINDS = ("new", "painted", "write", "all"); rng = random.Random(0)
RUNS = list(SHORT); S = {r: stored(r) for r in RUNS}; C = {r: {} for r in RUNS}                    # C[run][task, i] = [(votes, right, tests, input copy, grid)]
for r in RUNS:
    for (t, i), (cands, asked) in S[r].items():
        x, y = ev[t]["test"][i], ev[t]["out"][i]
        C[r][t, i] = [(n, a == y, frozenset() if a == y else frozenset(tests(x, a, y)), cp or a == x, a) for a, n, cp in cands]
A = {r: {k: v[1] for k, v in S[r].items()} for r in RUNS}
per_task = lambda f: {t: float(np.mean([f(t, i) for i in range(len(ev[t]["out"]))])) for t in T}  # noqa: E731


def two(c, mend=None):
    """Is the true answer one of the two with the most votes? Ties share the places. mend: wrong answers that pass this test count as votes for the true one."""
    v = [(n, ok or (mend is not None and mend in w and not cp)) for n, ok, w, cp, _ in c if not cp or ok]; mine = sum(n for n, ok in v if ok); others = sorted((n for n, ok in v if not ok), reverse=True)
    if not mine: return 0.0
    above, ties = sum(n > mine for n in others), sum(n == mine for n in others)
    return 1.0 if above + ties < 2 else 0.0 if above >= 2 else (2 - above) / (ties + 1)


print("two answers from my own count of the votes against the run's own score")
for r in RUNS:
    path, = (WORK / r / "runs").glob("*/evals/final/score.json"); own = json.loads(path.read_text())
    print(f"  {SHORT[r]:16} mine {show(per_task(lambda t, i: two(C[r][t, i])), 2)}  its own {own.get('top2_votes_percentage', own['percentage']):.2f}")
print("\n(1) one view, 80 a question; share of ALL answers, % of tasks weighted alike")
print(f"  {'run':16} {'right':>18} {'right size':>18} " + " ".join(f"{k:>16}" for k in KINDS) + f" {'copy of input':>16}")
share = {}
for r in RUNS:
    f = lambda test: per_task(lambda t, i: sum(n for n, ok, w, cp, _ in C[r][t, i] if test(ok, w, cp)) / A[r][t, i])  # noqa: E731, B023
    share[r] = {"right": f(lambda ok, w, cp: ok), "size": f(lambda ok, w, cp: "size" in w and not cp), "copy": f(lambda ok, w, cp: cp and not ok)} | {k: f(lambda ok, w, cp, k=k: k in w and not cp) for k in KINDS}
    print(f"  {SHORT[r]:16} {show(share[r]['right']):>18} {show(share[r]['size']):>18} " + " ".join(f"{show(share[r][k]):>16}" for k in KINDS) + f" {show(share[r]['copy']):>16}")
print("\n    as a share of the WRONG answers (sums over tasks), and of tasks with at least one, at least a quarter of the views")
for r in RUNS:
    wrong = {t: 1 - share[r]["right"][t] for t in T}; W = sum(wrong.values())
    def ratio(k):
        ids = np.random.default_rng(0).integers(0, 400, (2000, 400)); a, b = np.array([share[r][k][t] for t in T]), np.array([wrong[t] for t in T]); q = 100 * a[ids].sum(1) / b[ids].sum(1)  # noqa: B023
        return f"{100 * a.sum() / b.sum():.1f} [{np.percentile(q, 2.5):.1f}, {np.percentile(q, 97.5):.1f}]"
    print(f"  {SHORT[r]:16} " + "  ".join(f"{k} {ratio(k)}" for k in KINDS) + " | tasks: " + "  ".join(f"{k} {sum(share[r][k][t] > 0 for t in T)}, {sum(share[r][k][t] >= .25 for t in T)}" for k in ("write", "all")))
# chance: a wrong answer of another task of the same size; the same answer turned
print("\n    chance, % of wrong answers of the right size that pass: as they are | another task's wrong answer of that size | the answer turned or flipped")
by_size = {r: collections.defaultdict(list) for r in RUNS}
for r in RUNS:
    for (t, i), c in C[r].items():
        for n, ok, w, cp, a in c:
            if not ok and not cp: by_size[r][shape(a)].append((t, a))
for r in RUNS:
    line = {k: [0, 0, 0] for k in KINDS}; n0 = n1 = n2 = 0
    for (t, i), c in C[r].items():
        x, y = ev[t]["test"][i], ev[t]["out"][i]; mine = [(n, w, a) for n, ok, w, cp, a in c if not ok and not cp and "size" in w]; W = sum(n for n, _, _ in mine)
        if not W: continue
        n0 += W; others = [a for u, a in by_size[r][shape(y)] if u != t]; draw = [rng.choice(others) for _ in range(20)] if others else []
        if draw: n1 += W
        for k in KINDS: line[k][0] += sum(n for n, w, _ in mine if k in w)
        res = [tests(x, a, y) if a != y else set() for a in draw]
        for k in KINDS: line[k][1] += W * np.mean([k in v for v in res]) if draw else 0
        for n, w, a in mine:
            b = [z for z in (turned(a, q) for q in range(1, 8)) if shape(z) == shape(a) and z != a and z != y]
            if not b: continue
            n2 += n; v = tests(x, rng.choice(b), y)
            for k in KINDS: line[k][2] += n * (k in v)
    print(f"  {SHORT[r]:16} " + "  ".join(f"{k} {100 * a / n0:.1f} | {100 * b / n1:.2f} | {100 * c / n2:.2f}" for k, (a, b, c) in line.items()) + f"   (answers {n0}, {n1}, {n2})")
print("\n    points of the two answers if every single answer that passes is mended (nothing but a renaming)")
for r in RUNS:
    b = per_task(lambda t, i: two(C[r][t, i])); print(f"  {SHORT[r]:16} now {100 * np.mean(list(b.values())):.2f}  " + "  ".join(f"{k} +{show({t: v - b[t] for t, v in per_task(lambda t, i: two(C[r][t, i], k)).items()}, 2)}" for k in KINDS))
print("\n    tasks lost by NEO and solved by the other (the two answers, a task counts when it goes from not whole to whole)")
for a, b in PAIRS + [("neo_on_arc_base_all6_s42", "neo_on_arc_base_vectors_s42"), ("neo_on_arc_base_s42", "neo_on_arc_base_all6_s42")]:
    pa, pb = per_task(lambda t, i: two(C[a][t, i])), per_task(lambda t, i: two(C[b][t, i])); lost = [t for t in T if pa[t] < 1 and pb[t] == 1]; won = [t for t in T if pb[t] < 1 and pa[t] == 1]
    def first_two(r, t, i): return sorted((c for c in C[r][t, i] if not c[3]), key=lambda c: -c[0])[:2]
    kind = {}
    for t in lost:
        bad = [i for i in range(len(ev[t]["out"])) if two(C[a][t, i]) < 1]
        kind[t] = dict(two_write=all(any("write" in c[2] for c in first_two(a, t, i)) for i in bad), two_all=all(any("all" in c[2] or "write" in c[2] for c in first_two(a, t, i)) for i in bad),
                       any_write=all(any("write" in c[2] and not c[3] for c in C[a][t, i]) for i in bad), mended=all(two(C[a][t, i], "write") == 1 for i in bad), size=all(any("size" in c[2] or c[1] for c in first_two(a, t, i)) for i in bad),
                       seen=all(any(c[1] for c in C[a][t, i]) for i in bad))
    print(f"  {SHORT[a]} against {SHORT[b]}: lost {len(lost)}, won {len(won)} | of the lost: one of the two submitted answers right up to the written colours {sum(k['two_write'] for k in kind.values())}, up to any renaming {sum(k['two_all'] for k in kind.values())},"
          f" any of 80 views (written colours) {sum(k['any_write'] for k in kind.values())}, solved when mended {sum(k['mended'] for k in kind.values())}, right answer among the 80 {sum(k['seen'] for k in kind.values())}, a submitted answer of the right size {sum(k['size'] for k in kind.values())}"
          f" | groups of the lost {dict(collections.Counter(G[t] for t in lost))}, of the won {dict(collections.Counter(G[t] for t in won))}\n      written colours: {[t for t in lost if kind[t]['two_write']]}; any renaming besides: {[t for t in lost if kind[t]['two_all'] and not kind[t]['two_write']]}")
print("\n(2) by group of the demonstrations; one view right % and two answers right %")
for a, b in PAIRS + [("neo_on_arc_base_all6_s42", "neo_on_arc_base_vectors_s42")]:
    print(f"  {SHORT[a]} against {SHORT[b]}")
    for name, val in (("one view", lambda r: share[r]["right"]), ("two answers", lambda r: per_task(lambda t, i: two(C[r][t, i])))):
        va, vb = val(a), val(b); d = {t: vb[t] - va[t] for t in T}; whole = sum(d.values())
        for k in ("0", "0 told apart", "1", "2+", "everything"):
            ts = [t for t in T if G[t] == k or k == "everything"]; print(f"    {name:12} {k:13} {len(ts):3} tasks  {100 * np.mean([va[t] for t in ts]):5.1f} {100 * np.mean([vb[t] for t in ts]):5.1f}  gap {show({t: d[t] for t in ts}):>20}  points of the whole gap {100 * sum(d[t] for t in ts) / 400:5.2f} = {100 * sum(d[t] for t in ts) / whole:4.0f}%")
print("  both seeds together (mean of the two per task)")
for name, val in (("one view", lambda r: share[r]["right"]), ("two answers", lambda r: per_task(lambda t, i: two(C[r][t, i])))):
    va, vb = [{t: (val(p[j])[t] + val(q[j])[t]) / 2 for t in T} for p, q, j in ((PAIRS[0], PAIRS[1], 0), (PAIRS[0], PAIRS[1], 1))]; d = {t: vb[t] - va[t] for t in T}; whole = sum(d.values())
    for k in ("0", "0 told apart", "1", "2+", "everything"):
        ts = [t for t in T if G[t] == k or k == "everything"]; print(f"    {name:12} {k:13} {len(ts):3} tasks  {100 * np.mean([va[t] for t in ts]):5.1f} {100 * np.mean([vb[t] for t in ts]):5.1f}  gap {show({t: d[t] for t in ts}):>20}  points {100 * sum(d[t] for t in ts) / 400:5.2f} = {100 * sum(d[t] for t in ts) / whole:4.0f}%")
pickle.dump((share, G), open(HERE / "stored.pkl", "wb"))
