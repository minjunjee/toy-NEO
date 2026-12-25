"""Parts 1 and 2 on new grids of the 400 training tasks (answers-<run>.json.gz of decode.py), with the test by the hand-written program: is the wrong answer what the rule gives with other colours named?"""
from groups import *
L = json.loads(LISTS.read_text()); REN = json.load(gzip.open(HERE / "renamed.json.gz")); T = sorted(L["own"]); D = {t: demo_group(L["own"][t]) for t in T}
bg = lambda t: P[t]["background"]  # noqa: E731
N = {t: len([c for c in P[t]["named"] if c != bg(t)]) for t in T}                                                    # colours told, the background left out
new = {t: float(np.median([len(of(p["output"]) - of(p["input"])) for p in L["unseen"][t]])) for t in T}
RUNS = [r for r in SHORT if (HERE / f"answers-{r}.json.gz").exists()]; K = ("new", "painted", "write", "all", "rule"); A = {}
for r in RUNS:
    rows = json.load(gzip.open(HERE / f"answers-{r}.json.gz")); out = {}
    for t, n, a, _ in rows:
        p = L["unseen"][t][n]
        if a is None: out[t, n] = (False, frozenset(), None); continue
        w = tests(p["input"], a, p["output"]) if a != p["output"] else set()
        if a != p["output"] and any(a == z for z, _ in REN[t][n]): w.add("rule")
        if a == p["input"] != p["output"]: w = {"copy"}
        out[t, n] = (a == p["output"], frozenset(w), a)
    A[r] = out
mean = lambda r, f, ts=T: {t: float(np.mean([f(v) for (u, n), v in BY[r][t]])) for t in ts}  # noqa: E731
BY = {r: collections.defaultdict(list) for r in RUNS}
for r in RUNS:
    for k, v in A[r].items(): BY[r][k[0]].append((k, v))
print("answers a run", {SHORT[r]: len(A[r]) for r in RUNS})
print("\n(1) share of ALL answers, tasks weighted alike; then as % of the wrong ones; then tasks with at least one, with at least half of the grids")
for r in RUNS:
    print(f"  {SHORT[r]:16} right {show(mean(r, lambda v: v[0]))} size {show(mean(r, lambda v: 'size' in v[1]))} " + " ".join(f"{k} {show(mean(r, lambda v, k=k: k in v[1]))}" for k in K))
    wrong = [(k[0], v[1]) for k, v in A[r].items() if not v[0]]; told = [(t, w) for t, w in wrong if N[t] > 0]
    print(f"  {'':16} of {len(wrong)} wrong: " + "  ".join(f"{k} {100 * np.mean([k in w for _, w in wrong]):.1f}" for k in K) + f" | write, all or rule {100 * np.mean([bool(w & {'write', 'all', 'rule'}) for _, w in wrong]):.1f} | of {len(told)} wrong where the rule names a colour: " + "  ".join(f"{k} {100 * np.mean([k in w for _, w in told]):.1f}" for k in K)
          + " | tasks " + "  ".join(f"{k} {len({t for t, w in wrong if k in w})}" for k in ("write", "all", "rule")))
print("\n    chance for `rule`: the wrong answer of another grid of the same task or of another task, of the same size")
rng = random.Random(1)
for r in RUNS:
    size = collections.defaultdict(list)
    for (t, n), (ok, w, a) in A[r].items():
        if a and not ok: size[shape(a)].append((t, n, a))
    hit = collections.Counter(); m = collections.Counter()
    for (t, n), (ok, w, a) in A[r].items():
        if ok or a is None or not REN[t][n]: continue
        for kind, pool in (("another task", [z for u, _, z in size[shape(L["unseen"][t][n]["output"])] if u != t]), ("same task", [z for u, j, z in size[shape(L["unseen"][t][n]["output"])] if u == t and j != n])):
            if pool: m[kind] += 1; hit[kind] += any(rng.choice(pool) == z for z, _ in REN[t][n])
    print(f"  {SHORT[r]:16}", {k: f"{hit[k]} of {m[k]}" for k in m})
print("\n    right if every answer that passes is mended, points: ", {SHORT[r]: {k: f"+{100 * np.mean([k in v[1] for v in A[r].values()]):.1f}" for k in K} for r in RUNS})
print("\n(2) new grids, right %, by what the rule names (background left out), and by group of the demonstrations")
for a, b in [p for p in PAIRS + [("neo_on_arc_base_all6_s42", "neo_on_arc_base_vectors_s42")] if set(p) <= set(RUNS)]:
    va, vb = [{t: float(np.mean([v[0] for k, v in BY[r][t] if k in A[a] and k in A[b]])) for t in T} for r in (a, b)]; d = {t: vb[t] - va[t] for t in T}; whole = sum(d.values()); print(f"  {SHORT[a]} against {SHORT[b]}")
    def row(name, ts):
        if ts: print(f"    {name:44} {len(ts):3} tasks {100 * np.mean([va[t] for t in ts]):5.1f} {100 * np.mean([vb[t] for t in ts]):5.1f}  gap {show({t: d[t] for t in ts}):>20}  points {100 * sum(d[t] for t in ts) / 400:5.2f} = {100 * sum(d[t] for t in ts) / whole:4.0f}%")
    row("names no colour", [t for t in T if N[t] == 0]); row("names one, new in the output", [t for t in T if N[t] == 1 and new[t] >= 1]); row("names one, already in the input", [t for t in T if N[t] == 1 and new[t] < 1])
    row("names two or more, two or more new", [t for t in T if N[t] >= 2 and new[t] >= 2]); row("names two or more, one new", [t for t in T if N[t] >= 2 and 1 <= new[t] < 2]); row("names two or more, all in the input", [t for t in T if N[t] >= 2 and new[t] < 1]); row("everything", T)
    for k in ("0", "0 told apart", "1", "2+"): row(f"demonstrations: {k}", [t for t in T if D[t] == k])
base, free = ("neo_on_arc_base_s42", "neo_on_arc_base_s43"), ("neo_on_arc_base_vectors_s42", "neo_on_arc_base_vectors_s43")
if set(base + free) <= set(RUNS):
    keys = set.intersection(*(set(A[r]) for r in base + free)); m = lambda runs, f: {t: float(np.mean([f(A[r][t, n]) for r in runs for n in range(4) if (t, n) in keys])) for t in T}  # noqa: E731
    va, vb = m(base, lambda v: v[0]), m(free, lambda v: v[0]); d = {t: vb[t] - va[t] for t in T}; whole = sum(d.values()); print("\n  mean of two seeds, NEO base against six vectors, the same grids")
    row("names no colour", [t for t in T if N[t] == 0]); row("names one, new in the output", [t for t in T if N[t] == 1 and new[t] >= 1]); row("names one, already in the input", [t for t in T if N[t] == 1 and new[t] < 1])
    row("names two or more, any new", [t for t in T if N[t] >= 2 and new[t] >= 1]); row("names two or more, all in the input", [t for t in T if N[t] >= 2 and new[t] < 1]); row("everything", T)
    for k in ("0", "0 told apart", "1", "2+"): row(f"demonstrations: {k}", [t for t in T if D[t] == k])
    print("    points of the gap, 95% over tasks: names a colour", show({t: d[t] * (N[t] > 0) for t in T}, 2), "| names none", show({t: d[t] * (N[t] == 0) for t in T}, 2), "| demonstrations show a new colour", show({t: d[t] * (D[t] in ("1", "2+")) for t in T}, 2))
    for k in K + ("any of write, all, rule",): f = (lambda v, k=k: k in v[1]) if k in K else (lambda v: bool(v[1] & {"write", "all", "rule"})); a, b = m(base, f), m(free, f); print(f"    mended by {k}: NEO +{show(a, 2)}, six vectors +{show(b, 2)}, difference {show({t: a[t] - b[t] for t in T}, 2)}")
