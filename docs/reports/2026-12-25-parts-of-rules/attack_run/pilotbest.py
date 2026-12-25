"""The same for the trial's own questions, with its own 45 x 45 parts: what could a perfect reader reach on 'what stands between', and which choices were easy?"""
import sys, pickle, collections, json; sys.dont_write_bytecode = True
sys.path[:0] = ["/tmp/claude-1005/-home-minjun-dev-probefree-darkhole-/6fc75ba4-ff2e-53f3-9940-d34b112b8298/scratchpad/parts/design", "."]
import joined_tasks as j, matrix as m
K = pickle.load(open(sys.path[0] + "/made/pilot.pkl", "rb")); R = [r for r in K["rows"] if max(len(r[2]) * len(r[2][0]), len(r[4]) * len(r[4][0])) <= 120]
pure = lambda r: len(r[2]) == len(r[3]) and len(r[2][0]) == len(r[3][0]) and all(q in (-1, p) for a, b in zip(r[2], r[3]) for p, q in zip(a, b))
P = collections.defaultdict(list); [P[r[0]].append(pure(r)) for r in R]; bad = [f for f, v in P.items() if sum(v) < len(v)]
print("trial: pairs", len(R), "choices", len(P), "choices whose marks are not the picture's own colours at their own place:", len(bad), "pairs of these", sum(len(P[f]) for f in bad), "marks share the size", sum(len(r[2]) == len(r[3]) for r in R) / len(R))
kinds = {f["front"]: f["kind"] for f in K["fronts"]}
ground = collections.Counter()
for f in P:
    rows = [r for r in R if r[0] == f]; n = 0
    for r in rows:
        c = collections.Counter(q for l in r[2] for q in l).most_common(1)[0][0]; n += all((q == -1) == (p == c) for a, b in zip(r[2], r[3]) for p, q in zip(a, b)) if pure(r) else 0
    ground[f] = round(n / len(rows), 2)
print("choices that are 'everything that is not ground' on 90% of their pairs", sum(v >= .9 for v in ground.values()), "distinct pictures", len({r[5] for r in R}))
for f in sorted(P, key=lambda f: -len(P[f]))[:6]: print(f, kinds[f], len(P[f]), ground[f], K["text"][f].replace("\n", " | ")[:200])
pickle.dump((bad, dict(ground)), open("out/pilotparts.pkl", "wb"))
