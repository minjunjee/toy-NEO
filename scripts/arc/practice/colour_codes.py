"""Is there one code for each colour, and does it mean that colour wherever it stands?        run.sh <run> colour_codes.py
A. the commonest codes of the 45 exchanges at places 5 and 6, read on grids of one half of the tasks -> a colour for each code (the colour that most exchanges with that code contain).
B. programs put together: places 1-4 the commonest over all exchanges, place 5 the code of one colour, place 6 that of the other. The codes of an exchange's two colours come from the OTHER 44 exchanges. Asked on
   unseen RE-ARC grids of the other half of the tasks, in tasks that never met an exchange.
C. ARC's own rules that paint in one colour c that no input holds: in the program that a demonstration pair of the task writes, the code of c is replaced by the code of c2, a colour the task never shows.
   Asked: does the output come out in c2? Beside it: the code of a third colour, the answer c2 still wanted.
Names of colours are used here for measuring only."""
import os, sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent))
from ex import *
P5 = (4, 5)
e = start(sys.argv[1], alone=False); code = lambda c: e.net.reads(e.net.codes[list(c)][None]); of = lambda g: {c for r in g for c in r}
PAIRS = list(itertools.combinations(range(10), 2)); size = lambda g: len(g) * len(g[0]); rng = random.Random(7)
def exchanges(side):
    pool = [(t, g) for t in sorted(e.own) if P.half(t) == side for q in e.own[t] for g in (q["input"], q["output"]) if 9 <= size(g) <= 150]; rng.shuffle(pool); ask = []
    for a, b in PAIRS:
        used = set()
        for t, g in pool:
            if t in used or not {a, b} <= of(g): continue
            used.add(t); ask.append(e.net.question([dict(input=g, output=e.do(("exchange", a, b), g))], g, g, key=(a, b)))
            if len(used) == 24: break
    got = collections.defaultdict(list)
    for q, _, w in e.net.answers(ask): got[q["key"]].append(tuple(int(c) for c in w["chosen"][0]))
    return {k: [collections.Counter(p[i] for p in v).most_common(1)[0][0] for i in range(6)] for k, v in got.items()}
def meaning(top, without=None):
    """code -> colour, and place -> colour -> code"""
    n = collections.defaultdict(collections.Counter)
    for k, v in top.items():
        if k == without: continue
        for p in P5:
            for c in k: n[v[p]][c] += 1
    m = {}
    for d, c in n.items():
        best = c.most_common(2)
        if len(best) < 2 or best[0][1] > best[1][1]: m[d] = best[0][0]
    use = {p: collections.defaultdict(collections.Counter) for p in P5}
    for k, v in top.items():
        if k == without: continue
        for p in P5:
            if v[p] in m and m[v[p]] in k: use[p][m[v[p]]][v[p]] += 1
    every = collections.defaultdict(collections.Counter)
    for p in P5:
        for c, u in use[p].items(): every[c].update(u)
    pick = {p: {c: (use[p][c] or every[c]).most_common(1)[0][0] for c in every} for p in P5}
    return m, pick
tops = {s: exchanges(s) for s in (False, True)}; out = {"run": e.tag}
for s, top in tops.items():
    m, pick = meaning(top); agree = [m.get(v[p]) in k for k, v in top.items() for p in P5]; both = [{m.get(v[4]), m.get(v[5])} == set(k) for k, v in top.items()]
    print("read on half", s, "| codes", {p + 1: len({v[p] for v in top.values()}) for p in range(6)}, "| colours with a code", len({*m.values()}), "| place 5 and 6 together name both colours in", sum(both), "of 45 | same code for a colour at both places", sum(pick[4].get(c) == pick[5].get(c) for c in range(10)), flush=True)
    out[f"half {s}"] = {"both named": sum(both), "colour of each code": {str(k): v for k, v in m.items()}, "pick": {str(p + 1): {str(a): b for a, b in q.items()} for p, q in pick.items()}, "programs": {f"{a}{b}": v for (a, b), v in top.items()}}
# B
grids = {s: [(t, g) for t in sorted(e.unseen) if P.half(t) == s and e.spliced.without_exchanges(t) for q in e.unseen[t] for g in (q["input"], q["output"]) if 4 <= size(g) <= 200] for s in (False, True)}
qs = []
for s, top in tops.items():
    front = [collections.Counter(v[i] for v in top.values()).most_common(1)[0][0] for i in range(4)]; pool = rng.sample(grids[not s], len(grids[not s]))
    for a, b in PAIRS:
        if (a, b) not in top: continue
        _, pick = meaning(top, (a, b)); used = set(); wrong = [c for c in range(10) if c not in (a, b)]
        for t, g in pool:
            if t in used or not {a, b} <= of(g): continue
            used.add(t); y = e.do(("exchange", a, b), g); w1 = rng.choice(wrong)
            qs.append(e.net.question(CELL, g, y, key=(t, a, b, s, "its own program"), program=code(top[a, b])))
            for name, (x1, x2) in {"put together, a then b": (a, b), "put together, b then a": (b, a), "a third colour in place of a": (w1, b), "a third colour in place of b": (a, w1)}.items():
                if x1 in pick[4] and x2 in pick[5]: qs.append(e.net.question(CELL, g, y, key=(t, a, b, s, name), program=code(front + [pick[4][x1], pick[5][x2]])))
            if len(used) == 6: break
res = collections.defaultdict(dict)
for q, ok, _ in e.net.answers(qs): t, a, b, s, how = q["key"]; res[how][t, a, b, s] = bool(ok)
either = {k: res["put together, a then b"].get(k, False) or res["put together, b then a"].get(k, False) for k in res["its own program"]}; out["exchanges"] = {}
for how, v in [*res.items(), ("put together, either order", either)]: z = share(v); out["exchanges"][how] = z; print(f"  B {how:34}", z["right"], z["ci"], z["n"], flush=True)
one = {k: max(np.mean([res[h].get(x, False) for x in res["its own program"] if x[1:3] == k]) for h in ("put together, a then b", "put together, b then a")) for k in PAIRS}
print("  B exchanges done by a program put together from the other 44 (half of the grids or more, one order):", sum(v >= .5 for v in one.values()), "of 45"); out["exchanges done"] = {f"{a}{b}": round(float(v), 2) for (a, b), v in one.items()}
# C
rows = []; m, pick = meaning({(a, b): v for (a, b), v in tops[True].items()}); m2, _ = meaning(tops[False]); same = {d: c for d, c in m.items() if m2.get(d, c) == c}; ask, first = [], []
for t in sorted(e.own):
    own = e.own[t]; seen = set().union(*[of(q[k]) for q in own for k in ("input", "output")]); painted = set.intersection(*[of(q["output"]) for q in own]) - set().union(*[of(q["input"]) for q in own])
    if len(painted) != 1 or len(seen) > 8: continue
    c = painted.pop(); test = [q for q in e.unseen.get(t, []) if c in of(q["output"]) and c not in of(q["input"]) and size(q["input"]) <= 400 and size(q["output"]) <= 400][:4]
    if test: first.append((t, c, own, test, seen))
got = collections.defaultdict(list)
for q, _, w in e.net.answers([e.net.question([p], p["input"], p["output"], key=t) for t, _, own, *_ in first for p in own]): got[q["key"]].append(tuple(int(c) for c in w["chosen"][0]))
for t, c, own, test, seen in first:
    prog = collections.Counter(got[t]).most_common(1)[0][0]; places = [i for i, d in enumerate(prog) if same.get(d) == c]; others = [x for x in range(10) if x not in seen and x in pick[5]]
    rows.append((t, c, prog, places)); 
    for n, q in enumerate(test):
        ask.append(e.net.question(CELL, q["input"], q["output"], key=(t, n, "as written", bool(places)), program=code(prog)))
        free = [x for x in others if x not in of(q["input"]) | of(q["output"])]
        if len(free) < 2 or not places: continue
        c2, c3 = random.Random(f"{t} {n}").sample(free, 2); y2 = [[c2 if v == c else v for v in r] for r in q["output"]]
        put = lambda x: code([pick[max(i, 4)][x] if i in places else d for i, d in enumerate(prog)])
        ask.append(e.net.question(CELL, q["input"], y2, key=(t, n, "code of c2 put in, c2 wanted", True), program=put(c2))); ask.append(e.net.question(CELL, q["input"], y2, key=(t, n, "code of c3 put in, c2 wanted", True), program=put(c3)))
ans = {q["key"]: bool(ok) for q, ok, _ in e.net.answers(ask)}
have = [r for r in rows if r[3]]; base = np.mean([any(same.get(d) == x for d in r[2]) for r in rows for x in range(10) if x != r[1]])
print(f"  C tasks that paint one colour no input holds: {len(rows)}; the program holds the code of that colour in {len(have)}, of any one other colour in {100 * base:.0f}%; where:", collections.Counter(i + 1 for r in have for i in r[3]))
right = {k[:2] for k, ok in ans.items() if k[2] == "as written" and ok}
out["painted"] = {"tasks": len(rows), "with its colour's code": len(have), "another colour's code, share": round(float(base), 3)}
for how in ("as written", "code of c2 put in, c2 wanted", "code of c3 put in, c2 wanted"):
    for note, keep in (("", lambda k: True), (", only questions right as written", lambda k: k[:2] in right)):
        v = {k: ok for k, ok in ans.items() if k[2] == how and k[3] and keep(k)}
        if v: z = share(v); out["painted"][how + note] = z; print(f"  C {how + note:62}", z["right"], z["ci"], z["n"], "in", z["tasks"], "tasks")
json.dump(out | {"rows": rows, "answers": [[*k, ok] for k, ok in ans.items()]}, open(Path(os.environ.get("OUT", "/home/minjun_dev/toy-NEO/docs/reports/neo-on-arc")) / f"{e.tag}-colours.json", "w"), indent=0)
