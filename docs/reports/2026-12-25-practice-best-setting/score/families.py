"""What does the library do, with its programs also run in turned and recoloured views? Without names, from runs on probe grids only.
A program is clean if exchanging two colours changes what it does only when one of at most two colours is touched, its OWN colours (three exceptions among the 45 exchanges; free.json of functions.py). Its own colours are renamed 1, or 1 and 2 in
either order, and it is run on 48 probe grids that hold both. Programs that write the same there on three quarters of the grids are one FAMILY: one act for any colours. Clean programs without a colour of their own, and those that some turns do
not disturb and others do, are also run in the turns that do. What is not clean stays as it is, upright and in its own colours.
Writes out/families.json: {"own": how many colours the act has, "ways": [[program, turn, [its colours that become the family's 1st (and 2nd)]], ..] at most 12, those that agree with most others first, "shape": same, other or both,
"paints": 0 or 1, which of the family's colours every changed cell gets, or null}"""
from trained import *
from view import *
OUT = Path(__file__).resolve().parent / "out"; free = {int(k): v for k, v in json.loads((OUT / "free.json").read_text()).items()}; clean = {}
for k, v in free.items():
    same = {tuple(c) for _, c in v if c}; turns = {t for t, c in v if c is None and t}; odd = [c for c in itertools.combinations(range(10), 2) if c not in same]; own = [a for a in range(10) if sum(a in c for c in odd) >= 8]
    if len(own) <= 2 and sum(not set(c) & set(own) for c in odd) <= 3: clean[k] = (own, [0] + [t for t in range(1, 8) if t not in turns and (turns or not own)])
r, G = random.Random(3), []
for n, g in enumerate(map(tup, json.loads((OUT / "probes.json").read_text()))):                      # 1 and 2 get a place in every probe; in four of them each is the background
    cs = [c for c, _ in collections.Counter(x for q in g for x in q).most_common()]; others = r.sample([0, *range(3, 10)], 8)
    order = [1, 2] if n % 12 == 0 else [2, 1] if n % 12 == 1 else [others.pop(), *r.sample([1, 2], 2)]; new = (order + others)[:len(cs)] if len(cs) > 2 else order[:len(cs)]; G.append(recoloured(g, renaming(cs, new)))
print("probes with 1 and 2", sum({1, 2} <= {c for q in g for c in q} for g in G), "of", len(G)); e = Run(sys.argv[1]); lib = [tuple(d) for d in library(e.tag, REPORTS, "library_bank")]; t0 = time.time()
ways = [(k, t, tuple(o)) for k, (own, ts) in clean.items() for t in ts for o in (itertools.permutations(own) if own else [()])]; views = [(t, renaming((1, 2)[:len(o)], o) if o else None) for _, t, o in ways]              # the grid's 1 and 2 become the program's own colours
zs = iter(e.apply([(there(g, v), lib[w[0]]) for w, v in zip(ways, views) for g in G], slots=60000, rows=512)); T = [[(z := next(zs)) and back(tup(z), v) for _ in G] for v in views]; print(len(clean), "clean programs,", len(ways), "ways", round(time.time() - t0), "s", flush=True)
did = [{i for i, (g, z) in enumerate(zip(G, t)) if z and z != g} for t in T]
def alike(i, j): d = did[i] | did[j]; return len(ways[i][2]) == len(ways[j][2]) and len(d) >= 3 and sum(T[i][x] == T[j][x] for x in d) >= .75 * len(d)
friends = [{j for j in range(len(ways)) if j != i and alike(i, j)} for i in range(len(ways))]; left, out = {i for i in range(len(ways)) if len(did[i]) >= 3}, []
while left:
    i = max(left, key=lambda i: (len(friends[i] & left), ways[i][1] == 0, len(did[i]), -i)); g_ = [i] + sorted(friends[i] & left, key=lambda j: (-len(friends[j]), ways[j][1] > 0, j)); left -= set(g_)
    ch = [(G[x], T[i][x]) for x in did[i]]; to = collections.Counter(z[a][c] for g, z in ch if size(g) == size(z) for a in range(len(g)) for c in range(len(g[0])) if g[a][c] != z[a][c]); shapes = sum(size(g) == size(z) for g, z in ch) / len(ch); top = to.most_common(1)
    out.append({"own": len(ways[i][2]), "ways": [ways[j] for j in g_[:12]], "same": len(g_), "shape": "same" if shapes > .9 else "other" if shapes < .1 else "both", "paints": top[0][0] - 1 if shapes > .9 and top and top[0][1] >= .9 * sum(to.values()) and top[0][0] in (1, 2)[:len(ways[i][2])] else None, "table": [T[i][x] for x in range(len(G))]})
one = [k for k in free if k not in clean]; print(len(out), "families:", collections.Counter((f["own"], f["shape"], f["paints"], min(f["same"], 3)) for f in out).most_common(40)); print(len(one), "programs that are not clean")
(OUT / "families.json").write_text(json.dumps({"families": out, "unclean": one, "grids": G}))
