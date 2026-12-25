"""What can the library do when its programs are also run in turned views and with two colours exchanged? A function is (program, turn, two colours or none): the grid is turned and recoloured, the program runs, the result is
turned and recoloured back. Every function is run on the same 48 probe grids; functions that write the same there are one, and up to three ways to run it are kept, the ones that agree with most of the others first.
Writes out/functions.json: {"ways": [[program, turn, [a, b] or null], ..], "needs": colours that every changed probe had, "brings": colours that every changed probe got and did not have, "paints": the one colour that every
changed cell got (null: another way of changing), "shape": "same" where it never changed the size of a grid, "other" where it always did, else "both", "changed": probes changed}, and out/free.json: {program: the views in which it does the same as upright}"""
from trained import *
from view import *
OUT = Path(__file__).resolve().parent / "out"
e = Run(sys.argv[1]); lib = [tuple(d) for d in library(e.tag, REPORTS, "library_bank")]; t0 = time.time(); say = lambda *a: print(*a, round(time.time() - t0), "s", flush=True)  # noqa: E731
import bank_practice as BP
p = BP.practice(); b = p.bank; O = [i for k in BP.KINDS for i in p.members[k]] + [int(i) for i in p.simple]; can = [i for i, (_, g) in enumerate(b.grids) if g.size <= 100]
works = (b.table[can][:, O] != 0) & (b.table[can][:, O] != b.same[can][:, None]); have, probes = np.zeros(len(O)), []             # grids on which the practised operations have something to do, four each as far as 48 grids go
while len(probes) < 48:
    i = int(np.argmax((works * np.clip(4 - have, 0, 1)).sum(1) - 1e3 * np.isin(np.arange(len(can)), probes))); probes.append(i); have += works[i]
G = [tup(b.grids[can[i]][1]) for i in probes]; say("probes; operations that change four of them or more", int((have >= 4).sum()), "of", len(O))
known = {}
def run(ways, gs):
    """[[what (program, turn, exchange) makes of every grid of gs]]"""
    ask = [(w, g) for w, some in zip(ways, gs) for g in some]; todo = [a for a in dict.fromkeys(ask) if a not in known]
    known.update(zip(todo, [z and back(tup(z), w[1:]) for (w, _), z in zip(todo, e.apply([(there(g, w[1:]), lib[w[0]]) for w, g in todo], slots=60000, rows=512))])); it = iter(ask); return [[known[next(it)] for _ in some] for some in gs]
n = range(len(lib)); base = run([(k, 0, None) for k in n], [G] * len(lib)); act = [[g for g, z in zip(G, zs) if z and z != g] for zs in base]; say("upright; programs that change three probes or more", sum(len(a) >= 3 for a in act))
r = random.Random(0); few = [r.sample(a, min(6, len(a))) for a in act]; ways = [(k, 0, None) for k in n if act[k]]
turns = [(k, t, None) for k in n if act[k] for t in range(1, 8)]; same = lambda w: [known[(w[0], 0, None), g] for g in few[w[0]]]  # noqa: E731
new = [w for w, zs in zip(turns, run(turns, [few[w[0]] for w in turns])) if sum(a != b for a, b in zip(zs, same(w))) >= 2]; say(len(new), "turned views do something else")
swaps = [(k, 0, c) for k in n if act[k] for c in itertools.combinations(range(10), 2)]
new += [w for w, zs in zip(swaps, run(swaps, [few[w[0]][:4] for w in swaps])) if sum(a != b for a, b in zip(zs, same(w))) >= 2]; say(len(new), "with the recoloured ones")
free = {k: [[t, None] for t in range(1, 8) if (k, t, None) not in new] + [[0, c] for c in itertools.combinations(range(10), 2) if (k, 0, c) not in new] for k in n if act[k]}     # views that change nothing of what a program does
(OUT / "free.json").write_text(json.dumps(free)); where = {g: i for i, g in enumerate(G)}
def covered(w): gs = few[w[0]][:4 if w[2] else 6]; return any(all(base[k][where[g]] == known[w, g] for g in gs) for k in n)
new = [w for w in new if not covered(w)]; say(len(new), "of them do what no upright program does"); ways += new; tables = run(ways, [G] * len(ways)); say("all functions on all probes")
did = [{i for i, (g, z) in enumerate(zip(G, zs)) if z and z != g} for zs in tables]; many = [len(d) for d in did]
def alike(i, j): d = did[i] | did[j]; return len(d) >= 3 and sum(tables[i][x] == tables[j][x] for x in d) >= .75 * len(d)
friends = [[j for j in range(len(ways)) if j != i and many[i] >= 3 and many[j] >= 3 and alike(i, j)] for i in range(len(ways))]; left, out = set(range(len(ways))), []
while left:
    i = max(left, key=lambda i: (len(set(friends[i]) & left), ways[i][1:] == (0, None), many[i], -i)); group_ = [i] + sorted(set(friends[i]) & left, key=lambda j: (ways[j][1:] != (0, None), -len(friends[j]))); left -= set(group_)
    if ways[i][1:] != (0, None) and many[i] < 3: continue
    ch = [(G[x], tables[i][x]) for x in did[i]]; cs = lambda g: frozenset(c for q in g for c in q)  # noqa: E731
    to = {z[a][c] for g, z in ch if size(g) == size(z) for a in range(len(g)) for c in range(len(g[0])) if g[a][c] != z[a][c]}; shapes = {size(g) == size(z) for g, z in ch}
    out.append({"ways": [ways[j] for j in group_[:3]], "same": len(group_), "needs": sorted(frozenset.intersection(*[cs(g) for g, _ in ch])), "brings": sorted(frozenset.intersection(*[cs(z) for _, z in ch]) - frozenset.intersection(*[cs(g) for g, _ in ch])),
                "paints": min(to) if shapes == {True} and len(to) == 1 else None, "shape": "both" if len(shapes) > 1 else "same" if shapes == {True} else "other", "changed": many[i]})
(OUT / "functions.json").write_text(json.dumps(out)); (OUT / "probes.json").write_text(json.dumps(G)); say(len(out), "functions;", sum(f["ways"][0][1:] != (0, None) for f in out), "of them only in a view;", sum(len(f["ways"]) == 3 for f in out), "with three ways or more")
