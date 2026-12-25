"""Part 3: how many colours must a rule be told, ordered pairs, and what fits six places. From programs.json and the tasks' own pairs."""
from groups import *
L = json.loads(LISTS.read_text()); T = sorted(L["own"]); cnt = lambda v: dict(sorted(collections.Counter(v).items()))  # noqa: E731
own_bg = {}
for t in T:
    c = collections.Counter(common_colour(p["input"]) for p in L["own"][t]); own_bg[t] = c.most_common(1)[0][0] if len(c) == 1 else None
print("named, every colour counted alike:", cnt(len(P[t]["named"]) for t in T))
print("named, without the background of the new grids:", cnt(len([c for c in P[t]["named"] if c != P[t]["background"]]) for t in T))
print("named, without black:", cnt(len([c for c in P[t]["named"] if c != 0]) for t in T), "| black named in", sum(0 in P[t]["named"] for t in T), "tasks, alone in", sum(P[t]["named"] == [0] for t in T))
print("more than three:", {t: P[t]["named"] for t in T if len(P[t]["named"]) > 3})
A = {t: [tuple(a) for a in P[t]["arrows"]] for t in T}
print("\nordered pairs a -> b with both named (sizes stay, on at least two cells):", cnt(len(A[t]) for t in T))
nb = {t: [(a, b) for a, b in A[t] if a != P[t]["background"]] for t in T}; print("  a not the background:", cnt(len(v) for v in nb.values()))
print("  tasks with such pairs", {t: v for t, v in nb.items() if len(v) >= 2})
swap = {t for t in T if len(P[t]["named"]) == 2 and P[t]["exchangeable_named"]}; print("two named that can be exchanged for each other (order does not matter):", len(swap), sorted(swap), "of", sum(len(P[t]["named"]) == 2 for t in T))
two = [t for t in T if len(P[t]["named"]) >= 2]; print("two or more named:", len(two), "| at least one ordered pair:", sum(bool(A[t]) for t in two), "| a not background:", sum(bool(nb[t]) for t in two), "| none (sizes change, or the colours play other roles):", sum(not A[t] for t in two))
print("does not fit six places with one colour each: more than six named", [t for t in T if len(P[t]["named"]) > 6], "; more than three separate pairs", [t for t in T if len(nb[t]) > 3])
print("each pair of its own place, from and to: colours needed = 2 x pairs + the rest:", cnt(2 * len(A[t]) + len([c for c in P[t]["named"] if c not in {x for a in A[t] for x in a}]) for t in two))
print("\nfrom the demonstrations alone")
def seen(t):
    ps = L["own"][t]; new = [of(p["output"]) - of(p["input"]) for p in ps]; always_new = set.intersection(*new); some_new = set.union(*new)
    same = all(shape(p["input"]) == shape(p["output"]) for p in ps); arrows = []
    if same:
        for p in ps: arrows.append({(a, b) for r, s in zip(p["input"], p["output"]) for a, b in zip(r, s) if a != b})
    return always_new, some_new, arrows
V = {t: seen(t) for t in T}
print("  colours new in the output of every pair:", cnt(len(v[0]) for v in V.values()), "| new in some pair:", cnt(len(v[1]) for v in V.values()))
hit = [(set(P[t]["named"]) >= V[t][0]) for t in T if V[t][0]]; print("  a colour new in every output is one the program names in", sum(hit), "of", len(hit), "tasks")
print("  pairs a -> b (cells) that all demonstrations show, sizes stay:", cnt(len(set.intersection(*v[2])) for v in V.values() if v[2]), "| in the union:", cnt(len(set.union(*v[2])) for v in V.values() if v[2]))
cover = [(t, len(set(P[t]["named"]) - V[t][1] - {x for s in V[t][2] for a in s for x in a})) for t in T]; print("  named colours that are neither new nor among changed cells:", cnt(n for _, n in cover))
ev = evaluation(); E = {t: seenv for t in ev for seenv in [collections.Counter(len(of(p["output"]) - of(p["input"])) for p in ev[t]["train"])]}
nw = {t: len(set.union(*[of(p["output"]) - of(p["input"]) for p in ev[t]["train"]])) for t in ev}; aw = {t: len(set.intersection(*[of(p["output"]) - of(p["input"]) for p in ev[t]["train"]])) for t in ev}
print("  evaluation tasks, demonstrations: new in every output", cnt(aw.values()), "| new in some", cnt(nw.values()))
