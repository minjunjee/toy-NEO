import collections, itertools, pickle, random, sys, statistics as st
R = pickle.load(open(sys.argv[1], "rb")); of, J = R["of"], R["J"]; NONE = (0, None); js = set(J)
held = lambda f, b: random.Random(f"{f} {b} steps v1").random() < 0.1                 # the design's own draw (twins.py)
T = {}                                                                                 # part -> {view: parts q whose plain answers are what p gives in that view}
for s in of:
    plain = collections.defaultdict(list); [plain[v[NONE]].append(n) for n, v in of[s].items() if v[NONE]]
    T[s] = {n: {v: plain.get(k, []) for v, k in d.items() if k} for n, d in of[s].items()}
    un = [n for n in of[s] if not of[s][n][NONE]]; print(s, "parts", len(of[s]), "with fewer than 15 answers on the probes", len(un))
    tw = {n: {q for v in T[s][n].values() for q in v if q != n} for n in T[s]}; exact = {n: {q for q in T[s][n].get(NONE, []) if q != n} for n in T[s]}
    root = {n: n for n in T[s]}
    def find(x):
        while root[x] != x: x = root[x]
        return x
    for n in tw:
        for q in tw[n]: root[find(n)] = find(q)
    g = collections.Counter(find(n) for n in root); print("  a view-twin among the others:", sum(bool(v) for v in tw.values()), "| the same without a view:", sum(bool(v) for v in exact.values()), "| different parts up to view", len(g), "largest groups", g.most_common(6))
    many = 20 if s == "choice" else 15; names = sorted(T[s]); ex = [sum(bool(tw[n] - set(d)) for n in d) for d in (random.Random(i).sample(names, many) for i in range(2000))]; print(f"  of {many} drawn as 'new', with a practised view-twin: mean {st.mean(ex):.1f}, 5 to 95% {sorted(ex)[100]} to {sorted(ex)[1900]}")
back = [k for k in J if held(*k)]; n = exact = view = 0; which = []
for f, b in back:
    got = {(f1, b1) for v in T["choice"][f].keys() & T["act"][b].keys() for f1 in T["choice"][f][v] for b1 in T["act"][b][v] if (f1, b1) != (f, b) and (f1, b1) in js and not held(f1, b1)}
    e = {(f1, b1) for f1 in T["choice"][f].get(NONE, []) for b1 in T["act"][b].get(NONE, []) if (f1, b1) != (f, b) and (f1, b1) in js and not held(f1, b1)}
    view += bool(got); exact += bool(e); which += [(f, b)] if got else []
print("kept-back joinings", len(back), "| both parts have an exact practised twin", exact, "| the joining is a practised one in another view", view, f"= {100 * view / len(back):.0f}%"); print(collections.Counter(b for _, b in which).most_common(25))
