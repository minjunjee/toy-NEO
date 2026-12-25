from an import *; import a4
core = a4.core; K = ["plain", "six", "replaced", "added"]; fresh = {k: np.load(C / f"out/views80-{FULL[k]}-e330.npy").sum(1) for k in K if (C / f"out/views80-{FULL[k]}-e330.npy").exists()}
L = {k: {e: by_task(load(k, e)["right"], "loo") for e in (50, 100, 200, 300, 330)} for k in K}; S = {k: core.score(core.BEST[k]) for k in K}
qi = {}
for i, q in enumerate(a4.QT): qi.setdefault(q[0], []).append(i)
n = 0
for t, name in enumerate(core.T):
    if len(qi[name]) != 1 or not (S["plain"][t] == S["six"][t] == 1 and S["added"][t] == S["replaced"][t] == 0): continue
    if not (L["plain"][330][t] > L["added"][330][t] and L["plain"][200][t] > L["added"][200][t]): continue
    i = qi[name][0]; old = {k: sum(x[0] for x in core.answers(core.BEST[k])[a4.QT[i]] if x[1]) for k in K}
    print(name, "stored", old, "fresh", {k: int(v[i]) for k, v in fresh.items()}, "LOO", {k: [round(100 * L[k][e][t]) for e in L[k]] for k in K}); n += 1
print(n, "tasks; won by both plain, lost by both practised:", sum(S["plain"][t] == S["six"][t] == 1 and S["added"][t] == S["replaced"][t] == 0 for t in range(400)))
