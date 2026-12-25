"""What does a library hold when every program of it is really run, not only the 40 that look most like a reading? And how many of the nearest must a search try?   run.sh <run> <GPU> cover.py [bank pairs] [--out folder]     Writes cover-<run>.json"""
from trained import *
from library_bank import Pairs
a = arguments(__doc__, many=(250, "pairs of the 22 kinds")); t0 = time.time(); e = Run(a.run, 20000); s = Pairs(e); s.turned(True, 8), s.banked(True, 8); test = s.turned(False, 8); bank = s.banked(False, 4); test += random.Random(8).sample(bank, min(a.many, len(bank)))
L = library(e.tag, a.out, "library_bank"); name = lambda o: group(o[1]) if o[0] == "simple" else "bank"; kind = np.array([name(x[3]) for x in test])  # noqa: E731
mine = e.programs_of([{"input": x[1], "output": x[2]} for x in test], short=False); ok = e.check([(*x[1:3], p) for x in test for p in L])[0].reshape(len(test), len(L)); W, X = np.stack([e.look(p) for p in L]), np.stack([e.look(p) for p in mine])
hit = np.take_along_axis(ok, np.argsort(-(X @ W.T), 1, kind="stable"), 1); some = ok.any(1); res = {"run": e.tag, "library": len(L), "pairs": len(test)}
for k in (*GROUPS, "bank"):
    m = kind == k; res[k] = {"pairs": int(m.sum()), "some program gives the pair %": round(100 * float(some[m].mean()), 1), "of these, one among the nearest n, %": {n: round(100 * float(hit[m & some][:, :n].any(1).mean()), 1) for n in (1, 2, 4, 6, 8, 12, 16, 24, 40)} if (m & some).any() else None}
    if k != "bank":
        by = collections.defaultdict(list)
        for i in np.flatnonzero(m): by[test[i][3]].append(i)
        have = {o: int((ok[v].mean(0) >= .8).sum()) for o, v in by.items() if len(v) >= 2}; res[k] |= {"operations asked at least twice": len(have), "with a library program that does them on 80%": sum(v > 0 for v in have.values()), "with exactly one": sum(v == 1 for v in have.values()), "none for": [str(o[1]) for o, v in have.items() if not v]}
both = np.array([o[1][0] == "exchange" and {o[1][1], o[1][2]} <= {c for r in x for c in r} if o[0] == "simple" else False for _, x, _, o in test]); ex = kind == GROUPS[0]
res["exchange, some library program gives the pair %"] = {"the grid has both colours": [round(100 * float(some[ex & both].mean()), 1), int((ex & both).sum())], "it has one, so painting one colour with another gives the same": [round(100 * float(some[ex & ~both].mean()), 1), int((ex & ~both).sum())]}
print(json.dumps(res, indent=1), round(time.time() - t0), "s"); (a.out / f"cover-{e.tag}.json").write_text(json.dumps(res, indent=1))
