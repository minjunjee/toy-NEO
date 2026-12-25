"""arc_tasks.py <checkpoint> <out name>     do two shared codes write an ARC task? For the training tasks that two halves of A can write: each half has ONE fixed program, read from one picture of a task outside this list and chosen on 8 others;
choice program, then act program on the marks the model itself wrote, on 12 of the task's own RE-ARC pairs. The list is known (by the count); no search. Beside it: the same from three of the task's own pairs, both ways of asking."""
from net import *
ck, NAME = sys.argv[1:3]; Z = pickle.load(open(HERE + "/made/arc.pkl", "rb")); m, _ = load(ck); m.eval(); ex = Exam(m); C = lambda x, w, *_: dict(input=x, output=w); A = lambda x, w, y: dict(beside=x, input=w, output=y)  # noqa: E731
P = {}; sc = {}
for (side, h), v in Z["halves"].items():
    cand, sel = v[:8], v[8:]; todo = [(d, s) for d in cand for s in sel]; ok = ex.marks([([C(*d)], dict(input=s[0]), s[0]) for d, s in todo], [s[1] for _, s in todo]) if side == "choice" else ex.right([([A(*d)], A(*s)) for d, s in todo])
    s = [sum(ok[i * len(sel): (i + 1) * len(sel)]) for i in range(len(cand))]; b = max(range(len(cand)), key=lambda i: (s[i], -i)); P[side, h] = cand[b]; sc[side, h] = s[b] / len(sel)
res = {}
for t, ways in Z["tasks"].items():
    best = None
    for c, b, rows in ways:
        w = ex.marks([([C(*P["choice", c])], dict(input=r[0]), r[0]) for r in rows]); ok = ex.right([([A(*P["act", b])], A(r[0], q, r[2])) for r, q in zip(rows, w)]); mk = [q == r[1] for q, r in zip(w, rows)]
        v = dict(way=[str(c), str(b)], both=round(float(np.mean(ok)), 2), marks=round(float(np.mean(mk)), 2), programs_alone=[sc["choice", c], sc["act", b]]); best = v if best is None or v["both"] > best["both"] else best
    rows = ways[0][2]; one = ex.right([([dict(input=r[0], output=r[2]) for r in rows[:3]], dict(input=r[0], output=r[2])) for r in rows[3:]]); best["in one go from three own pairs"] = round(float(np.mean(one)), 2); res[t] = best
print(json.dumps(res, indent=0)); print("tasks", len(res), "| two fixed shared programs right on 80% of the task's pictures", sum(v["both"] >= .8 for v in res.values()), "on half", sum(v["both"] >= .5 for v in res.values()), "| in one go from its own pairs, 80%", sum(v["in one go from three own pairs"] >= .8 for v in res.values()), "half", sum(v["in one go from three own pairs"] >= .5 for v in res.values()))
json.dump(res, open(f"{HERE}/out/{NAME}.arc.json", "w"), indent=1)
