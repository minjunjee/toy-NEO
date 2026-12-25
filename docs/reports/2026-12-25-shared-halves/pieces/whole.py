"""whole.py <checkpoint> <out name>     the training tasks that one choice and one act of the plan write (reach/out/training_sets.json, the ones beyond the old operations): does the MODEL write them with its fixed programs?
From three own pairs every pair of programs is run, the likeliest kept, and asked on eight other own pictures; twice for each task. Pictures are the new ones of out/table.pkl. The programs are chosen as in ask.py, never on these tasks' answers."""
import sys; NAME_ = sys.argv[2]; src_ = open("ask.py").read().split("\n"); a_ = next(i for i, l in enumerate(src_) if l.startswith("# 1, 2:")); b_ = next(i for i, l in enumerate(src_) if l.startswith("# 3:")); c_ = next(i for i, l in enumerate(src_) if l.startswith("# 4:")); sys.argv = ["ask.py", sys.argv[1], NAME_ + ".whole"]
exec(compile("\n".join(src_[:a_] + src_[b_:c_]), "ask.py", "exec"))
import pieces as P                                                                       # noqa: E402
tab = collections.defaultdict(set); [tab[r["task"]].add(r["x"]) for r in pickle.load(open("out/table.pkl", "rb"))]; s_ = json.load(open("reach/out/training_sets.json")); names = sorted(set(s_["one"]) - set(s_["base"])); jobs = []
for t in names:
    v = [(x, y) for x, y in P.M.pictures(t) if x in tab[t]]; r = random.Random("whole " + t); r.shuffle(v); g = lambda z: [list(q) for q in z]; v = [(g(x), g(y)) for x, y in v if len(x) * len(x[0]) + len(y) * len(y[0]) <= 420]
    for k in range(2):
        if len(v) >= 3 * k + 11: jobs.append((t, v[3 * k: 3 * k + 3], [p for i, p in enumerate(v) if not 3 * k <= i < 3 * k + 3][:8]))
print("sets of demonstrations", len(jobs), "tasks", len({t for t, *_ in jobs}), "of", len(names), flush=True)
CH, AC = [q["n"] for q in H if q["form"] == "choice"], [(q["n"], q["id"], q["told"]) for q in H if q["form"] == "act"]; NUM = "ZERO ONE TWO THREE FOUR FIVE SIX SEVEN EIGHT NINE".split(); cid = {q["n"]: q["id"] for q in H if q["form"] == "choice"}
keys = [(j, c, k) for j, (t, o, z) in enumerate(jobs) for c in CH for k in range(3 + len(z))]; pic = lambda j, k: (jobs[j][1] + jobs[j][2])[k]; mk = dict(zip(keys, ex.marks([([C(*PROG["choice", c])], dict(input=pic(j, k)[0]), pic(j, k)[0]) for j, c, k in keys]))); todo, wh = [], []
for j, (t, o, z) in enumerate(jobs):
    cols = {NUM[v] for p in o for r in p[1] for v in r}
    for c in CH:
        if any(all(v == EMPTY for r in mk[j, c, k] for v in r) for k in range(3)): continue
        for a, i_, told in AC:
            if told in NUM and told not in cols: continue
            for k in range(3): todo.append(([A(*PROG["act", a])], A(o[k][0], mk[j, c, k], o[k][1]))); wh.append((j, c, a))
print("act questions", len(todo), round(time.time() - T0), "s", flush=True); sc = collections.defaultdict(lambda: [0.0, 0])
for q, (lp, ok) in zip(wh, judge(todo)): sc[q][0] += lp; sc[q][1] += ok
best = {j: max(((q, v) for q, v in sc.items() if q[0] == j), key=lambda z: z[1][0], default=None) for j in range(len(jobs))}; ask_ = [(j, k) for j, b in best.items() if b for k in range(len(jobs[j][2]))]; ok = dict(zip(ask_, right([([A(*PROG["act", best[j][0][2]])], A(jobs[j][2][k][0], mk[j, best[j][0][1], 3 + k], jobs[j][2][k][1])) for j, k in ask_]))); aid = {a: (i, t) for a, i, t in AC}; rows = []
for j, (t, o, z) in enumerate(jobs):
    b = best[j]; rows.append(dict(task=t, kept=b and [cid[b[0][1]], *aid[b[0][2]]], shown_right=b and b[1][1], right=sum(ok.get((j, k), False) for k in range(len(z))), asked=len(z)))
    print(rows[-1])
print("mean of pictures right", round(100 * sum(r["right"] / r["asked"] for r in rows) / len(rows), 1), "| sets with every asked picture right", sum(r["right"] == r["asked"] for r in rows), "of", len(rows), "| sets with 80% or more", sum(r["right"] >= .8 * r["asked"] for r in rows), "| all three shown right", sum(r["shown_right"] == 3 for r in rows)); json.dump(rows, open(f"out/{NAME_}.whole.json", "w"), indent=1); print("done", round(time.time() - T0), "s")
