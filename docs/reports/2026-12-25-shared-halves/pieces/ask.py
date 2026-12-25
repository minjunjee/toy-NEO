"""ask.py <checkpoint> <out name> [search]     the plan's exam (out/exam.pkl) asked of a finished checkpoint. No training. GPU by UUID in $GPU, at most $GIB (5.5) GiB. -> out/<name>.ask.json, out/<name>.search.pkl
Model, batches and the one-pass test of a marking are those of the finished trial (shared_halves/net.py, copied); a program is always shown as its one pair, which gives the same six codes."""
import json, os, pickle, sys, time, random, collections
sys.dont_write_bytecode = True; HERE = os.path.dirname(os.path.abspath(__file__)); S = "/tmp/claude-1005/-home-minjun-dev-probefree-darkhole-/6fc75ba4-ff2e-53f3-9940-d34b112b8298/scratchpad"
src = open(S + "/shared_halves/net.py").read().replace("GPU-37da427c-e23c-7d0f-9283-075083ce9ac9", os.environ["GPU"]); os.environ.setdefault("GIB", "5.5")
G = dict(__name__="net", __file__=S + "/shared_halves/net.py"); exec(compile(src, "net.py", "exec"), G); globals().update({k: G[k] for k in ("np", "torch", "load", "ask", "pack", "gpu", "amp", "Exam", "rate", "EMPTY", "START")})
ck, NAME = sys.argv[1:3]; SEARCH = "search" in sys.argv[3:]; T0 = time.time(); X = pickle.load(open(HERE + "/out/exam.pkl", "rb")); ck = START if ck == "start" else ck
m, _ = load(ck); m.eval(); ex = Exam(m, int(os.environ.get("CAP", 16000))); R = {}
C = lambda x, w, *_: dict(input=x, output=w); A = lambda x, w, y: dict(beside=x, input=w, output=y); B = lambda x, w, y: dict(beside=x, input=y, output=w); W = lambda x, w, y: dict(input=x, output=y); bare = lambda p: {k: v for k, v in p.items() if k != "output"}  # noqa: E731
def say(k, v): R[k] = v; print(k, json.dumps(v)[:1500], round(time.time() - T0), "s", round(torch.cuda.max_memory_reserved() / 2**30, 2), "GiB", flush=True); json.dump(dict(checkpoint=ck, rows=R), open(f"{HERE}/out/{NAME}.ask.json", "w"), indent=1)
def judge(todo):
    """(log probability of the whole answer, is every most likely token the true one)"""
    qs = [dict(ask(*t), at=i) for i, t in enumerate(todo)]; out = [None] * len(todo)
    for t in ex.batches(qs):
        r, cu = ex.forward(t); z = r["logits"]; at = torch.cat([torch.arange(l + q["sep"], l + len(q["tokens"]) - 1) for q, l in zip(t, cu)]).cuda(); goal = torch.cat([q["tokens"][q["sep"] + 1:] for q in t]).cuda(); s = z.index_select(0, at).float(); lp = torch.log_softmax(s, -1).gather(1, goal[:, None])[:, 0]; ok = s.argmax(-1) == goal
        n = [len(q["tokens"]) - 1 - q["sep"] for q in t]; k = torch.repeat_interleave(torch.arange(len(t)), torch.tensor(n)).cuda(); L = torch.zeros(len(t), device="cuda").index_add_(0, k, lp).tolist(); O = torch.zeros(len(t), device="cuda").index_add_(0, k, (~ok).float()).tolist()
        for q, a, b in zip(t, L, O): out[q["at"]] = (a, b == 0)
    return out
right = lambda todo: [o for _, o in judge(todo)]  # noqa: E731
# 1, 2: one half alone, three pairs shown; and with another piece's examples
rnd = random.Random("other piece"); L = [(f, q) for f, n, v in X["alone"] for q in v]
for form in ("choice", "act"):
    Q = [q for f, q in L if f == form]; oth = [rnd.choice([z for z in Q if z["piece"] != q["piece"]]) for q in Q]
    if form == "choice": run = lambda sh: ex.marks([([C(*p) for p in s], dict(input=q["asked"][0]), q["asked"][0]) for s, q in zip(sh, Q)], [q["asked"][1] for q in Q])  # noqa: E731
    else: run = lambda sh: right([([A(*p) for p in s], A(*q["asked"])) for s, q in zip(sh, Q)])  # noqa: E731
    ok, bad = run([q["shown"] for q in Q]), run([q["shown"] for q in oth]); per = collections.defaultdict(lambda: [0, 0, 0])
    for q, a, b in zip(Q, ok, bad): per[q["piece"]][0] += a; per[q["piece"]][1] += b; per[q["piece"]][2] += 1
    say(form + " alone, each piece [right, right with another piece's examples, asked]", per)
# 3: one fixed program for a piece
H = X["fixed"]; PROG = {}; per = {}
def one(todo, form): return ex.marks([([C(*d)], dict(input=r[0]), r[0]) for d, r in todo], [r[1] for _, r in todo]) if form == "choice" else right([([A(*d)], A(*r)) for d, r in todo])
for form in ("choice", "act"):
    Q = [q for q in H if q["form"] == form]; keys = [(i, c, k) for i, q in enumerate(Q) for c in range(len(q["cand"])) for k in range(len(q["sel"]))]; ok = dict(zip(keys, one([(Q[i]["cand"][c], Q[i]["sel"][k]) for i, c, k in keys], form)))
    best = [max(range(len(q["cand"])), key=lambda c: (sum(ok[i, c, k] for k in range(len(q["sel"]))), -c)) for i, q in enumerate(Q)]; keys = [(i, k) for i, q in enumerate(Q) for k in range(len(q["test"]))]; t = dict(zip(keys, one([(Q[i]["cand"][best[i]], Q[i]["test"][k]) for i, k in keys], form)))
    for i, q in enumerate(Q): PROG[form, q["n"]] = q["cand"][best[i]]; per.setdefault(q["id"], {})[str(q["told"])] = round(float(np.mean([t[i, k] for k in range(len(q["test"]))])), 3)
say("one fixed program for each piece, right on new pictures of other tasks", per); mean = {k: float(np.mean(list(v.values()))) for k, v in per.items()}; say("pieces at 80% or more, of 24", [sum(v >= .8 for v in mean.values()), {k: round(v, 2) for k, v in mean.items()}])
# 4: a choice and then an act
Q = X["rules"]; n = range(len(Q)); w = ex.marks([([C(*p) for p in q["by_choice"]], dict(input=q["asked"][0]), q["asked"][0]) for q in Q]); both = right([([A(*p) for p in q["by_act"]], A(q["asked"][0], v, q["asked"][2])) for q, v in zip(Q, w)]); go = right([([W(*p) for p in q["own"]], W(*q["asked"])) for q in Q])
b = ex.marks([([B(*Q[(i + 101) % len(Q)]["own"][0])], bare(B(*p)), p[0]) for i, q in enumerate(Q) for p in q["own"]]); T_ = lambda i, k: Q[i]["asked"] if k == 3 else Q[i]["own"][k]; read = [[[p[0], b[3 * i + k], p[2]] for k, p in enumerate(q["own"])] for i, q in enumerate(Q)]; keys = [(i, k) for i in n for k in range(4)]  # noqa: E731
w2 = ex.marks([([C(*p[:2]) for p in read[i]], dict(input=T_(i, 3)[0]), T_(i, 3)[0]) for i in n]); two = right([([A(*p) for p in read[i]], A(T_(i, 3)[0], w2[i], T_(i, 3)[2])) for i in n])
rows = [dict(pair=list(q["pair"]), told=q["told"], exam=q["exam"], choice_shown_by_others=v == q["asked"][1], both_shown_by_others=o, in_one_go=g_, marks_read_between=sum(b[3 * i + k] == q["own"][k][1] for k in range(3)), marks_read_then_two_steps=t) for i, (q, v, o, g_, t) in enumerate(zip(Q, w, both, go, two))]
say("rules of two pieces, sums over the exam's pairs", {k: [sum(r[k] for r in rows if r["exam"]), sum(r["exam"] for r in rows)] for k in ("choice_shown_by_others", "both_shown_by_others", "in_one_go", "marks_read_then_two_steps")}); R["rules"] = rows; json.dump(dict(checkpoint=ck, rows=R), open(f"{HERE}/out/{NAME}.ask.json", "w"), indent=1)
if SEARCH:
    use = [i for i in n if Q[i]["exam"] or Q[i]["pair"][1] in ("general 2", "general 4", "general 5", "general 14")]; CH, AC = [q["n"] for q in H if q["form"] == "choice"], [(q["n"], q["id"], q["told"]) for q in H if q["form"] == "act"]
    if os.environ.get("ONLYKNOWN"):          # a small search: only the pieces that this model practised, only the pairs made of them
        z = json.loads(os.environ["KNOWN"]); nm = {q["n"]: q["id"] for q in H if q["form"] == "choice"}; CH = [c for c in CH if nm[c] in z[0]]; AC = [a for a in AC if a[1] in z[1]]; use = [i for i in use if Q[i]["pair"][0] in z[0] and Q[i]["pair"][1] in z[1]]
    keys = [(i, c, k) for i in use for c in CH for k in range(4)]; mk = dict(zip(keys, ex.marks([([C(*PROG["choice", c])], dict(input=T_(i, k)[0]), T_(i, k)[0]) for i, c, k in keys]))); print("marks written", len(keys), round(time.time() - T0), "s", flush=True)
    NUM = "ZERO ONE TWO THREE FOUR FIVE SIX SEVEN EIGHT NINE".split(); score = {}; todo, where = [], []
    for i in use:
        seen = {}; cols = {NUM[v] for p in Q[i]["own"] for r in p[2] for v in r}
        for c in CH: seen.setdefault(repr([mk[i, c, k] for k in range(4)]), []).append(c)
        for cs in seen.values():
            if any(all(v == EMPTY for r in mk[i, cs[0], k] for v in r) for k in range(3)): continue            # it chooses nothing somewhere
            for a, id_, told in AC:
                if told in NUM and told not in cols: continue
                for k in range(3): p = Q[i]["own"][k]; todo.append(([A(*PROG["act", a])], A(p[0], mk[i, cs[0], k], p[2]))); where.append((i, cs, a))
    print("act questions", len(todo), round(time.time() - T0), "s", flush=True); t1 = time.time(); res = []
    for s in range(0, len(todo), 20000): res += judge(todo[s: s + 20000]); print(s, round(time.time() - t1), "s", flush=True)
    for (i, cs, a), (lp, ok) in zip(where, res):
        for c in cs: v = score.setdefault((i, c, a), [0.0, 0]); v[0] += lp; v[1] += ok
    pickle.dump(dict(score=score, use=use, marks={k: v for k, v in mk.items() if k[2] == 3}, prog=PROG, acts=AC, choices=CH, mean=mean), open(f"{HERE}/out/{NAME}.search.pkl", "wb")); ids = {q["n"]: q["id"] for q in H if q["form"] == "choice" and q["n"] in CH}; aid = {a: d for a, d, _ in AC}
    def answer(cset, aset, by):
        """for every question: the pair of programs kept, and is its answer on the asked picture right"""
        out = {}; jobs = []
        for i in use:
            v = [(by(s), c, a) for (j, c, a), s in SC[i] if ids[c] in cset and aid[a] in aset]
            if v: _, c, a = max(v, key=lambda z: z[0]); jobs.append((i, c, a))
        ok = right([([A(*PROG["act", a])], A(Q[i]["asked"][0], mk[i, c, 3], Q[i]["asked"][2])) for i, c, a in jobs])
        for (i, c, a), o in zip(jobs, ok): out[i] = (ids[c], aid[a], o, mk[i, c, 3] == Q[i]["asked"][1])
        return out
    SC = collections.defaultdict(list); [SC[k[0]].append((k, s)) for k, s in score.items()]; sets = {"all 24": (set(ids.values()), set(aid.values()))}; sets["the pieces with a working program"] = ({c for c in ids.values() if mean[c] >= .8}, {a for a in aid.values() if mean[a] >= .8})
    if os.environ.get("KNOWN"): z = json.loads(os.environ["KNOWN"]); sets["practised by this model"] = (set(z[0]), set(z[1]))
    for name, (cs, as_) in sets.items():
        for how, by in (("likeliest", lambda s: s[0]), ("most right, then likeliest", lambda s: (s[1], s[0]))):
            o = answer(cs, as_, by)
            for i, v in o.items(): rows[i][f"search over {name}, {how}"] = [v[0], v[1], bool(v[2])]
            for lab, sel in (("exam pairs", [i for i in use if Q[i]["exam"]]), ("exam pairs with both pieces in the set", [i for i in use if Q[i]["exam"] and Q[i]["pair"][0] in cs and Q[i]["pair"][1] in as_]), ("other pairs with both pieces in the set", [i for i in use if not Q[i]["exam"] and Q[i]["pair"][0] in cs and Q[i]["pair"][1] in as_])):
                sel_ = [i for i in sel if i in o]; say(f"search over {name}, {how}: {lab}", rate([o[i][2] for i in sel_], [str(Q[i]["pair"]) for i in sel_]) if sel_ else None)
    json.dump(dict(checkpoint=ck, rows=R), open(f"{HERE}/out/{NAME}.ask.json", "w"), indent=1)
print("done", round(time.time() - T0), "s", round(torch.cuda.max_memory_reserved() / 2**30, 2), "GiB")
