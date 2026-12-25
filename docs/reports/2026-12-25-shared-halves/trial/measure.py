"""measure.py <checkpoint> <out name> <parts, e.g. AB or ABR>     everything the arms are compared on, on pictures never trained on, whole answer right, three pairs shown. Writes out/<name>.measure.json
 rows  1 choice alone   2 act alone on true marks   3 both in a row, a pairing never met, shown by other rules   4 the same from the rule's own three pairs (every reading tried, the one that reproduces most of the shown pairs kept)
 5 one fixed program of a half: the program of ONE pair, chosen among 8 on 8 training pictures, on 20 exam pictures of other tasks; and on the pictures of the ARC tasks that use the half"""
import collections, random
from net import *
ck, NAME, PARTS = sys.argv[1:4]; T0 = time.time(); Z = pickle.load(open(HERE + "/made/exam.pkl", "rb")); X, F = Z["alone"], Z["fixed"]; m, _ = load(ck); m.eval(); ex = Exam(m); info = json.load(open(HERE + "/made/arms.json"))["parts"]; R = {}
C = lambda x, w: dict(input=x, output=w); A = lambda x, w, y: dict(beside=x, input=w, output=y); B = lambda x, w, y: dict(beside=x, input=y, output=w); W = lambda x, w, y: dict(input=x, output=y)  # noqa: E731
say = lambda k, v: (R.__setitem__(k, v), print(k, json.dumps(v), round(time.time() - T0), "s", flush=True), json.dump(dict(checkpoint=ck, rows=R), open(f"{HERE}/out/{NAME}.measure.json", "w"), indent=1))  # noqa: E731
raw = halves_alone(ex, X, PARTS)
for a, h in raw.items():
    for f, (ok, cls) in h.items():
        q = X[a, f]; v = dict(all=rate(ok, cls)); I = [info[f][z["half"]] for z in q]; v["by lines"] = {n: rate([o for o, i in zip(ok, I) if lo <= i["lines"] <= hi], [c for c, i in zip(cls, I) if lo <= i["lines"] <= hi]) for n, lo, hi in (("1-2", 1, 2), ("3-4", 3, 4), ("5-8", 5, 8))}
        v["practised by the bank in another form"] = {str(b): rate([o for o, i in zip(ok, I) if ("in the bank as" in i) == b], [c for c, i in zip(cls, I) if ("in the bank as" in i) == b]) for b in (True, False)}
        if f == "act": v["only paints"] = {str(b): rate([o for o, i in zip(ok, I) if bool(i.get("paints")) == b], [c for c, i in zip(cls, I) if bool(i.get("paints")) == b]) for b in (True, False)}
        g = collections.defaultdict(list); [g[z["half"]].append(o) for z, o in zip(q, ok)]; v["each half"] = {k: [sum(x), len(x)] for k, x in g.items()}; say(f"{a} {f} alone", v)
for a in [a for a in PARTS if (a, "row") in X]:
    Q = X[a, "row"]; n = range(len(Q)); x = [q["asked"][0] for q in Q]; J = [tuple(q["cls"]) for q in Q]; by_c = [[C(*p) for p in q["by_choice"]] for q in Q]; by_a = [[A(*p) for p in q["by_act"]] for q in Q]
    w = ex.marks([(by_c[i], dict(input=x[i]), x[i]) for i in n]); c = [w[i] == Q[i]["asked"][1] for i in n]; t = ex.right([(by_a[i], A(*Q[i]["asked"])) for i in n]); both = ex.right([(by_a[i], A(x[i], w[i], Q[i]["asked"][2])) for i in n])
    r = random.Random("other act"); o = [r.choice([k for k in n if Q[k]["cls"][1] != Q[i]["cls"][1]]) for i in n]; bad = ex.right([(by_a[o[i]], A(x[i], w[i], Q[i]["asked"][2])) for i in n]); one = ex.right([(by_c[i][:2] + by_a[i][:2], W(*Q[i]["asked"])) for i in n])
    say(f"{a} never met, shown by other rules", {"the choice": rate(c, J), "the act on true marks": rate(t, J), "both in a row": rate(both, J), "both in a row with another act's program": rate(bad, J), "in one go, told the same (never practised here)": rate(one, J)})
    b = ex.marks([([B(*q["unrelated"])], bare(B(*p)), p[0]) for q in Q for p in q["own"]]); between = [b[3 * i + k] == Q[i]["own"][k][1] for i in n for k in range(3)]
    T = lambda i, k: Q[i]["asked"] if k == 3 else Q[i]["own"][k]; keys = [(i, s, k) for i in n for s in range(4) for k in range(4)]; read = [[[p[0], b[3 * i + k], p[2]] for k, p in enumerate(Q[i]["own"])] for i in n]; of = lambda v, s: v if s == 0 else [v[s - 1]]  # noqa: E731
    w2 = ex.marks([([C(*p[:2]) for p in of(read[i], s)], dict(input=T(i, k)[0]), T(i, k)[0]) for i, s, k in keys]); two = dict(zip(keys, ex.right([([A(*p) for p in of(read[i], s)], A(T(i, k)[0], z, T(i, k)[2])) for (i, s, k), z in zip(keys, w2)])))
    go = dict(zip(keys, ex.right([([W(*p) for p in of(Q[i]["own"], s)], W(*T(i, k))) for i, s, k in keys]))); res = {"marks of an own pair, read between picture and answer": rate(between, [j for j in J for _ in range(3)])}
    for name, S in (("two steps", two), ("in one go", go)):
        score = [[sum(S[i, s, k] for k in range(3)) for s in range(4)] for i in n]; kept = [S[i, max(range(4), key=lambda s: (score[i][s], -s)), 3] for i in n]; e = [i for i in n if Q[i]["own_settled"]]
        res[name] = rate(kept, J); res[name + ", where the own pairs settle it"] = rate([kept[i] for i in e], [J[i] for i in e]); d = [i for i in n if max(score[i]) == 3]; res[name + ", where all three shown pairs came out"] = [sum(kept[i] for i in d), len(d)]
    say(f"{a} never met, from the rule's own pairs", res)
for a in [a for a in PARTS if a in F]:
    for form in ("choice", "act"):
        H = [q for q in F[a] if q["form"] == form]
        def run(todo):
            """todo: (demonstration, row) -> right"""
            if form == "choice": return ex.marks([([C(*d)], dict(input=r[0]), r[0]) for d, r in todo], [r[1] for _, r in todo])
            return ex.right([([A(*d)], A(*r)) for d, r in todo])
        keys = [(h, c, k) for h, q in enumerate(H) for c in range(len(q["cand"])) for k in range(len(q["sel"]))]; ok = dict(zip(keys, run([(H[h]["cand"][c], H[h]["sel"][k]) for h, c, k in keys])))
        best = [max(range(len(q["cand"])), key=lambda c: (sum(ok[h, c, k] for k in range(len(q["sel"]))), -c)) for h, q in enumerate(H)]; keys = [(h, k) for h, q in enumerate(H) for k in range(len(q["test"]))]; t = run([(H[h]["cand"][best[h]], H[h]["test"][k]) for h, k in keys]); g = collections.defaultdict(list); [g[h].append(o) for (h, _), o in zip(keys, t)]
        r = random.Random("other half"); oth = [r.choice([k for k in range(len(H)) if H[k]["cls"] != H[h]["cls"]]) for h in range(len(H))]; bad = run([(H[oth[h]]["cand"][best[oth[h]]], H[h]["test"][k]) for h, k in keys])
        share = [float(np.mean(g[h])) for h in range(len(H))]; cl = [q["cls"] for q in H]; hk = [(h, u, k) for h, q in enumerate(H) for u in q["home"] for k in range(len(q["home"][u]))]; hv = run([(H[h]["cand"][best[h]], H[h]["home"][u][k]) for h, u, k in hk]) if hk else []; hg = collections.defaultdict(list); [hg[h, u].append(o) for (h, u, _), o in zip(hk, hv)]
        good = {k for k, v in hg.items() if np.mean(v) >= .8}; per = collections.Counter(h for h, _ in good); say(f"{a} one fixed program, {form}", {"halves": len(H), "right on 80% of other tasks' pictures": rate([s >= .8 for s in share], cl), "right on 50%": rate([s >= .5 for s in share], cl), "pictures": rate(t, [cl[h] for h, _ in keys]), "another half's program": rate(bad, [cl[h] for h, _ in keys]),
            "on the pictures of the ARC tasks that use the half: task and half together, 80% right": [len(good), len(hg)], "ARC tasks where it is": len({u for _, u in good}), "of": len({u for _, u in hg}), "halves whose program does it in two or more of the ARC tasks that use it": [sum(v > 1 for v in per.values()), len({h for h, _ in hg if len({u for x, u in hg if x == h}) > 1})], "each half": {H[h]["half"]: [round(s, 2), {u: round(float(np.mean(v)), 2) for (x, u), v in hg.items() if x == h}] for h, s in enumerate(share)}})
print("done", round(time.time() - T0), "s", round(torch.cuda.max_memory_reserved() / 2**30, 2), "GiB")
