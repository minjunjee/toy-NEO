"""What do the programs of a trial model stand for? No training. GPU 2, under 5.4 GiB.   meaning.py <model.pt> <out.json> <tests, e.g. fixed,colour,between,arc,closed>   (BOOK=none for the model without a codebook)
Right = every token of the answer, teacher forced: that is the same as "greedy writing gives exactly this answer"."""
import collections, os, pickle, random, sys, time, json
sys.dont_write_bytecode = True; A = os.path.dirname(os.path.abspath(__file__)); MODEL, OUT, TESTS = sys.argv[1:4]; sys.argv = ["trial.py", "list", "1", OUT]
src = open(A + "/trial.py").read().split('if os.environ.get("LOAD")')[0].split('if __name__ == "__main__" and CPU:'); src = src[0] + "import build, tinytransformer" + src[1].split("import build, tinytransformer")[1]; exec(src)
m.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in torch.load(MODEL, map_location="cuda").items()}); m.eval(); P = pickle.load(open(A + "/out/pre.pkl", "rb")); T1 = time.time(); told = {}; BOOK = "program.codes" in m.state_dict()
plain = lambda g: [[EMPTY if c == -1 else c for c in q] for q in g]                    # one view, the picture as it is
row = lambda x, w, y, k=("", ""), n=0: (*k, x, w, y, (str(k), n), False)               # noqa: E731
FORCE = [None]; keep_forward = m.program.forward
def forward(states):                                                                   # the usual program, but single codes can be exchanged (FORCE: pairs x 6, -1 = leave)
    got = keep_forward(states)
    if FORCE[0] is None: return got
    pr = m.program
    with torch.autocast("cuda", enabled=False):
        c = torch.where(FORCE[0] >= 0, FORCE[0], got[1 + 1]); v = torch.nn.functional.normalize(pr.codes.float(), dim=-1).index_select(0, c.flatten()).view(*c.shape, -1)
        step = torch.einsum("psc,scw->pw", v, pr.write.float())[:, None].expand(-1, pr.at_once, -1); read = torch.cat((pr.blank.float().expand(len(c), 1, pr.width), step), 1)
        return torch.nn.functional.rms_norm(read, (pr.width,)), got[1], c, got[3]
m.program.forward = forward
def answer(qs, cap=60000):
    order = sorted(range(len(qs)), key=lambda i: len(qs[i]["tokens"])); take = [[]]; programmer = m._programmer_codes; chosen = []
    def noted(*a, **k): got = programmer(*a, **k); chosen.append(got[1]["code_chosen"].cpu().numpy() if BOOK else None); return got
    m._programmer_codes = noted
    for i in order:
        if sum(len(qs[z]["tokens"]) for z in take[-1]) + len(qs[i]["tokens"]) > cap: take.append([])
        take[-1].append(i)
    for t in take:
        b, cu = packed([qs[i] for i in t]); chosen.clear(); f = [z for i in t for z in qs[i].get("force", [[-1] * 6] * qs[i]["pairs"])]; FORCE[0] = torch.tensor(f).cuda() if any(v >= 0 for z in f for v in z) else None
        with torch.no_grad(), amp(): best = m(**b)["logits"].argmax(-1).cpu()
        at = 0
        for i, l in zip(t, cu):
            q = qs[i]; q["ok"] = bool((best[l + q["sep"]:l + len(q["tokens"]) - 1] == q["tokens"][q["sep"] + 1:]).all())
            if BOOK: q["codes"] = [list(map(int, z)) for z in chosen[0].reshape(-1, 6)[at: at + q["pairs"]]]
            at += q["pairs"]
    m._programmer_codes = programmer; FORCE[0] = None; return qs
rate = lambda v: [round(100 * float(np.mean(v)), 1), len(v)] if len(v) else [None, 0]  # noqa: E731
same = lambda a, b: float(np.mean([p == q for p, q in zip(a, b)]))                      # noqa: E731
def say(name, v): told[name] = v; print(name, json.dumps(v, default=float), round(time.time() - T1), "s", flush=True); json.dump(told, open(OUT, "w"), indent=1, default=float)

if "fixed" in TESTS:                                                                    # does a part have ONE program that works? 8 single pairs a part, each used as the only program
    for s, form in ((0, "choice"), (1, "act")):
        qs = []; best = {}; names = sorted({k[s] for k in known}); test = {}
        for p in names:
            rng = random.Random(f"fixed {p}"); rows = [r for k in sorted(known) if k[s] == p for r in by[k]]; tr = [r for r in rows if not exam_input(r)]; ex = [r for r in rows if exam_input(r)]
            rng.shuffle(tr); rng.shuffle(ex); cand, sel, test[p] = tr[:8], tr[8:16], ex[:12]
            for c, d in enumerate(cand):
                for what, R_ in (("select", sel), ("test", test[p])): qs += [ask(form, [d], r, plain, part=p, cand=c, what=what) for r in R_ if r is not d]
        answer(qs); g = collections.defaultdict(list); [g[q["part"], q["cand"], q["what"]].append(q["ok"]) for q in qs]
        CAND = {p: [r for r in [r for k in sorted(known) if k[s] == p for r in by[k]] if not exam_input(r)] for p in names}; [random.Random(f"fixed {p}").shuffle(v) for p, v in CAND.items()]
        for p in names: best[p] = max(range(8), key=lambda c: (np.mean(g[p, c, "select"]) if g[p, c, "select"] else 0, -c))
        one = {p: float(np.mean(g[p, best[p], "test"])) for p in names if g[p, best[p], "test"]}; every = [float(np.mean(g[p, c, "test"])) for p in one for c in range(8) if g[p, c, "test"]]; top = {p: max(np.mean(g[p, c, "test"]) for c in range(8) if g[p, c, "test"]) for p in one}
        wrong = []; w = random.Random("wrong")
        for p in one: q = w.choice([o for o in one if o != p]); d = CAND[q][best[q]]; wrong += [ask(form, [d], r, plain, part=p) for r in test[p]]
        answer(wrong); v = {"parts": len(one), "one chosen program a part, right on new pictures": rate([q for p in one for q in g[p, best[p], "test"]]), "any single reading": round(100 * float(np.mean(every)), 1), "another part's program": rate([q["ok"] for q in wrong]),
            "parts whose one program is right on 80% / 50%": [sum(x >= .8 for x in one.values()), sum(x >= .5 for x in one.values())], "the best of 8 chosen after the fact, 80%": sum(x >= .8 for x in top.values())}
        if BOOK:
            cd = {(q["part"], q["cand"]): q["codes"][0] for q in qs}; pr = {p: [cd[p, c] for c in range(8)] for p in names if all((p, c) in cd for c in range(8))}; two = [(a, b) for p in pr for i, a in enumerate(pr[p]) for b in pr[p][:i]]; oth = [(pr[p][0], pr[q][1]) for p in pr for q in pr if p != q]
            v |= {"different programs in 8 readings of a part, mean": round(float(np.mean([len(set(map(tuple, x))) for x in pr.values()])), 1), "same code at a place, same part": round(100 * np.mean([same(*t) for t in two]), 1), "same at each place": [round(100 * float(np.mean([a[i] == b[i] for a, b in two]))) for i in range(6)], "same code at a place, other part": round(100 * np.mean([same(*t) for t in oth]), 1), "all six the same, same part": round(100 * np.mean([a == b for a, b in two]), 1)}
        say("one program a part, " + form, v); told["fixed rates " + form] = {p: [round(x, 2), K["text"][p].strip().split("\n")[-2][:60] if s else K["text"][p].strip().split("\n")[-1][:60]] for p, x in one.items()}

if "colour" in TESTS and BOOK:                                                         # 'paint what was chosen in colour c': is the colour a code of its own?
    rng = random.Random("colour"); src_ = [r for p in ("b970dd24f", "ba85aeff1", "bda07b7f2", "b05cf174c") for k in sorted(known) if k[1] == p for r in by[k] if not exam_input(r)]; rng.shuffle(src_); pics = src_[:24]
    paint = lambda r, c: row(r[2], r[3], tuple(tuple(c if q != -1 else p for p, q in zip(a, b)) for a, b in zip(r[2], r[3])), ("paint", c))  # noqa: E731
    fine = lambda r, c: paint(r, c)[4] != r[2]                                          # noqa: E731
    qs = [ask("act", [paint(pics[i], c)], paint(pics[(i + 7) % 24], c), plain, i=i, c=c) for i in range(24) for c in range(10) if fine(pics[i], c) and fine(pics[(i + 7) % 24], c)]; answer(qs); code = {(q["i"], q["c"]): q["codes"][0] for q in qs}
    v = {"paint in c, shown on one other picture": rate([q["ok"] for q in qs]), "the same without the four colours its programs name (1, 2, 3)": rate([q["ok"] for q in qs if q["c"] not in (1, 2, 3)])}
    pair_ = lambda f: [(a, b) for (i, c), a in code.items() for (k, d), b in code.items() if f(i, c, k, d)]  # noqa: E731
    for n, f in (("same colour, other picture", lambda i, c, k, d: i < k and c == d), ("other colour, same picture", lambda i, c, k, d: i == k and c < d), ("other colour, other picture", lambda i, c, k, d: i < k and c != d)):
        t = pair_(f); v["codes the same at a place: " + n] = [round(100 * float(np.mean([same(*z) for z in t])), 1), [round(100 * float(np.mean([a[p] == b[p] for a, b in t]))) for p in range(6)]]
    good = [q for q in qs if q["ok"]]; ex = []                                          # exchange codes one place at a time, and all but one
    for q in good[:120]:
        others = [d for d in range(10) if (q["i"], d) in code and d != q["c"] and next(z for z in qs if z["i"] == q["i"] and z["c"] == d)["ok"]]
        if not others: continue
        d = rng.choice(others); a, b = q["codes"][0], code[q["i"], d]
        for name, places in [(f"place {p + 1}", [p]) for p in range(6)] + [("all six", list(range(6)))]:
            force = [[b[p] if p in places else -1 for p in range(6)]]
            for want, c in (("now paints the other colour", d), ("still paints its own", q["c"])): ex.append(ask("act", [paint(pics[q["i"]], q["c"])], paint(pics[(q["i"] + 7) % 24], c), plain, force=force, name=name, want=want))
    answer(ex); v["codes of the other colour put in"] = {n: {w: rate([z["ok"] for z in ex if z["name"] == n and z["want"] == w]) for w in ("now paints the other colour", "still paints its own")} for n in dict.fromkeys(z["name"] for z in ex)}
    say("paint in a colour", v)

if "closed" in TESTS:                                                                  # a choice never practised: does the step write the marks of a PRACTISED choice instead?
    for g in ("new choice", "pairing never met"):
        qs = []; n = 0
        for k in JOIN[g]:
            for z, (r, ms) in enumerate(P["rivals"][k]):
                rng = random.Random(f"closed {k} {z}"); d = shown(rng, k, 0, 2, {r[5]}, False)
                if not d: continue
                see = view(rng); n += 1; true = tuple(map(tuple, r[3])); qs.append(ask("choice", d, r, see, n=n, what="true", k=k)); own = {f for f in ms.get(true, [])}
                for w, fs in ms.items():
                    if w != true: qs.append(ask("choice", d, (*r[:3], w, *r[4:]), see, n=n, what="other", k=k))
                c = tuple(tuple(q if q != z2 else -1 for q, z2 in zip(a, b)) for a, b in zip(r[2], r[4])) if len(r[2]) == len(r[4]) and len(r[2][0]) == len(r[4][0]) else None
        answer(qs); by_n = collections.defaultdict(dict); [by_n[q["n"]].__setitem__(q["what"], by_n[q["n"]].get(q["what"], False) or q["ok"]) for q in qs]
        say("choice step, " + g, {"questions": len(by_n), "writes the true marks": rate([v["true"] for v in by_n.values()]), "writes exactly the marks of a practised choice instead": rate([v.get("other", False) for v in by_n.values()])})

if "between" in TESTS or "arc" in TESTS:
    kn = [r for k in sorted(known) for r in by[k] if not exam_input(r)]; diff = lambda x, y: tuple(tuple(p if p != q else -1 for p, q in zip(a, b)) for a, b in zip(x, y)) if len(x) == len(y) and len(x[0]) == len(y[0]) else None  # noqa: E731
    blank = lambda w: w is None or all(q == -1 for a in w for q in a)                    # noqa: E731
if "between" in TESTS:                                                                 # what stands between: the rule's choice, or just the cells that change?
    for g in ("practised", "pairing never met", "new choice", "new act"):
        rng = random.Random("between " + g); rows = [r for k in JOIN[g] for r in by[k] if exam_input(r)]; rng.shuffle(rows); qs = []
        for n, r in enumerate(rows[:300]):
            d = rng.choice(kn); see = view(rng); c = diff(r[2], r[4]); true = tuple(map(tuple, r[3])); qs.append(ask("between", [d], r, see, n=n, what="true", eq=c == true, size=c is not None))
            if c is not None and c != true and not blank(c): qs.append(ask("between", [d], (*r[:3], c, *r[4:]), see, n=n, what="changed", eq=False, size=True))
        answer(qs); t = {q["n"]: q for q in qs if q["what"] == "true"}; c = {q["n"]: q["ok"] for q in qs if q["what"] == "changed"}
        say("what stands between, " + g, {"questions": len(t), "true marks written": rate([q["ok"] for q in t.values()]), "true marks ARE the changed cells": rate([q["ok"] for q in t.values() if q["eq"]]), "they are not, picture and answer of one size: true marks": rate([t[n]["ok"] for n in c]), "... changed cells written instead": rate(list(c.values())), "answer of another size: true marks": rate([q["ok"] for q in t.values() if not q["size"]])})

if "arc" in TESTS:                                                                     # ARC training tasks themselves, which the trial never asked for marks
    ARC = {t: v for t, v in P["arc"].items() if len(v) >= 12}; rng = random.Random("arc"); qs = []
    for t, v in ARC.items():
        for i in range(4):
            r, d, see = v[i], rng.choice(kn), view(rng); alts = {}; [alts.setdefault(w, []).append(n) for n, w in [("changed", r["changed"]), ("ground", r["ground"])] + [("cut", w) for w in r["cuts"].values()] if not blank(w) and w != r["x"]]
            qs += [ask("between", [d], row(r["x"], w, r["y"]), see, t=t, i=i, what=n) for w, n in alts.items()]
    answer(qs); hit = collections.defaultdict(list); [hit[q["t"], q["i"]].extend(q["what"]) for q in qs if q["ok"]]; every = [(t, i) for t in ARC for i in range(4)]; size = [e for e in every if not blank(ARC[e[0]][e[1]]["changed"])]; hand = [e for e in every if ARC[e[0]][e[1]]["cuts"]]
    say("ARC tasks, what the model writes between picture and answer", {"tasks": len(ARC), "pairs": len(every), "exactly the cells that change (pairs of one size)": rate(["changed" in hit[e] for e in size]), "exactly everything that is not ground": rate(["ground" in hit[e] for e in every]), "marks of a hand-made cut that are neither of these (pairs with a cut)": rate([bool(hit[e]) and not {"changed", "ground"} & set(hit[e]) for e in hand])})
    fixed = json.load(open(A + "/out/cheat_lists.json"))["fixed"]; F = {t: c for t, c in fixed.items() if t in P["arc"] and len([r for r in P["arc"][t] if not blank(r["changed"]) and r["changed"] != r["x"]]) >= 12}; R_ = {t: [row(r["x"], r["changed"], r["y"], (t, "paint"), n) for n, r in enumerate(P["arc"][t]) if not blank(r["changed"]) and r["changed"] != r["x"]] for t in F}
    qs = []                                                                             # second step = paint in c: one fixed program a colour, chosen on 4 pictures, used in every task of that colour
    for c in sorted(set(F.values())):
        ts = [t for t in F if F[t] == c]; cand = [(t, i) for t in ts for i in range(2)]
        qs += [ask("act", [R_[t][i]], r, plain, c=c, cand=(t, i), t=u, what="select" if n < 4 else "test") for t, i in cand for u in ts for n, r in enumerate(R_[u][:12]) if n >= 2 or u != t]
    answer(qs); g = collections.defaultdict(list); [g[q["c"], q["cand"], q["what"]].append((q["t"], q["ok"])) for q in qs]; good = collections.defaultdict(list); choice_of = {}
    for c in sorted(set(F.values())):
        best = max({q["cand"] for q in qs if q["c"] == c}, key=lambda z: (np.mean([o for _, o in g[c, z, "select"]]), z)); choice_of[c] = best; per = collections.defaultdict(list); [per[t].append(o) for t, o in g[c, best, "test"]]; good[c] = [t for t, o in per.items() if np.mean(o) >= .5]
    wrong = answer([ask("act", [R_[z[0]][z[1]]], r, plain) for c, z in choice_of.items() for t in F if F[t] != c for r in R_[t][4:6]])
    qs2 = answer([ask("choice", R_[t][:3], r, plain, t=t) for t in F for r in R_[t][4:12]]); per = collections.defaultdict(list); [per[q["t"]].append(q["ok"]) for q in qs2]; both = [t for t in F if np.mean(per[t]) >= .5 and t in good[F[t]]]; cnt = collections.Counter(F[t] for t in both)
    say("ARC tasks as the empty list (cells that change, then paint in c)", {"tasks looked at": len(F), "one program a colour does the painting on half of the pictures in": sum(map(len, good.values())), "by colour": {c: f"{len(v)} of {sum(x == c for x in F.values())}" for c, v in good.items()}, "tasks that share that second step with another task": sum(len(v) for v in good.values() if len(v) > 1),
        "another colour's program": rate([q["ok"] for q in wrong]), "first step (the task's whole rule as a choice, from its own three pairs), pictures": rate([q["ok"] for q in qs2]), "tasks where it is right on half": sum(np.mean(v) >= .5 for v in per.values()), "both steps, tasks": len(both), "of these with a second step shared by two such tasks": sum(v for v in cnt.values() if v > 1), "which": both})
    G = {t: [row(r["x"], r["ground"], r["y"], (t, "ground"), n) for n, r in enumerate(v) if not blank(r["ground"]) and r["ground"] != r["x"]] for t, v in P["arc"].items()}; G = {t: v for t, v in G.items() if len(v) >= 9}; cand = [G[t][0] for t in sorted(G)[::len(G) // 12]][:12]
    qs = answer([ask("choice", [d], r, plain, c=c, t=t) for c, d in enumerate(cand) for t in G for r in G[t][1:3]]); best = max(range(12), key=lambda c: np.mean([q["ok"] for q in qs if q["c"] == c])); q3 = answer([ask("choice", [cand[best]], r, plain, t=t) for t in G for r in G[t][3:9]]); per = collections.defaultdict(list); [per[q["t"]].append(q["ok"]) for q in q3]
    say("ARC tasks, first step 'everything that is not ground', one fixed program", {"tasks": len(G), "right": rate([q["ok"] for q in q3]), "tasks where it is right on half": sum(np.mean(v) >= .5 for v in per.values())})
print("GiB", round(torch.cuda.max_memory_reserved() / 2**30, 2))
