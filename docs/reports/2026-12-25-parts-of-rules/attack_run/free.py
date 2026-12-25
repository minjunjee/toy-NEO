"""The list's answer to a rule shown by its OWN pairs, really written: the trained trial model (long_list.pt) writes the marks of the three shown pairs itself, reads both steps from them, tries each reading on the shown pairs, keeps the one that
reproduces most of them, writes the marks of the asked picture and does the act on them.  free.py <checkpoint> <questions a group> <out.json> <group> [group ..]
Marks are written as the design wants them: a cell is 'empty' or the picture's own colour. Greedy; the whole answer is found by repeating the forward pass until nothing changes. The same 250 questions as the trial."""
import sys, os, json, time, collections; sys.dont_write_bytecode = True
ck, MANY, OUT, GROUPS = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4:]
sys.argv = ["p3.py", "list", "0", "none.json"]; src = open("p3.py").read(); cut = src.index('if os.environ.get("LOAD")'); exec(compile(src[:cut], "p3.py", "exec"))
m.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in torch.load(ck, map_location="cuda").items()}); m.eval(); bad, _ = pickle.load(open("out/pilotparts.pkl", "rb"))
ID = lambda g: [list(q) for q in g]; NL, END = common.NEXT_LINE_TOKEN_ID, common.END_PAIR_TOKEN_ID; row = lambda x, w, y: (None, None, x, w, y)  # noqa: E731
def items(g):
    n = tries = 0                                                                                                      # as exam() draws them
    while n < MANY and tries < 40 * 250:
        tries += 1; rng = random.Random(f"exam {g} {tries}"); k = JOIN[g][tries % len(JOIN[g])]; rows = [r for r in by[k] if exam_input(r)]
        if not rows: continue
        r = rng.choice(rows); own = [q for q in by[k] if q is not r]; see = view(rng)
        if len(own) < 3: continue
        own = rng.sample(own, 3); a, b = (shown(rng, k, s, 2, {r[5]}, False) for s in (0, 1)); wrong = sorted(q for q in known if KIND[q[0]] == KIND[k[0]] and q[0] != k[0] and q[1] != k[1])
        if not (a and b and wrong): continue
        q = rng.choice(wrong); wa, wb = (shown(rng, q, s, 2, {r[5]}, False) for s in (0, 1))
        if not (wa and wb): continue
        d = rng.choice(JOIN["practised"]); d = by[d][:1]; v = lambda r: row(*(see(z) for z in r[2:5])); n += 1  # noqa: E731
        yield dict(rule=k, r=v(r), own=[v(o) for o in own], a=[v(o) for o in a], b=[v(o) for o in b], d=[v(o) for o in d])
def batches(qs):
    t = [[]]
    for q in sorted(qs, key=lambda q: len(q["tokens"])):
        if sum(len(x["tokens"]) for x in t[-1]) + len(q["tokens"]) > 40000: t.append([])
        t[-1].append(q)
    return t
passes = [0, 0]
def forward(qs):
    b, cu = packed(qs); passes[0] += 1; passes[1] += int(cu[-1])
    with torch.no_grad(), amp(): return m(**b)["logits"], cu
def write_marks(todo):
    """todo: (form, demos, row with unknown marks) -> the marks as grids"""
    qs = []
    for i, (form, demos, r) in enumerate(todo):
        x = r[2]; q = ask(form, demos, row(x, [[EMPTY] * len(x[0]) for _ in x], r[4]), ID); q["at"] = i; own = torch.tensor([c for l in x for c in (*l, NL)][:], dtype=torch.long); ans = q["tokens"][q["sep"] + 1:]
        cell = ans == EMPTY; assert int(cell.sum()) == len(x) * len(x[0]); q["cell"] = cell; o = torch.zeros_like(ans); o[cell] = own[own != NL]; q["own"] = o; q["done"] = False; qs.append(q)
    left = qs
    for step in range(200):
        again = []
        for t in batches(left):
            z, cu = forward(t)
            for q, l in zip(t, cu):
                s = z[l + q["sep"]: l + len(q["tokens"]) - 1].float(); e, o = s[:, EMPTY], s.gather(1, q["own"].cuda()[:, None])[:, 0]; new = torch.where(o > e, q["own"].cuda(), torch.full_like(q["own"].cuda(), EMPTY)).cpu()
                ans = q["tokens"][q["sep"] + 1:]; new = torch.where(q["cell"], new, ans)
                if torch.equal(new, ans): continue
                q["tokens"] = torch.cat((q["tokens"][: q["sep"] + 1], new)); again.append(q)
        left = again
        if not left: break
    out = [None] * len(todo)
    for q in qs:
        x = todo[q["at"]][2][2]; v = q["tokens"][q["sep"] + 1:][q["cell"]].tolist(); w = len(x[0]); out[q["at"]] = [v[i: i + w] for i in range(0, len(v), w)]
    return out
def right(todo):
    """todo: (form, demos, full row) -> is the greedy answer the true one"""
    qs = [dict(ask(f, d, r, ID), at=i) for i, (f, d, r) in enumerate(todo)]; out = [None] * len(todo)
    for t in batches(qs):
        z, cu = forward(t); best = z.argmax(-1).cpu()
        for q, l in zip(t, cu): out[q["at"]] = bool((best[l + q["sep"]: l + len(q["tokens"]) - 1] == q["tokens"][q["sep"] + 1:]).all())
    return out
res = {}
for g in GROUPS:
    t0 = time.time(); I = list(items(g)); w = write_marks([("between", i["d"], o) for i in I for o in i["own"]]); w = [w[3 * n: 3 * n + 3] for n in range(len(I))]
    for i, ws in zip(I, w): i["read"] = [row(o[2], q, o[4]) for o, q in zip(i["own"], ws)]; i["marks right"] = [q == o[3] for o, q in zip(i["own"], ws)]; i["cand"] = [i["read"], [i["read"][0]], [i["read"][1]], [i["read"][2]]]
    print(g, len(I), "marks of own pairs right", sum(map(sum, (i["marks right"] for i in I))), "of", 3 * len(I), round(time.time() - t0), "s", passes, flush=True)
    todo = [(n, c, j) for n, i in enumerate(I) for c in range(4) for j in range(4)]; target = lambda n, j: I[n]["r"] if j == 3 else I[n]["own"][j]  # noqa: E731
    mk = write_marks([("choice", I[n]["cand"][c], target(n, j)) for n, c, j in todo]); ok = right([("act", I[n]["cand"][c], row(target(n, j)[2], q, target(n, j)[4])) for (n, c, j), q in zip(todo, mk)])
    T = {k: o for k, o in zip(todo, ok)}; print("  readings tried", round(time.time() - t0), "s", passes, flush=True)
    for n, i in enumerate(I):
        score = [sum(T[n, c, j] for j in range(3)) for c in range(4)]; c = max(range(4), key=lambda c: (score[c], -c)); i["score"], i["kept"] = score, c; i["ok"] = dict(all_three=T[n, 0, 3], kept=T[n, c, 3], any=any(T[n, c, 3] for c in range(4)), sure=score[c] == 3, sure_right=score[c] == 3 and T[n, c, 3])
    ma = write_marks([("choice", i["a"], i["r"]) for i in I]); two = right([("act", i["b"], row(i["r"][2], q, i["r"][4])) for i, q in zip(I, ma)])
    for i, o, q in zip(I, two, ma): i["ok"]["other rules"] = o; i["ok"]["other rules, marks right"] = q == i["r"][3]
    res[g] = [dict(rule=i["rule"], ok=i["ok"], score=i["score"], marks=i["marks right"], own_colours=i["rule"][0] not in bad) for i in I]
    for name, S in (("all", res[g]), ("without the 6 choices that move or recolour", [r for r in res[g] if r["own_colours"]])): print("  ", name, len(S), {k: sum(r["ok"][k] for r in S) for k in S[0]["ok"]}, flush=True)
    print("  ", round(time.time() - t0), "s, forward passes and tokens", passes, "GiB", round(torch.cuda.max_memory_reserved() / 2**30, 2), flush=True); json.dump(res, open(OUT, "w"))
