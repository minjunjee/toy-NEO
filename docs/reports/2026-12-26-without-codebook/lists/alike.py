"""How alike are two readings of the same operation, against readings of different ones? And does a search that asks for the programs that look most like a reading find the right one, however "look like" is measured?
run.sh <run> <GPU> alike.py [pairs for the search] [--out folder]      after library_bank.py. Names of operations are used for measuring only. Writes alike-<run>.json
  readings   the pairs that library_bank.py makes its library from: 431 practised operations, up to 8 pairs of each, from different tasks of one half
  passed     what the executor is given: the codes, or the vectors of a run without a codebook        before     the vectors of a run with a codebook before they are replaced by codes
  codes      two programs compared by their six vectors behind each other, the mean of the six cosines        reads     by what the executor reads of them, the sum of the six through their matrices, cosine
  search     pairs of the other half; every library program is run on each. Of the pairs that some library program gives: how often is one of those among the 1, 2, 4, 50 that look most like the reading?"""
from trained import *
from library_bank import Pairs
a = arguments(__doc__, many=(600, "pairs for the search")); t0 = time.time(); e = Run(a.run, 20000); s = Pairs(e); torch = e.torch; pool = s.turned(True, 8) + s.banked(True, 8); test = s.turned(False, 8) + s.banked(False, 4)
raw, whole = {}, e.forward
def forward(batch, programs=None):
    out = whole(batch, programs)
    if programs is None:
        v = torch.nn.functional.normalize(out[1][1]["code_raw"].float().cpu() - e.centre, dim=-1)
        for q, r in zip(batch, v): raw[q["key"]] = r
    return out
e.forward = forward
def readings(ps):
    raw.clear(); got = {q["key"]: w for q, _, w in e.answers([e.question([{"input": x[1], "output": x[2]}], x[1], x[2], key=i) for i, x in enumerate(ps)])}
    return torch.stack([got[i]["values"][0] for i in range(len(ps))]), torch.stack([raw[i] for i in range(len(ps))]), [tuple(got[i]["chosen"][0].tolist()) for i in range(len(ps))]
flat = {"codes": lambda v: v.flatten(1).numpy() / e.steps ** .5, "reads": lambda v: e.reads(v)[:, 1].numpy() / e.width ** .5}; name = lambda o: group(o[1]) if o[0] == "simple" else "bank"  # noqa: E731
values, before, chosen = readings(pool); op = [x[3] for x in pool]; ids = {o: i for i, o in enumerate(dict.fromkeys(op))}; O = np.array([ids[o] for o in op]); kind = np.array([name(o) for o in op]); res = {"run": e.tag, "readings": len(pool), "operations": len(ids)}
print(len(pool), "readings", round(time.time() - t0), "s", flush=True); same = O[:, None] == O[None]; np.fill_diagonal(same, False); other = O[:, None] != O[None]
if e.book:
    eq = np.array([[c == d for d in chosen] for c in chosen]); by = collections.defaultdict(list)
    for o, c in zip(O, chosen): by[o].append(c)
    res["exactly the same six codes, %: two readings of one operation, of two"] = [round(100 * float(eq[same].mean()), 2), round(100 * float(eq[other].mean()), 4)]; res["different programs that the readings of an operation write, mean of, mean readings"] = [round(float(np.mean([len(set(v)) for v in by.values()])), 2), round(float(np.mean([len(v) for v in by.values()])), 2)]
    res["codes out of six that agree: two readings of one operation, of two"] = [round(float((np.array(chosen)[:, None] == np.array(chosen)[None]).sum(-1)[m].mean()), 2) for m in (same, other)]
def rank(C, part):
    """The chance that two readings of one operation look more alike than readings of two operations, an operation at a time and then the mean"""
    out = []
    for o in np.unique(O[part]):
        r = O == o; u, v = np.sort(C[np.ix_(r, ~r)].ravel()), C[np.ix_(r, r)][~np.eye(r.sum(), dtype=bool)]
        if len(v): out.append(np.mean((np.searchsorted(u, v, "left") + np.searchsorted(u, v, "right")) / 2 / len(u)))
    return float(np.mean(out))
for what, v in (("passed", values), *((("before", before),) if e.book else ())):
    for how, f in flat.items():
        X = f(v); C = X @ X.T; D = C - 9 * np.eye(len(C)); near = D.argmax(1); q = lambda m: [round(float(x), 3) for x in (C[m].mean(), *np.percentile(C[m], (5, 50, 95)))]  # noqa: E731
        r = {"cosine, readings of one operation: mean, 5%, half, 95%": q(same), "of two operations": q(other), "the two operations of one kind (the 22 kinds, the exchanges, the turns)": None}
        K = np.array([str(__import__("kinds").general(s.b.ops[o[1]])) if o[0] == "bank" else o[1][0] for o in op]); m = other & (K[:, None] == K[None]); r["the two operations of one kind (the 22 kinds, the exchanges, the turns)"] = q(m)
        r["a pair of one operation looks more alike than a pair of two, %"] = {k: round(100 * rank(C, kind == k), 2) for k in (*GROUPS, "bank")}
        r["the reading that looks most alike is of the same operation"] = {k: share({(pool[i][0], i): bool(O[near[i]] == O[i]) for i in np.flatnonzero(kind == k)}) for k in (*GROUPS, "bank")}
        res[f"{what}, {how}"] = r; print(what, how, json.dumps(r), flush=True)
# into how many programs does an operation fall? Every reading is run on every pair of its operation; the fewest readings, taken one after the other, that give all pairs which some reading gives
by = collections.defaultdict(list)
for i, o in enumerate(O): by[o].append(i)
ks = [(i, j) for v in by.values() for i in v for j in v]; does = dict(zip(ks, map(bool, e.check([(*pool[j][1:3], chosen[i]) for i, j in ks])[0]))); parts, falls = [], []
for o, v in by.items():
    if len(v) < 2: continue
    left, need = {j for j in v if any(does[i, j] for i in v)}, 0
    while left: best = max(v, key=lambda i: sum(does[i, j] for j in left)); left -= {j for j in left if does[best, j]}; need += 1
    whole_pairs = [i for i in v if op[i][0] == "simple" and op[i][1][0] == "exchange" and {op[i][1][1], op[i][1][2]} <= {c for r in pool[i][1] for c in r}]
    falls.append([kind[v[0]], str(op[v[0]][1] if op[v[0]][0] == "simple" else s.b.ops[op[v[0]][1]]), len(v), need, max(sum(does[i, j] for j in v) for i in v)]); parts += [((pool[i][0], i, j), kind[i], i in whole_pairs, does[i, j]) for i in v for j in v if i != j]
res["one reading run on the other pairs of its operation, right"] = {k: share({q: ok for q, w, _, ok in parts if w == k}) for k in (*GROUPS, "bank")} | {f"exchange, read from a grid with {n} of its colours": share({q: ok for q, w, both, ok in parts if w == GROUPS[0] and both == (n == "both")}) for n in ("both", "one")}
res["programs an operation falls into"] = {k: {"operations": len(f := [x for x in falls if x[0] == k]), "one program gives all its pairs": sum(x[4] == x[2] for x in f), "one program gives at least 80% of its pairs": sum(x[4] >= .8 * x[2] for x in f), "programs needed, mean": round(float(np.mean([x[3] for x in f])), 2), "how many need 1, 2, 3, ..": dict(sorted(collections.Counter(x[3] for x in f).items()))} for k in (*GROUPS, "bank")}
res["operations"] = falls
for k in ("one reading run on the other pairs of its operation, right", "programs an operation falls into"): print(k, json.dumps(res[k]), flush=True)
L = library(e.tag, a.out, "library_bank"); test = random.Random(6).sample(test, min(a.many, len(test))); mine, _, _ = readings(test); ks = [(k, i) for i in range(len(test)) for k in range(len(L))]
ok = e.check([(*test[i][1:3], L[k]) for k, i in ks])[0].reshape(len(test), len(L)); some = ok.any(1); res["search"] = {"library": len(L), "pairs": len(test), "some library program gives the pair": int(some.sum()), "programs that give a pair, mean where some does": round(float(ok[some].sum(1).mean()), 2)}
for how, f in flat.items():
    W, X = f(torch.stack([e.codes[np.array(d)] for d in L])), f(mine); order = np.argsort(-(X @ W.T), 1, kind="stable"); hit = np.take_along_axis(ok, order, 1)
    res["search"][how] = {f"among the first {n}": share({(test[i][0], i): bool(hit[i, :n].any()) for i in np.flatnonzero(some)}) for n in (1, 2, 4, 50)}
print(json.dumps(res["search"], indent=1), round(time.time() - t0), "s, GiB", round(torch.cuda.max_memory_reserved() / 2 ** 30, 1)); (a.out / f"alike-{e.tag}.json").write_text(json.dumps(res, indent=1))
