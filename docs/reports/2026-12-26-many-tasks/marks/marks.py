"""run.sh <run> <GPU 1 or 2> marks.py [places]      The marks of MARKS.md for one finished run (or CKPT=tiny.epoch150.pt before it). 3 to 4 minutes, 5 GiB; "places" adds the search for the best fixed places, 2 minutes more.
Everything asked stands on BARC grids that no run may be trained on (tasks.pkl). No answer of an evaluation task is read. Writes out/marks-<run>.json, and every single answer into out/marks-<run>.pkl for compare.py."""
import trained
trained.grids = lambda assets: {"own": {}, "unseen": {}}                       # nothing here stands on the grids of a run's own training file, so another file beside it does no harm
from trained import *
from hand import *
H = Path(__file__).resolve().parent; t0 = time.time(); e = Run(sys.argv[1], 36000, .08); SQ = json.load(open(H / "squares.json")); assert len(OPS) == TABLE.shape[2]; PLACES = "places" in sys.argv
rng = np.random.default_rng(0); T = pickle.load(open(H / "tasks.pkl", "rb")); minutes = lambda: f"{time.time() - t0:.0f} s"  # noqa: E731
ends = lambda k: [(len(p["output"][0]), len(p["output"]) - 1) for p in k]  # noqa: E731
as_pair = lambda p: {"input": p[0], "output": p[1]}  # noqa: E731

# --- reading: the tasks of the squares, the real tasks as they are, and those that paint one colour in another colour --------------------------------------------
SIX = [("host", "11"), ("host", "12"), ("host", "21"), ("donor", "12"), ("donor", "21"), ("donor", "22")]
todo = {("hand", s[f], s["ops"][c]) for s in SQ for f, c in SIX}
nat = {}
for i, t in enumerate(T):
    P5 = [(np.array(x), np.array(y)) for x, y in t["pairs"][:5]]
    if any(x.shape != y.shape for x, y in P5): continue
    new = [set(y[x != y].tolist()) for x, y in P5]
    if any(len(n) != 1 for n in new) or len(set.union(*new)) != 1: continue
    c = new[0].pop(); there = set(np.concatenate([np.r_[x.ravel(), y.ravel()] for x, y in P5]).tolist()); left = [d for d in range(1, 10) if d not in there]
    if c and left: nat[i] = (random.Random(f"natural {i}").choice(left), P5)
def five(key):
    if key[0] == "hand": return pairs(key[1], key[2], range(5))
    if key[0] == "real": return [as_pair(p) for p in T[key[1]]["pairs"][:5]]
    return [{"input": x.tolist(), "output": np.where(x != y, nat[key[1]][0], y).tolist()} for x, y in nat[key[1]][1]]
todo |= {("real", i) for i in range(len(T))} | {("other colour", i) for i in nat}; got = {}
for q, ok, w in e.answers([e.question(f[:4], f[4]["input"], f[4]["output"], key=k) for k in sorted(todo, key=str) for f in [five(k)]]):
    c = np.full((4, 6), -1, np.int64); c[:q["pairs"]] = w["chosen"]; got[q["key"]] = (bool(ok) and q["pairs"] == 4, c, bool(ok))
print(e.tag, len(todo), "tasks read and asked", minutes(), flush=True)

# --- 1. exchange of a part ----------------------------------------------------------------------------------------------------------------------------------
PARTS = {"colour": ("colour", "which and where"), "deed": ("deed", "which")}; jobs = {}
for n, s in enumerate(SQ):
    at = lambda f, c: got["hand", s[f], s["ops"][c]]  # noqa: B023, E731
    for part, a, w, val in ((PARTS[s["part"]][0], "21", "12", (s["C1"], s["C2"])), (PARTS[s["part"]][1], "12", "21", (s["R1"], s["R2"]))):
        if at("host", "11")[0] and at("host", w)[0] and at("donor", a)[0] and at("donor", "22")[0]:
            h = pairs(s["host"], s["ops"]["11"]); jobs[part, n] = dict(host=at("host", "11")[1], own=at("host", w)[1], A=at("donor", a)[1], B=at("donor", "22")[1], borrowed=at("donor", w)[1] if at("donor", w)[0] else None, x=FAM[s["host"]][1][4], y=after(s["host"], 4, s["ops"][w]), ends=ends(h), value=json.dumps(val[1]))
fine = [i for i in nat if got["real", i][0] and got["other colour", i][0]]; seeds = {i: set(T[i]["seeds"][:4]) for i in fine}
for i in fine:
    ds = [j for j in fine if nat[j][0] == nat[i][0] and not seeds[i] & seeds[j]]; random.Random(f"donors {i}").shuffle(ds); f = five(("other colour", i))
    for j in ds[:3]: jobs["colour, real tasks", (i, j)] = dict(host=got["real", i][1], own=got["other colour", i][1], A=got["real", j][1], B=got["other colour", j][1], borrowed=None, x=f[4]["input"], y=f[4]["output"], ends=ends(five(("real", i))[:4]), value=str(nat[i][0]))
code = e.codes.numpy(); items, keys, by_part = [], [], collections.defaultdict(list)
for k in jobs: by_part[k[0]].append(k)
def ask(k, how, prog): j = jobs[k]; items.append((j["x"], j["y"], prog, j["ends"])); keys.append((k, how))
put = lambda j, A, B: np.where(A != B, B, j["host"])  # noqa: E731
subsets = [np.array([(m >> p) & 1 for p in range(6)], bool) for m in range(1, 64)]
for k, j in jobs.items():
    ask(k, "exchanged", put(j, j["A"], j["B"])); ask(k, "nothing exchanged", j["host"]); ask(k, "the donor's whole program", j["B"]); ask(k, "its own program for the wanted answer", j["own"]); ask(k, "vectors in place of codes", code[j["host"]] - code[j["A"]] + code[j["B"]])
    if j["borrowed"] is not None: ask(k, "the wanted rule's whole program, read on the donor's grids", j["borrowed"])
    others = [m for m in by_part[k[0]] if jobs[m]["value"] != j["value"]]
    if others: o = jobs[random.Random(f"other {k}").choice(others)]; ask(k, "another value of the part exchanged in", put(j, o["A"], o["B"]))
if PLACES:
    for part, ks in by_part.items():
        for k in ks[:150]:
            for m, s in enumerate(subsets): ask(k, m, np.where(s, jobs[k]["B"], jobs[k]["host"]))
res = collections.defaultdict(dict)
for (k, how), v in zip(keys, e.check(items)[0]): res[how][k] = bool(v)
# a square counts if neither the host's own nor the donor's whole program gives the wanted answer already: then a name of a task or of a whole rule gives exactly 0
counts = {k for k in jobs if not res["nothing exchanged"][k] and not res["the donor's whole program"][k]}; print(len(jobs), "exchanges,", len(counts), "count,", len(items), "checks", minutes(), flush=True)
def rate(v):
    if not v: return None
    by = collections.defaultdict(list); [by[k[1] if isinstance(k[1], int) else k[1][0]].append(x) for k, x in v.items()]; g = [np.array(x, float) for x in by.values()]
    b = [np.concatenate([g[i] for i in rng.integers(0, len(g), len(g))]).mean() for _ in range(1000)]; return [round(100 * float(np.mean(list(v.values()))), 1), *(round(100 * float(q), 1) for q in np.percentile(b, (2.5, 97.5))), len(v)]
FOUR = ("colour", "which and where", "which", "deed"); out = {"run": e.tag, "epoch": e.trained["epoch"], "exchange": {}}
for part in (*FOUR, "colour, real tasks"):
    r = {how: rate({k: v for k, v in res[how].items() if k[0] == part and k in counts}) for how in res if isinstance(how, str)}; r["the donor's whole program"] = rate({k: v for k, v in res["the donor's whole program"].items() if k[0] == part}); mine = [k for k in counts if k[0] == part]
    r["places that change, mean"] = round(float(np.mean([(jobs[k]["A"] != jobs[k]["B"]).sum(1).mean() for k in mine])), 2) if mine else None
    if PLACES:
        side = lambda k: random.Random(f"side {k[1]}").random() < .5; best = {}  # noqa: E731
        for s in (False, True):
            m = max(range(63), key=lambda m: (np.mean([v for k, v in res[m].items() if k[0] == part and k in counts and side(k) != s] or [0]), -subsets[m].sum())); best |= {k: v for k, v in res[m].items() if k[0] == part and k in counts and side(k) == s}; r[f"best fixed places, half {int(s)}"] = [p + 1 for p in range(6) if subsets[m][p]]
        r["with the best fixed places, chosen on the other half"] = rate(best)
    out["exchange"][part] = r
def mean_of_parts(how, draws=1000):
    x = [np.array([v for k, v in res[how].items() if k[0] == p and k in counts], float) for p in FOUR]
    if any(len(v) == 0 for v in x): return None
    b = [np.mean([v[rng.integers(0, len(v), len(v))].mean() for v in x]) for _ in range(draws)]; return [round(100 * float(np.mean([v.mean() for v in x])), 1), *(round(100 * float(q), 1) for q in np.percentile(b, (2.5, 97.5))), [len(v) for v in x]]
out["PART EXCHANGE %"] = mean_of_parts("exchanged"); out["the same with vectors %"] = mean_of_parts("vectors in place of codes"); out["the same with another value %"] = mean_of_parts("another value of the part exchanged in")

# --- 2. likeness on the squares --------------------------------------------------------------------------------------------------------------------------------
def common(a, b, apart): v = (a[:, None] == b[None]).sum(-1); return (v[~np.eye(4, dtype=bool)] if apart else v).mean()
L = {}
for part in ("colour", "deed"):
    r = []
    for s in SQ:
        if s["part"] != part: continue
        g = lambda f, c: got["hand", s[f], s["ops"][c]][1]  # noqa: B023, E731
        if min(g(f, c).min() for f, c in SIX) < 0: continue
        r.append([np.mean([common(g(f, c), g(f, c), True) for f, c in SIX]), np.mean([common(g("host", c), g("donor", c), False) for c in ("12", "21")]), common(g("host", "11"), g("donor", "12"), False), common(g("host", "11"), g("donor", "21"), False), common(g("host", "11"), g("donor", "22"), False), common(g("host", "12"), g("host", "21"), True)])
    L[part] = np.array(r)
def shares(M): one, rule, r, c, no, gr = M.mean(0); d = one - no; return 100 * (rule - no) / d, 100 * (r + c - 2 * no) / d, 100 * (gr - no) / d
point = np.array([shares(v) for v in L.values()]); boot = np.array([[shares(v[rng.integers(0, len(v), len(v))]) for v in L.values()] for _ in range(500)]); both = boot.mean(1)
for i, name in enumerate(("RULE SHARE, hand-made tasks %", "PART SHARE %", "grid share %")): out[name] = [round(float(point[:, i].mean()), 1), *(round(float(q), 1) for q in np.percentile(both[:, i], (2.5, 97.5))), {p: round(float(point[n, i]), 1) for n, p in enumerate(L)}]
out["codes in common of 6: one task, same rule, same R, same C, nothing, same grids"] = {p: [round(float(x), 2) for x in v.mean(0)] for p, v in L.items()}

# --- 3. real tasks -----------------------------------------------------------------------------------------------------------------------------------------------
z = np.load(H / "natural.npz"); I, P, C = z["tasks"], z["pairs"].astype(int), np.stack([got["real", int(i)][1] for i in z["tasks"]]).astype(int); one = np.array([common(c, c, True) for c in C]); v = (C[P[:, 0]][:, :, None] == C[P[:, 1]][:, None]).sum(-1).mean((1, 2)); O = z["operation"]
def level(sort, side):
    k = (P[:, 2] == sort) & side[P[:, 0]] & side[P[:, 1]]; w = collections.defaultdict(list)
    for (i, j, _), x in zip(P[k], v[k]): w[O[i]].append(x); w[O[j]].append(x)
    return np.array([np.mean(x) for x in w.values()])                                     # every operation the same weight
out["real"] = {}
for name, side in (("never practised", ~z["practised"]), ("practised", z["practised"])):
    same, part, no = (level(s, side) for s in (2, 1, 0)); o = np.array([one[side & (O == k)].mean() for k in np.unique(O[side])]); f = lambda s, p, n, o: (100 * (s.mean() - n.mean()) / (o.mean() - n.mean()), 100 * (p.mean() - n.mean()) / (o.mean() - n.mean())); re = lambda x: x[rng.integers(0, len(x), len(x))]  # noqa: E731
    b = np.array([f(re(same), re(part), re(no), re(o)) for _ in range(1000)]); p = f(same, part, no, o); out["real"][name] = {"codes in common: one task, same operation, all but one part, another act": [round(float(x.mean()), 2) for x in (o, same, part, no)], "tasks": int(side.sum()), "operations with two tasks": len(same), "RULE SHARE, real tasks %": [round(float(p[0]), 1), *(round(float(q), 1) for q in np.percentile(b[:, 0], (2.5, 97.5)))], "all but one part %": [round(float(p[1]), 1), *(round(float(q), 1) for q in np.percentile(b[:, 1], (2.5, 97.5)))]}
r = np.array([got["real", i][2] for i in range(len(T))]); out["NEVER-TRAINED TASKS RIGHT %"] = [round(100 * float(r.mean()), 1), *(round(100 * float(q), 1) for q in np.percentile(r[rng.integers(0, len(r), (1000, len(r)))].mean(1), (2.5, 97.5)))]
out["hand-made tasks right %"] = round(100 * float(np.mean([v[0] for k, v in got.items() if k[0] == "hand"])), 1); out["of them never practised kinds on real tasks right %"] = round(100 * float(np.mean([got["real", int(i)][2] for i, p in zip(I, z["practised"]) if not p])), 1)
out["seconds"], out["GiB"] = round(time.time() - t0), round(e.torch.cuda.max_memory_reserved() / 2 ** 30, 1); (H / f"out/marks-{e.tag}.json").write_text(json.dumps(out, indent=1)); pickle.dump(dict(got=got, counts=counts, res={h: v for h, v in res.items() if isinstance(h, str)}, likeness=L), open(H / f"out/marks-{e.tag}.pkl", "wb")); print(json.dumps(out, indent=1))
