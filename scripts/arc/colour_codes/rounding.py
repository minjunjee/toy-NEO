"""Does choosing ONE code a place lose a colour that the vector before the choice still held?
1. ARC rules that paint TWO new colours, both renamed: can both be read off the vector at places 5 and 6? And off the code? The direction of a colour is learnt on the tasks that paint ONE new colour.
2. The task's own demonstrations, new grids: the answer with its codes, with the vectors as they are before the choice, with the two codes that make up the vector best; beside it a vector as far from the code, but in a random direction."""
from mine import *
import torch
r = Mine(sys.argv[1]); net = r.net; book = net.codes
named = {t: len(v["colours the rule names"]) for t, v in json.load(open("/data/minjun_dev/toy-NEO/runs_mdlarc/colour_codes/rows.json")).items()}
new = {}
for t in TASKS:
    every = OWN[t] + NEW[t]; new[t] = sorted(set.intersection(*[of(p["output"]) for p in every]) - set().union(*[of(p["input"]) for p in every]))
def renamed(t, k, rng):
    a, w = [], []
    for p in OWN[t]:
        free = [x for x in range(10) if x not in of(p["input"]) and (x in new[t] or x not in of(p["output"]))]
        for _ in range(k):
            if len(free) < len(new[t]): continue
            c = rng.sample(free, len(new[t])); m = dict(zip(new[t], c)); a.append({"input": p["input"], "output": [[m.get(v, v) for v in row] for row in p["output"]]}); w.append((t, tuple(c)))
    return a, w
rng = random.Random(5); one, two = ([], []), ([], [])
for t in TASKS:
    if len(new[t]) in (1, 2):
        a, w = renamed(t, 8, rng); s = one if len(new[t]) == 1 else two; s[0].extend(a); s[1].extend(w)
c1, v1 = r.raw(one[0]); c2, v2 = r.raw(two[0]); out = {"run": r.tag}; col1 = np.array([w[1][0] for w in one[1]]); groups = [w[0] for w in two[1]]
print("==", r.tag, "| one new colour:", len({w[0] for w in one[1]}), "tasks,", len(col1), "readings | two:", len(set(groups)), "tasks,", len(groups), "readings")
for p in (3, 4, 5):
    d = np.stack([v1[col1 == c][:, p].mean(0) for c in range(10)]); d = d - d.mean(0); d = d / np.linalg.norm(d, axis=1, keepdims=True); centre = v1[:, p].mean(0)
    seen = collections.defaultdict(collections.Counter); [seen[int(k)].update([int(c)]) for k, c in zip(c1[:, p], col1)]
    says = {k: n.most_common(1)[0][0] for k, n in seen.items() if sum(n.values()) >= 5 and n.most_common(1)[0][1] / sum(n.values()) >= .8}
    top = np.argsort(-((v2[:, p] - centre) @ d.T), 1)[:, :2]; want = [set(w[1]) for w in two[1]]
    vec_both = [set(map(int, x)) == w for x, w in zip(top, want)]; vec_one = [bool({int(x[0])} & w) for x, w in zip(top, want)]; code_one = [says.get(int(k)) in w for k, w in zip(c2[:, p], want)]
    out[f"place {p + 1}"] = dict(vector_holds_both=boot(vec_both, groups), vector_first_is_one=boot(vec_one, groups), code_names_one=boot(code_one, groups), share_of_a_random_pair=round(100 / 45, 1)); print("  place", p + 1, out[f"place {p + 1}"])
cd = [{says56.get((i, int(k[i]))) for i in (4, 5)} >= w for k, w in zip(c2, want)] if (says56 := {(p, k): n.most_common(1)[0][0] for p in (4, 5) for k, n in (lambda s: [s[int(k)].update([int(c)]) for k, c in zip(c1[:, p], col1)] and s)(collections.defaultdict(collections.Counter)).items() if sum(n.values()) >= 5 and n.most_common(1)[0][1] / sum(n.values()) >= .8}) else []
out["the codes of places 5 and 6 together name both"] = boot(cd, groups); print("  the codes of places 5 and 6 together name both:", out["the codes of places 5 and 6 together name both"])
# 2
qs = [net.question(OWN[t], q["input"], q["output"], key=(t, n)) for t in TASKS for n, q in enumerate(NEW[t][8:])]; res = collections.defaultdict(dict); kept = {}; g = torch.Generator().manual_seed(0)
for batch in net.batches(qs, net.most):
    right, (_, w) = net.forward(batch); v = w["code_raw"].float().cpu() - net.centre; v = v / v.norm(dim=-1, keepdim=True); ends = np.cumsum([0] + [q["pairs"] for q in batch]); ch = w["code_chosen"].cpu()
    for q, ok, a, b in zip(batch, right, ends[:-1], ends[1:]): res["codes"][q["key"]] = ok; kept[q["key"]] = (v[a:b], ch[a:b])
def two_codes(v, ch):                                            # the vector laid out on two codes, best pair found one after the other
    b1 = book[ch]; rest = v - (v * b1).sum(-1, keepdim=True) * b1; k2 = (rest @ book.T).argmax(-1); b2 = book[k2]; o = b2 - (b2 * b1).sum(-1, keepdim=True) * b1; o = o / o.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    w = (v * b1).sum(-1, keepdim=True) * b1 + (v * o).sum(-1, keepdim=True) * o; return w / w.norm(dim=-1, keepdim=True)
def as_far(v, ch):
    b1 = book[ch]; c = (v * b1).sum(-1, keepdim=True); z = torch.randn(v.shape, generator=g); z = z - (z * b1).sum(-1, keepdim=True) * b1; z = z / z.norm(dim=-1, keepdim=True); return c * b1 + (1 - c ** 2).clamp(min=0).sqrt() * z
late = lambda f: lambda v, ch: torch.cat([book[ch][:, :4], f(v, ch)[:, 4:]], 1)
ways = {"vectors before the choice": lambda v, ch: v, "two codes a place": two_codes, "as far away at random": as_far, "vectors, places 5-6 only": late(lambda v, ch: v), "two codes, places 5-6 only": late(two_codes)}
for name, f in ways.items():
    ask = [dict(q, program=net.reads(f(*kept[q["key"]]))) for q in qs]
    for batch in net.batches(ask, net.most):
        right, _ = net.forward(batch, [q["program"] for q in batch])
        for q, ok in zip(batch, right): res[name][q["key"]] = ok
for part, keep in (("all", lambda t: True), ("rule names no colour", lambda t: named[t] == 0), ("names 1", lambda t: named[t] == 1), ("names 2 or more", lambda t: named[t] >= 2), ("paints 2 or more new colours", lambda t: len(new[t]) >= 2)):
    ts = [t for t in TASKS if keep(t)]; row = {}
    base = np.array([np.mean([res["codes"][t, n] for n in range(8)]) for t in ts]); row["codes"] = f"{100 * base.mean():.1f}"
    for name in ways:
        x = np.array([np.mean([res[name][t, n] for n in range(8)]) for t in ts]); m, ci = interval(x - base); row[name] = f"{100 * x.mean():.1f} ({100 * m:+.1f} [{100 * ci[0]:.1f}, {100 * ci[1]:.1f}])"
    out[part] = row | {"tasks": len(ts)}; print(" ", part, len(ts), "tasks:", row)
json.dump(out | {"per task": {name: {t: int(sum(v[t, n] for n in range(8))) for t in TASKS} for name, v in res.items()}, "named": named, "new": new}, open(OUT / f"rounding-{r.tag}.json", "w"))
