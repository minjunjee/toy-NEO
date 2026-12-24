"""Checkpoints asked again with own questions (own.py), own choice of codes and own scoring. Only the network classes are the designer's.

  python measure.py <code folder> <run folder> <acts|selections folder of data for the holdout> [--fit] [--views]
For every held out what that has an act and a value: 4 known wheres, 3 x 3 example pairs, 64 new inputs that no other what answers the same way.
find   the pair of codes (all acts x all attributes) with the least loss on 3 pairs | put   act code and attribute code by name, each from OTHER rules (most common entry)
views  known codes on the grid turned, flipped, or with two colours swapped, where no known code has the 3 pairs right
fit    is there ANY vector that makes the executor do it? 48 pairs, changed objects given, 5 starts, 300 steps, asked on 64 others: whole vector free / attribute half free with the act's own code
All numbers: whole output right, the where code found from the same 3 pairs ("whole"), or the changed objects given ("what")."""
import sys, json, random, statistics as st, time
from collections import Counter, defaultdict
import numpy as np, torch
code, run, data = sys.argv[1:4]; FIT, VIEWS = "--fit" in sys.argv, "--views" in sys.argv
sys.path[:0] = [code, code + "/rules"]
from model import Learner
import world
from own import *
torch.cuda.set_per_process_memory_fraction(0.0068); dev = "cuda"; torch.manual_seed(0)
s = torch.load(f"{run}/model.pt", map_location="cpu", weights_only=False); a = s["args"]; rules = s["rules"]
m = Learner(a["arm"], len(rules), a["reader"]).to(dev); m.load_state_dict(s["model"]); m.eval().requires_grad_(False)
held = json.load(open(f"{data}/tests.json"))["held"]["what"]
what_of, where_of = [parse(world.WHAT[b]) for _, b in rules], [world.WHERE[w] for w, _ in rules]
assert not set(what_of) & {parse(h) for h in held}
NAMES = json.load(open("all_whats.json")); ALL = [parse(n) for n in NAMES]
sel_of = [("side", {"topmost": "up", "bottommost": "down", "leftmost": "left", "rightmost": "right"}[w]) if w.endswith("most") else ("colour", int(w[7:])) if w.startswith("colour_") else (w, None) for w in where_of]
# ---- questions
def ask_pairs(what, where, n, rnd, strict):
    out = []
    while len(out) < n:
        o = scene(rnd, plant(where)); p = pick(where, o) if o else None
        y = output(what, o, p) if p else None
        if y is None or strict and any(q != what and output(q, o, p) == y for q in ALL): continue
        mark = [0] * 100
        for i in p:
            for r, c in o[i][0]: mark[r * 10 + c] = 1
        out.append((list(grid(o)), list(y), mark))
    return out
tests, seed = [], a["seed"]
for name in held:
    w = parse(name)
    if w[1] is None or w[0] in ("turn", "knight"): continue
    rnd = random.Random(f"check/{name}/{seed}"); wheres = rnd.sample(sorted(set(where_of)), 25 if len(set(where_of)) > 25 else len(set(where_of))); got = 0
    for where in wheres:
        probe = random.Random(f"can/{name}/{where}"); can = sure = 0
        for _ in range(400):
            o = scene(probe, plant(where)); p = pick(where, o) if o else None; y = output(w, o, p) if p else None; can += y is not None; sure += y is not None and all(q == w or output(q, o, p) != y for q in ALL)
        if can < 8 or sure < 2: continue                                       # sure: some input tells this what from all others
        tests.append((w, where, ask_pairs(w, where, 9, rnd, False) + ask_pairs(w, where, 64, rnd, True))); got += 1
        if got == 4: break
T = torch.tensor([t[2] for t in tests], device=dev)                       # tests, 73 pairs, (x y mark), 100
X, Y, M = T[:, :, 0], T[:, :, 1], T[:, :, 2].bool()
# ---- the two networks, own scoring
def draws(x, mark, c):   return m.executor(torch.where(mark, x, 0), c, m.keys).float()
def want(x, y, mark):    return torch.where((x != 0) & ~mark, 0, y)
def what_score(x, y, mark, c):
    z = draws(x, mark, c); w = want(x, y, mark)
    return torch.nn.functional.cross_entropy(z.transpose(1, 2), w, reduction="none").sum(1), (z.argmax(2) == w).all(1)
def where_score(x, y, mark, c):
    z = m.selector(x, c, m.selector_keys or m.keys).squeeze(2).float(); on = x != 0
    return (torch.nn.functional.binary_cross_entropy_with_logits(z, mark.float(), reduction="none") * on).sum(1), (((z > 0) == mark) | ~on).all(1)
@torch.no_grad()
def many(f, x, y, mark, c, size=384):
    got = []
    for i in range(0, len(x), size):
        with torch.autocast("cuda", dtype=torch.bfloat16): got.append(f(x[i:i+size], y[i:i+size], mark[i:i+size], c[i:i+size]))
    return torch.cat([g[0] for g in got]), torch.cat([g[1] for g in got])
def table(f, codes, x, y, mark, view=None):                                # n pairs x k codes -> loss, right
    n, k = len(x), len(codes)
    r = lambda t: t.repeat_interleave(k, 0)
    l, g = many(f, r(x), r(y), r(mark), codes.repeat(n, 1)); return l.view(n, k), g.view(n, k)
def used(b): return b.book[b.entry.unique()]
def cross(p, q): return torch.cat([p.repeat_interleave(len(q), 0), q.repeat(len(p), 1)], 1)
one = a["arm"] == "A"
WHERES = cross(used(m.select), used(m.attribute)) if m.tied else used(m.where)
WHATS = used(m.what) if one else cross(used(m.act), used(m.attribute))
def common(e): return Counter(e).most_common(1)[0][0] if e else None
def part(p):
    e = m.what.entry.tolist(); return m.what.book[common([e[i] for i, n in enumerate(what_of) if n == p])]
def added(act, v):                                                         # A_told: the mean of all sums code(act, u) + code(b, v) - code(b, u) of known parts
    have = {n for n in what_of if n[1] is not None and n[0] != "knight"}
    got = [part((act, u)) + part((b, v)) - part((b, u)) for (b, w_) in have if w_ == v and b != act for u in {q for _, q in have} if u != v and (act, u) in have and (b, u) in have]
    return torch.stack(got).mean(0) if got else None
def by_name(act, v):
    if one: return added(act, v) if a.get("sums") else None
    e = m.act.entry.tolist(); p = common([e[i] for i, (b, u) in enumerate(what_of) if b == act and u != v])
    e = m.attribute.entry.tolist(); uses = what_of + ([(k, u) for k, u in sel_of] if m.tied else [])
    q = common([e[i] for i, (b, u) in enumerate(uses) if u == v and b != act and b != "knight"])
    return None if p is None or q is None else torch.cat([m.act.book[p], m.attribute.book[q]])
if a.get("sums"):                                                          # it may try one sum for every pair of act and value it does not know, as the designer allows
    have = {n for n in what_of if n[1] is not None and n[0] != "knight"}; new = [added(p, v) for p in {n[0] for n in have} for v in {n[1] for n in have} if (p, v) not in have]
    WHATS = torch.cat([WHATS, torch.stack([z for z in new if z is not None])])
# ---- views: 8 turns and flips, 36 swaps of two colours
I = np.arange(100).reshape(10, 10)
CELL = torch.tensor(np.stack([np.rot90(g, k).ravel() for g in (I, I[:, ::-1]) for k in range(4)] + [I.ravel()] * 36), device=dev)
COL = [list(range(10)) for _ in range(8)]
for p in range(1, 10):
    for q in range(p + 1, 10): c = list(range(10)); c[p], c[q] = q, p; COL.append(c)
COL = torch.tensor(COL, device=dev)
def see(x, v): return COL[v].gather(1, x.gather(1, CELL[v]))
def viewed(f, codes, x, y, mark):                                          # 3 pairs -> (code, view): all codes in all views on the first pair, the 200 best on the others
    if len(x) != 3: raise ValueError
    k = len(codes); v = torch.arange(1, 44, device=dev).repeat_interleave(k); c = torch.arange(k, device=dev).repeat(43)
    e = lambda t: t.expand(len(v), -1)
    l, g = many(f, see(e(x[:1]), v), see(e(y[:1]), v), e(mark[:1]).gather(1, CELL[v]), codes[c])
    top = (l + 1e6 * ~g).argsort()[:200]; v, c, l, g = v[top], c[top], l[top], g[top]
    for i in (1, 2):
        a_, b_ = many(f, see(x[i:i+1].expand(len(v), -1), v), see(y[i:i+1].expand(len(v), -1), v), mark[i:i+1].expand(len(v), -1).gather(1, CELL[v]), codes[c]); l, g = l + a_, g & b_
    j = (l + 1e6 * ~g).argmin(); return codes[c[j]], v[j], bool(g[j]), l[j]
def on(f, c, t, v=None):
    x, y, k = X[t, 9:], Y[t, 9:], M[t, 9:]; cc = c.expand(len(x), -1)
    if v is None: return many(f, x, y, k, cc)[1]
    v = v.expand(len(x)); return many(f, see(x, v), see(y, v), k.gather(1, CELL[v]), cc)[1]
res = defaultdict(lambda: defaultdict(list)); start = time.time()
for t, (w, where, _) in enumerate(tests):
    lw, gw = table(where_score, WHERES, X[t, :9], Y[t, :9], M[t, :9]); la, ga = table(what_score, WHATS, X[t, :9], Y[t, :9], M[t, :9])
    put = by_name(*w); pr = on(what_score, put, t) if put is not None else None
    if pr is not None: res["put, what"][w].append(pr.float().mean().item())
    for d in range(3):
        rows = slice(3 * d, 3 * d + 3); i, j = lw[rows].sum(0).argmin(), la[rows].sum(0).argmin()
        mk, dr = on(where_score, WHERES[i], t), on(what_score, WHATS[j], t)
        res["find, what"][w].append(dr.float().mean().item()); res["find, whole"][w].append((dr & mk).float().mean().item())
        if pr is not None: res["put, whole"][w].append((pr & mk).float().mean().item())
        if VIEWS:
            got = []
            for f, codes, k, good, first, l in ((where_score, WHERES, i, gw, mk, lw), (what_score, WHATS, j, ga, dr, la)):
                if good[rows].all(0)[k]: got.append(first); continue
                c, v, solved, loss = viewed(f, codes, X[t, rows], Y[t, rows], M[t, rows])
                got.append(on(f, c, t, v) if solved or loss < l[rows].sum(0)[k] else first)
            res["views, whole"][w].append((got[0] & got[1]).float().mean().item())
def fit(w, only_attribute):
    rnd = random.Random(f"fit/{w}/{seed}"); q = []
    for where in ["all"] * 40 + ["largest"] * 72: q += ask_pairs(w, where, 1, rnd, True)
    q = torch.tensor(q, device=dev); x, y, k = q[:, 0], q[:, 1], q[:, 2].bool(); tr = torch.cat([torch.arange(0, 16), torch.arange(40, 72)]).to(dev); te = torch.cat([torch.arange(16, 40), torch.arange(72, 112)]).to(dev)
    put = by_name(*w); pool = WHATS
    if only_attribute: pool = torch.cat([put[:32].expand(len(used(m.attribute)), -1), used(m.attribute)], 1)
    l, _ = table(what_score, pool, x[tr], y[tr], k[tr]); c = pool[l.sum(0).argsort()[:5]].clone()
    free = c[:, 32:].clone() if only_attribute else c.clone(); free.requires_grad_(True); opt = torch.optim.Adam([free], lr=0.05)
    n = len(tr); best = None
    for step in range(301):
        full = torch.cat([c[:, :32], free], 1) if only_attribute else free
        if step % 25 == 0:
            ll = torch.stack([many(what_score, x[tr], y[tr], k[tr], z.detach().expand(n, -1))[0].sum() for z in full])
            if best is None or ll.min() < best[0]: best = (ll.min().item(), full[ll.argmin()].detach().clone())
        b = tr[torch.randint(n, (5, 10), device=dev)].flatten(); opt.zero_grad()
        with torch.autocast("cuda", dtype=torch.bfloat16): loss = what_score(x[b], y[b], k[b], full.repeat_interleave(10, 0))[0].sum() / 10
        loss.backward(); opt.step()
    return many(what_score, x[te], y[te], k[te], best[1].expand(len(te), -1))[1].float().mean().item()
if FIT:
    for w in {t[0]: 0 for t in tests}:
        res["fit, any vector"][w].append(fit(w, False))
        if not one and by_name(*w) is not None: res["fit, attribute half"][w].append(fit(w, True))
out = {k: {f"{w[0]} {w[1]}": round(100 * st.mean(v), 1) for w, v in d.items()} for k, d in res.items()}
import os
json.dump({"run": run, "result": out, "act seen with": {w: len({u for b, u in what_of if b == w}) for w in {t[0][0] for t in tests}}, "value seen with acts": {str(u): len({b for b, v in what_of if v == u and b != "knight"}) for u in {t[0][1] for t in tests}},
           "entries": {k: len(b.entry.unique()) for k, b in m.books().items()}}, open(f"asked_{os.path.basename(run)}.json", "w"), indent=0)
for kind in ("directions", "colours"):
    print(os.path.basename(run), kind, {k: round(st.mean(v for w, v in d.items() if w.split()[1].isdigit() == (kind == "colours")), 1) for k, d in out.items()}, flush=True)
print("seconds", round(time.time() - start), "GiB", round(torch.cuda.max_memory_reserved() / 2**30, 2))
