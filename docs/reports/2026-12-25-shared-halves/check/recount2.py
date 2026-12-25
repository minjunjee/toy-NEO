"""Sharing, counted my way from out/cuts.json (all lengths).   recount2.py <processes>  -> out/shared.json
probe   the half gives the same as another task's half on 150 common probe pictures (what the colleague used), and on this task's own 12 pictures
own     another task's half does this task's job on this task's own 12 pictures, whatever it does elsewhere (more generous)
others  some choice of one other task and some act of one other task (not necessarily this task's own cut) write the task, right on 12 of 12 own pairs: what could be written had this task's program not existed"""
import time, random, sys, json, collections, hashlib
from multiprocessing import Pool
import mine as M
from recount1 import own
R = json.load(open("out/cuts.json")); T = sorted(M.PROG); F, B = {}, {}
for i, r in enumerate(R):
    L, out = M.PROG[r["task"]]; f, b, *_ = M.cut(r["task"], r["var"]); r["f"], r["b"] = f, b
import ast
def plain(task, var, back):
    """the lines of a half with the names of the program taken out"""
    L, out = M.PROG[task]; want, keep = {out if back else var}, []
    for n, t, names in reversed(L):
        if n in want and not (back and n == var): keep.append((n, t)); want |= names
    keep = keep[::-1]; new = {n: f"v{i}" for i, n in enumerate(([var] if back else []) + [n for n, _ in keep])}; o = []
    for n, t in keep:
        e = ast.parse(t, mode="eval"); [setattr(q, "id", new[q.id]) for q in ast.walk(e) if isinstance(q, ast.Name) and q.id in new]; o.append(f"{new[n]} = {ast.unparse(e)}")
    return "\n".join(o)
FT, BT = collections.defaultdict(list), collections.defaultdict(list)
for i, r in enumerate(R): FT[r["kind"], plain(r["task"], r["var"], False)].append(i); BT[r["kind"], *r["way"], plain(r["task"], r["var"], True)].append(i)
FT, BT = list(FT.values()), list(BT.values())
def front(i, x, sec=0.15): return M.marks(x, M.run(R[i]["f"], x, sec=sec), R[i]["kind"])
def act(i, x, w, sec=0.15):
    y = M.run(R[i]["b"], x, M.value(w, R[i]["kind"], *R[i]["way"]), sec=sec); return y if M.legal(y) else None
def probes():
    rng = random.Random("probe pictures of the check"); out = []; ts = sorted({r["task"] for r in R})
    for t in rng.sample(T, 170):
        x = own(t, 12, 200); x and out.append(rng.choice(x)[0])
    pr = []
    for x in out:
        for _ in range(12):
            w = front(rng.randrange(len(R)), x)
            if w: pr.append((x, w)); break
    return out[:150], pr[:150]
def sign(i):
    X, W = PROBES; f = [front(i, x) for x in X]; b = [act(i, x, w) for x, w in W]; b = [None if y in (x, w) else y for y, (x, w) in zip(b, W)]; h = lambda v: hashlib.md5(repr(v).encode()).hexdigest() if sum(q is not None for q in v) >= 15 else None  # noqa: E731
    return h(f), h(b)
def job(t):
    ps = sorted(own(t), key=lambda p: len(p[0]) * len(p[0][0])); mine = [i for i, r in enumerate(R) if r["task"] == t]; res = dict(task=t, cuts=[], others=[])
    # fronts of all other tasks, by what they mark on the twelve pictures
    W = {}
    for g in FT:
        g = [i for i in g if R[i]["task"] != t]
        if not g: continue
        s = []
        for x, _ in ps:
            s.append(front(g[0], x))
            if s[-1] is None: break
        else: W[g[0]] = (tuple(s), g)
    by = collections.defaultdict(list); [by[v].extend(g) for v, g in W.values()]; BB = [q for g in BT if (q := [i for i in g if R[i]["task"] != t])]
    def acts(ws):
        left = BB
        for (x, y), w in zip(ps, ws):
            left = [g for g in left if act(g[0], x, w) == y]
            if not left: break
        return [i for g in left for i in g]
    memo = {}
    for i in mine:
        ws = tuple(front(i, x, 1) for x, _ in ps)
        if None in ws: continue
        if ws not in memo: memo[ws] = acts(ws)
        res["cuts"].append((i, by.get(ws, []), memo[ws]))
    for ws, fs in by.items():
        if ws not in memo: memo[ws] = acts(ws)
        if memo[ws]: res["others"].append((fs, memo[ws]))
    return res
PROBES = probes(); T0 = time.time()
if __name__ == "__main__":
    with Pool(int(sys.argv[1])) as p:
        S = p.map(sign, range(len(R)), chunksize=4); print("different fronts, acts by text", len(FT), len(BT), flush=True); Q = []
        for q in p.imap_unordered(job, T, chunksize=1):
            Q.append(q)
            if len(Q) % 20 == 0: print(len(Q), round(time.time() - T0), "s", flush=True)
    json.dump(dict(sign=S, tasks=Q), open("out/shared.json", "w")); print("done", round(time.time() - T0), "s")
