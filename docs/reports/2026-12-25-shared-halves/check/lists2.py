"""What can be written with the shared halves of arm A, in ONE step (choice + act) and in lists of TWO steps, beside the operations the finished model already practised (22 kinds, turns, exchanges)?
Every half in every turn and with every colour in the place of its own; painting with any colour. Right on 12 of 12 own RE-ARC pairs (training) or on every demonstration (evaluation; test pairs are dropped on reading).
lists.py <processes> <training|evaluation>  -> out/lists_<where>.json"""
import collections, json, random, re, sys, time
from multiprocessing import Pool
sys.path.insert(1, "/data/minjun_dev/toy-NEO/arc/external/mdlARC_neo_bank/src")
import numpy as np
import mine as M, bank as BK, bank_practice as BP, ops
from fresh import FN, J, P
from recount1 import own
WHERE = sys.argv[2]; NUM = "ZERO ONE TWO THREE FOUR FIVE SIX SEVEN EIGHT NINE".split()
p0 = BP.practice(); OLD = [(g, p0.bank.ops[i]) for g in (0, 1) for k in BP.KINDS for i in p0.members[k]] + [(0, p0.bank.ops[i]) for i in p0.simple]
def views(text):
    ks = {NUM.index(n) for n in re.findall(r"\b[A-Z]+\b", text) if n in NUM}; return [(w, s) for w in range(8) for s in [None] + sorted({tuple(sorted((k, c))) for k in ks for c in range(10) if c != k})]
def ch(v, x):
    i, w, s = v
    if i == "cells of": u = tuple(tuple(q if q == s else -1 for q in r) for r in x); return u if any(q != -1 for r in u for q in r) and any(q == -1 for r in u for q in r) else None
    f = M.turn(M.swap(x, s), w); k = P["choice"][i]["kind"]; m = M.marks(f, M.run(FN["choice"][i], f, sec=0.1), k); return m and M.swap(M.unturn(m, w), s)
def ac(v, x, m):
    b, w, s = v; f, g = M.turn(M.swap(x, s), w), M.turn(M.swap(m, s), w); y = M.run(FN["act"][b], f, M.value(g, P["act"][b]["kind"]), sec=0.1); return M.swap(M.unturn(y, w), s) if M.legal(y) else None
def distinct():
    rng = random.Random("probe views"); X = [rng.choice(own(t, 6, 150) or own(t, 6)) [0] for t in rng.sample(sorted(M.PROG), 90)]; C, B, seen = [], [], {}
    for i in J["A"]["choice"]:
        for w, s in views(P["choice"][i]["text"]):
            k = tuple(ch((i, w, s), x) for x in X)
            if any(k) and k not in seen: seen[k] = 1; C.append((i, w, s))
    pr = [];
    for x in X:
        for v in rng.sample(C, 6):
            m = ch(v, x)
            if m: pr.append((x, m)); break
    seen = {}
    for b in J["A"]["act"]:
        if P["act"][b]["paints"] and ("fill(I," in P["act"][b]["text"]) and re.search(r"fill\(I, [A-Z]+, v0\)", P["act"][b]["text"]): continue          # painting in a named colour: done for all colours at once below
        for w, s in views(P["act"][b]["text"]):
            k = tuple(ac((b, w, s), x, m) for x, m in pr)
            if any(k) and k not in seen: seen[k] = 1; B.append((b, w, s))
    return C + [("cells of", 0, c) for c in range(10)], B
def old_op(v, o):
    """an old operation without the limit on the size of its result that the practice had"""
    try: g = ops.do(v[o[0]], o[1])
    except (IndexError, ValueError, KeyError): return None
    return None if g is None or g.size == 0 or max(g.shape) > 30 else tuple(map(tuple, g.tolist()))
def look(x): a = np.asarray(x, np.int8); return ops.View(a), ops.View(a, 0)          # the ground is the commonest colour, or black
def commonest(x): return collections.Counter(v for r in x for v in r).most_common(1)[0][0]
def paint(x, m, c, under): bg = commonest(x); return tuple(tuple(c if q != -1 and (not under or v == bg) else v for v, q in zip(r, z)) for r, z in zip(x, m))
def one(x, y=None, colours=range(10), only=None):
    """result -> how, of every single step on x; with y: only the hows that give y"""
    out = {}
    def put(z, how):
        if z is not None and z != x and (y is None or z == y) and (y is not None or z not in out): out.setdefault(z, []).append(how)
    v = look(x)
    for i, o in enumerate(OLD):
        if only is None or ("old", i) in only:
            put(old_op(v, o), ("old", i))
    by = collections.defaultdict(list)
    for c in range(len(CS)):
        if only is None or c in {h[1] for h in only if h[0] == "half"}:
            m = ch(CS[c], x)
            if m: by[m].append(c)
    for m, cs in by.items():
        hows = [("act", b) for b in range(len(BS))] + [(n, c) for n in ("over", "under") for c in colours]
        for h in hows:
            need = [c for c in cs if only is None or ("half", c, *h) in only]
            if not need: continue
            z = ac(BS[h[1]], x, m) if h[0] == "act" else paint(x, m, h[1], h[0] == "under")
            for c in need if y is not None else need[:1]: put(z, ("half", c, *h))
    return out
def job(q):
    name, ps = q; t0 = time.time(); ps = sorted(ps, key=lambda p: len(p[0]) * len(p[0][0])); res = dict(name=name, one=[], two=[])
    # one step
    left = None
    for x, y in ps:
        g = one(x, y, only=left).get(y, []); left = set(map(tuple, g))
        if not left: break
    res["one"] = sorted(map(list, left or ()), key=str)[:40]
    # two steps: all first steps on one middle-sized pair, the second step must give its answer; then the others
    small = [p for p in ps if len(p[0]) * len(p[0][0]) <= 200] or ps[:1]; x, y = small[len(small) // 3]; seen = {v for g in (x, y) for r in g for v in r}; free = [c for c in range(10) if c not in seen][:1]
    first = collections.defaultdict(list); res["late"] = False
    for z, h in one(x, colours=sorted(seen) + free).items():
        if len(z) * len(z[0]) <= 900: first[z].extend(h)
    cand = []
    for z, h in first.items():
        if time.time() - t0 > LIMIT: res["late"] = True; break
        if z == y: continue
        cand += [(h[0], tuple(k)) for k in one(z, y).get(y, [])]
    # `one` keeps a single first step for equal results on this pair: all first steps that give the same z here are tried on the others
    again = collections.defaultdict(list)
    if cand:
        zs = {h: z for z, hs in first.items() for h in hs[:1]}; allf = all_ways(x, {zs[a] for a, _ in cand}); [again[z].append(h) for h, z in allf]
        pool = [(h, k) for a, k in cand for h in again[zs[a]]]; res["pool"] = len(pool); random.Random(name).shuffle(pool); good = []
        for h, k in pool[:4000 if res["one"] else 40000]:
            if time.time() - t0 > 2 * LIMIT: res["late"] = True; break
            if all((z := does(h, p[0])) is not None and does(k, z) == p[1] for p in ps): good.append([list(h), list(k)])
            if len(good) >= 12 and any(all(s[0] == "old" for s in g) for g in good): break
        good.sort(key=lambda g: -sum(s[0] == "old" for s in g)); res["two"] = good[:60]
    res["first"], res["cand"], res["took"] = len(first), len(cand), round(time.time() - t0); return res
def does(h, x):
    if h[0] == "old": return old_op(look(x), OLD[h[1]])
    m = ch(CS[h[1]], x)
    if not m: return None
    return ac(BS[h[3]], x, m) if h[2] == "act" else paint(x, m, h[3], h[2] == "under")
def all_ways(x, zs):
    out = []
    for i in range(len(OLD)):
        z = does(("old", i), x); z in zs and out.append((("old", i), z))
    for c in range(len(CS)):
        m = ch(CS[c], x)
        if not m: continue
        for h in [("act", b) for b in range(len(BS))] + [(n, q) for n in ("over", "under") for q in range(10)]:
            z = ac(BS[h[1]], x, m) if h[0] == "act" else paint(x, m, h[1], h[0] == "under")
            if z in zs: out.append((("half", c, *h), z))
    return out
LIMIT = 1500; CS, BS = distinct()
if __name__ == "__main__":
    print("old operations", len(OLD), "choices of A in all views", len(CS), "acts of A in all views but painting", len(BS), flush=True); T0 = time.time()
    if WHERE == "training": Q = [(t, own(t)) for t in sorted(M.PROG)]
    else:
        Q = []
        for f in sorted(M.Path("/data/minjun_dev/toy-NEO/arc/ARC-AGI/data/evaluation").glob("*.json")): d = json.loads(f.read_text())["train"]; Q.append((f.stem, [(tuple(map(tuple, p["input"])), tuple(map(tuple, p["output"]))) for p in d]))
    done = []
    with Pool(int(sys.argv[1])) as p:
        for r in p.imap_unordered(job, Q, chunksize=1):
            done.append(r); json.dump(dict(CS=CS, BS=BS, tasks=done), open(f"out/lists2_{WHERE}.json", "w")) if len(done) % 10 == 0 or len(done) == len(Q) else None
            if r["one"] or r["two"]: print(len(done), r["name"], "one", len(r["one"]), "two", len(r["two"]), "first", r["first"], "took", r["took"], r["late"], (r["one"] or r["two"])[:1], flush=True)
    print("done", len(done), round(time.time() - T0), "s", "late", sum(r["late"] for r in done))
