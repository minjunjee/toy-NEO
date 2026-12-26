"""Second search with a small core only: pieces of verifiers (closed, grid -> grid) and hand-made operations that lists of two training tasks or more already use. Lists of at most four; wider and deeper than search.py. -> found_core.pkl"""
from places import *
import pickle, time, collections, numpy as np
from cut import *
sys.path.insert(0, "/data/minjun_dev/toy-NEO/arc/external/mdlARC_neo_bank_beside/src")
import ops, kinds
L = pickle.load(open(HERE / "library.pkl", "rb")); FT = pickle.load(open(HERE / "found_train.pkl", "rb")); G = pickle.load(open(HERE / "gall.pkl", "rb")); K = pickle.load(open(HERE / "g27.pkl", "rb"))
SECONDS = float(sys.argv[2])
used = collections.Counter(g for t, v in FT.items() for g in {g for l, ok in v[1] if v[3] and ok >= .9 * v[3] for g, _, _ in l}); CORE = [g for g, n in used.most_common() if n >= 2]
usedk = collections.Counter(k for X in (G, K) for t, v in X.items() for k in {kinds.general(o) for l, n, m in v if m and n >= .9 * m for o in l}); KIN = {k for k, n in usedk.items() if n >= 2}
OPS = pickle.load(open(HERE / "workall2/training-all-commonest.pkl", "rb"))["operations"]; OPS = [o for o in OPS if kinds.general(o) in KIN]
def named(o):
    out = {x for x in o[1:] if type(x) is int} if o[0] in ("paint", "exchange", "lay panels", "complete", "surround") else set()
    for s in o[1:]:
        if isinstance(s, str) and s.count("|") == 2: a, b, c = s.split("|"); out |= {int(x) for x in (b, c[1:] if c[:1] == "=" else "") if x.isdigit()}
    return out
def far(a, b):
    if len(a) != len(b) or len(a[0]) != len(b[0]): return 1 + .1 * (len(a) != len(b)) + .1 * (len(a[0]) != len(b[0])) + len({c for r in a for c in r} ^ {c for r in b for c in r}) * .02
    return sum(x != y for r, s in zip(a, b) for x, y in zip(r, s)) / (len(a) * len(a[0]))
def look(task):
    try: return look_(task)
    except BaseException as e: return task, 0, [], {"error": repr(e)}, 0, 0
def look_(task):
    start = time.time(); own = json.loads((ARC / f"{task}.json").read_text()); own = own["train"] + own["test"]
    own = sorted(([tup(p["input"]), tup(p["output"])] for p in own), key=lambda p: len(p[0]) * len(p[0][0])); X, Y = tuple(p[0] for p in own), tuple(p[1] for p in own)
    every = {c for g in X + Y for r in g for c in r}; there = sorted(every - {0}); F = []
    for g in CORE:
        cs = L["colours"][g]
        if not cs or len(cs) > 3: F.append((g, cs, g, None)); continue
        F += [(g, w, g, None if w == cs else swap(list(zip(cs, w)))) for w in itertools.permutations(there, len(cs))][:24]
    F += [(("hand", kinds.general(o)), o, None, None) for o in OPS if named(o) <= every]
    views, slow = {}, collections.Counter()
    def do(i, g):
        g_, w, s, to = F[i]
        if s is None:
            if g not in views:
                if len(views) > 400: views.clear()
                views[g] = ops.View(np.array(g, np.int8), None)
            try: y = ops.do(views[g], w)
            except (IndexError, ValueError, KeyError): return None
            return None if y is None or y.size == 0 or max(y.shape) > 30 else tuple(map(tuple, y.tolist()))
        if slow[s] >= 3: return None
        t0 = time.time(); y = run(s, g, .1) if to is None else under(s, g, to, .1); slow[s] += time.time() - t0 > .08; return y
    out, seen, level, done = [], {X}, [(X, ())], {}
    for depth in range(1, 5):
        new = {}; stop = start + SECONDS * (.2, .6, .85, 1)[depth - 1]; full = True
        for st, path in level:
            if time.time() > stop: full = False; break
            for i in range(len(F)):
                y = do(i, st[0])
                if y is None or y == st[0] and all(do(i, g) == g for g in st[1:]): continue
                if y == Y[0] and all(do(i, g) == a for g, a in zip(st[1:], Y[1:])): out.append(path + (F[i][:2],)); continue
                if depth == 4: continue
                z = [y]
                for g in st[1:]:
                    y = do(i, g)
                    if y is None: break
                    z.append(y)
                z = tuple(z)
                if len(z) == len(st) and z not in seen and len({c for g in z for r in g for c in r}) > 1: seen.add(z); new[z] = path + (F[i][:2],)
        done[depth] = full; level = sorted(new.items(), key=lambda q: sum(far(a, b) for a, b in zip(q[0], Y)))
        if depth >= 2: level = level[:150]
        if not level: break
    fresh = [(tup(p["input"]), tup(p["output"])) for p in new_pairs(task, 60)]; fresh = [p for p in fresh if len(p[0]) * len(p[0][0]) <= 400][-20:]; res = []
    index = {f[:2]: i for i, f in enumerate(F)}; slow.clear()
    for l in sorted(out, key=len)[:250]:
        ok = 0
        for a, b in fresh:
            for f in l:
                a = do(index[f], a); slow.clear()
                if a is None: break
            ok += a == b
        res.append((tuple((g, w, None) for g, w in l), ok))
    return task, len(F), res, done, len(fresh), time.time() - start
if __name__ == "__main__":
    print("core:", len(CORE), "groups of pieces,", len(KIN), "hand-made kinds,", len(OPS), "operations", flush=True)
    out = {}; t0 = time.time(); order = sorted(TASKS); random.Random(1).shuffle(order)
    with multiprocessing.Pool(int(sys.argv[1])) as pool:
        for r in pool.imap_unordered(look, order[:int(sys.argv[3])] if len(sys.argv) > 3 else order):
            out[r[0]] = r[1:]
            if len(out) % 40 == 0: print(len(out), "tasks", sum(bool(v[1]) for v in out.values()), "with a list", sum(any(len(l) > 1 for l, _ in v[1]) for v in out.values()), "with two or more", round(time.time() - t0), "s", sum("error" in v[2] for v in out.values()), "errors", flush=True)
    pickle.dump(out, open(HERE / "found_core.pkl", "wb")); print("done", round(time.time() - t0))
