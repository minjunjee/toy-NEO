"""Does one hand-written operation of the bank (mdlARC_neo_bank/src/ops.py, bank.py) explain all demonstrations of an evaluation task, alone or followed by a practised turn or an exchange of two colours?
Demonstrations only; the answers of the evaluation tasks are not read."""
from core import *
import time
from multiprocessing import Pool
sys.path.insert(0, "/data/minjun_dev/toy-NEO/arc/external/mdlARC_neo_bank/src")
import ops, bank, kinds
OPS = [o for v in bank.acts().values() for o in v]; ACT = [k for k, v in bank.acts().items() for _ in v]


def do(v, op):
    try: g = ops.do(v, op)
    except (IndexError, ValueError, KeyError): return None
    return None if g is None or g.size == 0 or max(g.shape) > 30 else np.asarray(g)


def exchanged(a, b):
    """the two colours whose exchange turns a into b, or None"""
    if a.shape != b.shape: return None
    d = np.flatnonzero(a.ravel() != b.ravel())
    if not len(d): return None
    p, q = int(a.ravel()[d[0]]), int(b.ravel()[d[0]]); t = np.arange(10); t[p], t[q] = q, p
    return (min(p, q), max(p, q)) if (t[a] == b).all() else None


def after(a, b):
    """what practised operation (or nothing) turns a into b"""
    out = {("same",)} if a.shape == b.shape and (a == b).all() else set()
    for k in range(1, 8):
        c = np.asarray(ops.TURNS[k](a))
        if c.shape == b.shape and (c == b).all(): out.add(("turn", k))
    e = exchanged(a, b)
    if e: out.add(("exchange", *e))
    return out


def work(t):
    p = [(np.array(q["input"], np.int8), np.array(q["output"], np.int8)) for q in EV[t]["train"]]; found = collections.defaultdict(list)
    w = None
    for a, b in p: x = after(a, b); w = x if w is None else w & x
    for bg in (None, 0):
        views = [ops.View(a, bg) for a, _ in p]
        if bg == 0 and all(ops.commonest(a) == 0 for a, _ in p): continue
        for op, act in zip(OPS, ACT):
            s = None
            for v, (_, b) in zip(views, p):
                g = do(v, op)
                x = after(g, b) if g is not None else set()
                s = x if s is None else s & x
                if not s: break
            for how in s or ():
                found["alone" if how == ("same",) else how[0]].append((act, op, how[1:]))
    return t, sorted(w or []), {k: v[:6] for k, v in found.items()}


if __name__ == "__main__":
    s = time.time(); print(len(OPS), "operations"); R = {}
    with Pool(8) as p:
        for i, (t, w, f) in enumerate(p.imap_unordered(work, T, chunksize=2)):
            R[t] = dict(whole=[list(map(str, x)) for x in w], **{k: [[a, str(o), str(h)] for a, o, h in v] for k, v in f.items()})
            if i % 50 == 0: print(i, round(time.time() - s), flush=True)
    json.dump(R, open(HERE / "rules.json", "w"), indent=0)
    print("whole rule is a practised operation:", [t for t in T if R[t]["whole"]]); print("one operation of the bank:", sum("alone" in R[t] for t in T), "| then a turn:", [t for t in T if "turn" in R[t]], "| then an exchange:", [t for t in T if "exchange" in R[t]], round(time.time() - s))
