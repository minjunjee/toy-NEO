"""Counted. As reach.py for arm A, but every half may also be used turned or mirrored (8 ways), as training turns every question; and for the 400 evaluation tasks, whose DEMONSTRATIONS alone are read.   reach2.py <processes>"""
import reach as r, sys, json, collections, random
from multiprocessing import Pool
j = r.j; EV = None
def turn(g, w):
    if w & 4: g = tuple(zip(*g))
    for _ in range(w & 3): g = tuple(zip(*g[::-1]))
    return tuple(tuple(q) for q in g)
def back(g, w):
    for _ in range((4 - (w & 3)) % 4): g = tuple(zip(*g[::-1]))
    if w & 4: g = tuple(zip(*g))
    return tuple(tuple(q) for q in g)
def go(q):
    where, i, which = q
    if where == "training": name = i; ps = r.own(i)
    else: name, ps, _ = EV[i]; ps = [p for p in ps if len(p[0]) * len(p[0][0]) <= 900]
    cs, bs = r.halves(r.SETS[which]); W = range(8) if which == "A" else (0,); cs = [(c, w) for c in cs for w in (W if c[0] == "part" else (0,))]; bs = [(b, w) for b in bs for w in (W if b[0] == "part" else (0,))]; left = None
    for x, y in ps:
        by = collections.defaultdict(list); X = {w: turn(x, w) for w in range(8)}
        for c in (cs if left is None else {c for c, _ in left}):
            z = r.ch(c[0], X[c[1]]) if True else None
            if z is not None: by[back(z, c[1])].append(c)
        now = set()
        for z, v in by.items():
            for b in bs:
                need = [c for c in v if left is None or (c, b) in left]
                if not need: continue
                o = r.ac(b[0], X[b[1]], turn(z, b[1]))
                if o is not None and back(o, b[1]) == y: now |= {(c, b) for c in need}
        left = now
        if not left: break
    return where, which, name, sorted(map(str, left or ()))[:20]
def setup(*q):
    global EV
    r.setup(*q[:2], None); EV = j.read_demonstrations(j.EVALUATION)
if __name__ == "__main__":
    setup(r.D, j.RE_ARC); jobs = [("training", t, "A") for t in sorted(j.MAKER.split)] + [("evaluation", i, w) for i in range(len(EV)) for w in ("A", "all")]
    with Pool(int(sys.argv[1]), setup, (r.D, j.RE_ARC)) as p: Y = p.map(go, jobs, chunksize=1)
    json.dump(Y, open("made/reach2.json", "w"))
    for a, b in (("training", "A"), ("evaluation", "A"), ("evaluation", "all")): v = [q for q in Y if q[0] == a and q[1] == b and q[3]]; print(a, b, len(v), [(q[2], q[3][0]) for q in v])
