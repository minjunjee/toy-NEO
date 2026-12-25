"""CPU part of meaning.py: ARC training tasks (RE-ARC pairs of at most 120 cells) with the marks one could write between picture and answer, and for the trial's 'new choice' questions the marks of every practised choice.
pre.py <processes>"""
import collections, os, pickle, random, sys, time
sys.dont_write_bytecode = True; A = os.path.dirname(os.path.abspath(__file__)); procs = int(sys.argv[1]); sys.argv = ["trial.py", "list", "1", "/dev/null", "cpu"]
exec(open(A + "/trial.py").read().split('if __name__ == "__main__" and CPU:')[0]); T = dict(K=K, JOIN=JOIN, by=by, NEW=NEW, known=known)
sys.path.insert(0, HERE)
from multiprocessing import Pool
import joined_tasks as j, matrix as mx
from cuts_read import D
from halves import changed, ground
def task(t):
    I = j.MAKER.inputs; L = j.MAKER.language; out = []
    for i, x in mx.grids_of(t, "pre", 60):
        y = I.grid(t, i, 1)
        if len(x) * len(x[0]) > 120 or len(y) * len(y[0]) > 120 or x == y: continue
        cuts = {}
        for v, kd in CUTS.get(t, []):
            w = mx.drawing(kd, x, j.run(L.part(t, v), x, seconds=0.5))
            if w is not None and w != x and any(q != -1 for r in w for q in r): cuts[v] = w
        out.append(dict(x=x, y=y, changed=changed(x, y), ground=ground(x), cuts=cuts))
        if len(out) == 16: break
    return t, out
def rivals(k):
    out = []; L = j.MAKER.language
    for r in [r for r in by[k] if exam_input(r)][:6]:
        ms = {}
        for f in K["fronts"]:
            if f["front"] in NEW[0]: continue
            w = mx.drawing(f["kind"], r[2], j.run(L.part(f["task"], f["value"]), r[2], seconds=0.5))
            if w is not None and any(q != -1 for z in w for q in z): ms.setdefault(w, []).append(f["front"])
        out.append((r, ms))
    return k, out
if __name__ == "__main__":
    t0 = time.time(); j.start(D, j.RE_ARC, None); kind = {(c["task"], c["value"]): c["kind"] for c in j.MAKER.cuts}; CUTS = collections.defaultdict(list)
    for r in pickle.load(open(D / "natural.pkl", "rb")):
        if r[2] == "choice": CUTS[r[0]].append((r[1], kind[r[0], r[1]]))
    with Pool(procs, j.start, (D, j.RE_ARC, None)) as p:
        arc = dict(p.map(task, sorted({c["task"] for c in j.MAKER.cuts}), chunksize=2)); new = dict(p.map(rivals, JOIN["new choice"] + JOIN["pairing never met"], chunksize=1))
    pickle.dump(dict(arc=arc, rivals=new), open(A + "/out/pre.pkl", "wb")); print("tasks with 12 pairs or more", sum(len(v) >= 12 for v in arc.values()), "of", len(arc), "rival rows", sum(map(len, new.values())), "different practised marks a picture", sorted(len(m) for v in new.values() for _, m in v)[::60], round(time.time() - t0), "s")
