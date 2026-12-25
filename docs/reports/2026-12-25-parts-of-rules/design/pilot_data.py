"""Pairs for the short GPU trial: 45 fronts and 45 backs of real rules (kinds cells, object, objects), every usable joining of them.  pilot_data.py <processes> -> made/pilot.pkl
A row: (front, back, input, the choice written down with -1 for empty, output, number of the RE-ARC input, does ANOTHER front or back of the 90 give the same output there)."""
import collections, pickle, random, sys, time, zlib
from multiprocessing import Pool
import joined_tasks as j, matrix as m
from cuts_read import D
MOST, PAIRS = 170, 24

def rows_of(a):
    b, c, tasks = a; M = j.MAKER; L = M.language; kind = b["kind"]; front, back = L.part(b["task"], b["value"]), L.part(c["task"], "RETURN", (c["value"],)); settled = M.settled(b, c); out = []
    others_f = [L.part(f["task"], f["value"]) for f in FR if f["kind"] == kind and f["front"] != b["front"]]; others_b = [L.part(q["task"], "RETURN", (q["value"],)) for q in BA if q["kind"] == kind and q["back"] != c["back"]]
    for t in tasks:
        rng = random.Random(f"{t} {b['front']} {c['back']} pilot"); n = M.inputs.many(t); got = 0
        for i in rng.sample(range(n), min(n, 150)):
            x = M.inputs.grid(t, i)
            if len(x) * len(x[0]) > MOST or min(len(x), len(x[0])) < 3: continue
            v = j.run(front, x, seconds=0.25); y = None if v is None else j.run(back, x, v, seconds=0.25)
            if not j.legal(y) or len(y) * len(y[0]) > MOST or y == x or not settled(x, y): continue
            w = m.drawing(kind, x, v)
            if w is None or w == x or w == y or all(q == -1 for r in w for q in r) or y not in m.back_with(kind, L, back, x, w, v): continue
            rival = any(j.run(back, x, q, seconds=0.1) == y for q in {j.run(f, x, seconds=0.1) for f in others_f} - {None, v}) or any(j.run(q, x, v, seconds=0.1) == y for q in others_b)
            out.append((b["front"], c["back"], x, w, y, (t, i), rival)); got += 1
            if got == PAIRS // 2: break
    return out

if __name__ == "__main__":
    t0 = time.time(); K = pickle.load(open(D / "matrix.pkl", "rb")); F = {f["front"]: f for f in K["fronts"]}; B = {b["back"]: b for b in K["backs"]}
    good = [(r[0], r[1]) for r in K["results"] if r[2] and F[r[0]]["kind"] != "grid"]; rng = random.Random("pilot parts v1")
    partners = {s: collections.Counter(g[i] for g in good) for i, s in enumerate(j.SIDES)}; pick = {s: rng.sample(sorted(p for p, n in partners[s].items() if n >= 15), 45) for s in j.SIDES}
    FR, BA = [F[f] for f in pick["front"]], [B[b] for b in pick["back"]]; jobs = [(F[f], B[b], sorted({F[f]["task"], B[b]["task"]})) for f, b in good if f in pick["front"] and b in pick["back"]]
    with Pool(int(sys.argv[1]), j.start, (D, j.RE_ARC, None)) as p: R = [r for q in p.imap_unordered(rows_of, jobs, chunksize=2) for r in q]
    L = j.Language((j.RE_ARC / "dsl.py").read_text(), (j.RE_ARC / "verifiers.py").read_text())
    text = {**{f["front"]: L.text(f["task"], f["value"]) for f in FR}, **{b["back"]: L.text(b["task"], "RETURN", (b["value"],)) for b in BA}}
    by = collections.Counter((r[0], r[1]) for r in R); ok = {k for k, n in by.items() if n >= 8}; R = [r for r in R if (r[0], r[1]) in ok]
    pickle.dump(dict(fronts=FR, backs=BA, rows=R, text=text), open(D / "pilot.pkl", "wb"))
    pf, pb = collections.Counter(k[0] for k in ok), collections.Counter(k[1] for k in ok)
    print("joinings tried", len(jobs), "with 8 pairs or more", len(ok), "pairs", len(R), "another part fits as well", sum(r[6] for r in R), "fronts", len(pf), "backs", len(pb), "partners median", sorted(pf.values())[len(pf) // 2], sorted(pb.values())[len(pb) // 2], collections.Counter(f["kind"] for f in FR), collections.Counter(b["kind"] for b in BA), round(time.time() - t0), "s")
