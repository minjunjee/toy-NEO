"""A kept-back joining (choice f, act b), one picture: does a PRACTISED joining (f', b) write the very same marks there? Then neither of its two questions is new: the choice question never shows b, and the act question shows only marks.
not_new.py <design folder> <processes>"""
import collections, pickle, random, sys, time
sys.dont_write_bytecode = True; sys.path.insert(0, sys.argv[1])
from multiprocessing import Pool
import joined_tasks as j, matrix as m, across as a
from cuts_read import D
held = lambda f, b: random.Random(f"{f} {b} steps v1").random() < 0.1
def look(k):
    L = j.MAKER.language; rng = random.Random(f"new {k}"); n = same = 0; mates = [f for f in FS if f != k[0] and (f, k[1]) in js and not held(f, k[1])]
    for t in rng.sample(TASKS, 40):
        for i, x in m.grids_of(t, f"new {k}", 1):
            if len(x) * len(x[0]) > 150: continue
            dr = lambda f: m.drawing(FR[f]["kind"], x, j.run(L.part(FR[f]["task"], FR[f]["value"]), x, seconds=0.3))  # noqa: E731
            w = dr(k[0])
            if w is None or w == x or all(q == -1 for r in w for q in r): continue
            y = a.act(L, AC[k[1]], x, w)
            if not j.legal(y) or y == x or y == w: continue
            n += 1; same += any(dr(f) == w for f in mates)
    return n, same
if __name__ == "__main__":
    j.start(D, j.RE_ARC, None); K = pickle.load(open(D / "matrix.pkl", "rb")); J = pickle.load(open(D / "pure.pkl", "rb"))["joinings"]; js = set(J); FR = {f["front"]: f for f in K["fronts"]}; FS = sorted({k[0] for k in J}); AC = {b["back"]: b for b in pickle.load(open(D / "across.pkl", "rb"))["acts"]}
    TASKS = sorted(t for t in {c["task"] for c in j.MAKER.cuts} if j.MAKER.split[t] == "known"); back = random.Random(5).sample([k for k in J if held(*k)], 400)
    with Pool(int(sys.argv[2]), j.start, (D, j.RE_ARC, None)) as p: R = p.map(look, back, chunksize=2)
    q = [r for r in R if r[0] >= 6]; u = [r for r in q if r[1] < r[0]]; print("with 6 pictures or more", len(q), "not the same on every one", len(u), "pictures", sum(r[0] for r in u), "same marks", sum(r[1] for r in u), round(100 * sum(r[1] for r in u) / sum(r[0] for r in u)), "%")
    n, s = sum(r[0] for r in R), sum(r[1] for r in R); print("kept-back joinings looked at", sum(r[0] > 0 for r in R), "pictures", n, "| the same marks come from a practised joining with the same act", s, f"= {100 * s / n:.0f}%", "| joinings where that is so on every picture", sum(r[0] >= 3 and r[0] == r[1] for r in R), "of", sum(r[0] >= 3 for r in R))
