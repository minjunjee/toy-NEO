"""Acts that do not look at the choice: on the same picture with several different drawings the answer stays the same. Counts what is left without them, and the twins again."""
import collections, pickle, random, sys, time
from multiprocessing import Pool
import joined_tasks as j, matrix as m, across as a, twins as tw
from cuts_read import D
def start(*z):
    j.start(*z)
def load():
    global SETS
    K = pickle.load(open(D / "matrix.pkl", "rb")); A = pickle.load(open(D / "across.pkl", "rb")); tw.FR = {f["front"]: f for f in K["fronts"] if f["kind"] != "grid"}; tw.AC = {b["back"]: b for b in A["acts"]}
    tw.TASKS = sorted(t for t in {c["task"] for c in j.MAKER.cuts} if j.MAKER.split[t] == "known"); a.K = K; rng = random.Random("ignore"); SETS = []
    L = j.MAKER.language
    for t in rng.sample(tw.TASKS, 60):
        for _, x in m.grids_of(t, "ignore", 1):
            ds = {m.drawing(f["kind"], x, j.run(L.part(f["task"], f["value"]), x, seconds=0.1)) for f in tw.FR.values()}; ds = [w for w in ds if w and w != x and any(q != -1 for r in w for q in r)]
            if len(ds) >= 6: SETS.append((x, rng.sample(sorted(ds), 6)))
    return A
def looks(b):
    n = same = 0
    for x, ds in SETS:
        ys = [y for w in ds if (y := a.act(j.MAKER.language, tw.AC[b], x, w, 0.2)) is not None]
        if len(ys) >= 3: n += 1; same += len(set(ys)) == 1
    return b, n, same
if __name__ == "__main__":
    t0 = time.time(); j.start(D, j.RE_ARC, None); A = load()
    with Pool(int(sys.argv[1]), j.start, (D, j.RE_ARC, None)) as p:
        R = p.map(looks, sorted(tw.AC)); out = {b for b, n, s in R if n and s > n / 2}; print("acts that give one answer whatever is chosen, on more than half of the pictures:", len(out), "of", len(R), "never looked at", sum(n == 0 for _, n, _ in R))
        ok = [(r[0], r[1]) for r in A["results"] if (r[2]["own inputs"] or r[2]["inputs of others"]) and r[1] not in out]; pf, pb = collections.Counter(k[0] for k in ok), collections.Counter(k[1] for k in ok)
        print("usable joinings left", len(ok), "choices", len(pf), "acts", len(pb), "partners median", sorted(pf.values())[len(pf) // 2], sorted(pb.values())[len(pb) // 2]); back = [k for k in ok if tw.held(*k)]
        T = [r for r in p.map(tw.job, random.Random(2).sample(back, 300), chunksize=2) if r[1] is not None]; w = [r for r in T if r[1]]
        print("kept back", len(back), "looked at", len(T), "with a practised twin", len(w), "twin has the same act", sum(any(q[1] == r[0][1] for q in r[1]) for r in w), "same choice", sum(any(q[0] == r[0][0] for q in r[1]) for r in w), round(time.time() - t0), "s")
    pickle.dump(dict(ignores=out, joinings=ok), open(D / "joinings.pkl", "wb"))
