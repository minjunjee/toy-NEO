"""The design's kept-back list on its own library (103 choices, 123 acts, 10,663 joinings): how many joinings have to leave the practice once 'everything that gives the same answers as a kept-back joining' leaves too, and what the filter
'no other part explains the pair' (over all parts) takes away.   keepback.py <processes>"""
import sys, pickle, random, collections, time
sys.dont_write_bytecode = True; sys.path[:0] = ["/tmp/claude-1005/-home-minjun-dev-probefree-darkhole-/6fc75ba4-ff2e-53f3-9940-d34b112b8298/scratchpad/parts/design", "."]
from multiprocessing import Pool
import joined_tasks as j, matrix as m, across as a, twins as tw, best as z
from cuts_read import D
def survive(k):
    rng = random.Random(f"survive {k}"); F, B = z.FR[k[0]], z.AC[k[1]]; n = ok = 0
    for _ in range(80):
        x = z.picture(rng, {F["task"], B["task"]}); d = z.marks(F, x)
        if not z.good(x, d): continue
        y = z.does(B, x, d)
        if y is None or y == x or y == d: continue
        n += 1; ds = {z.marks(z.FR[c], x) for c in z.FR if c != k[0]} - {None, d}
        ok += not any(z.good(x, q) and z.does(B, x, q) == y for q in ds) and not any(z.does(z.AC[b], x, d) == y for b in z.AC if b != k[1])
        if n == 16: break
    return k, n, ok
if __name__ == "__main__":
    t0 = time.time(); K = pickle.load(open(D / "matrix.pkl", "rb")); A = pickle.load(open(D / "across.pkl", "rb")); P = pickle.load(open(D / "pure.pkl", "rb")); J = [tuple(k) for k in P["joinings"]]; SET = set(J)
    FR = {f["front"]: f for f in K["fronts"] if f["front"] in P["good"]}; used = {k[1] for k in J}; AC = {b["back"]: b for b in A["acts"] if b["back"] in used}
    j.start(D, j.RE_ARC, None); tw.FR, tw.AC = FR, AC; tw.TASKS = z.TASKS = sorted(t for t in {c["task"] for c in j.MAKER.cuts} if j.MAKER.split[t] == "known"); z.FR, z.AC = FR, AC; a.K = K
    back = [k for k in J if tw.held(*k)]
    rng = random.Random(5); newc, newa = set(rng.sample(sorted(FR), 20)), set(rng.sample(sorted(AC), 15))
    with Pool(int(sys.argv[1]), j.start, (D, j.RE_ARC, None)) as p:
        R = [r for r in p.imap_unordered(tw.job, back, chunksize=2) if r[1] is not None]; gone = {tuple(q) for r in R for q in r[1]} & SET
        left = [k for k in J if not tw.held(*k) and k not in gone]; med = lambda v: sorted(v)[len(v) // 2]
        part = lambda L, i: collections.Counter(k[i] for k in L)
        print("joinings", len(J), "kept back one in ten", len(back), "checked", len(R), "with a twin", sum(bool(r[1]) for r in R), "| twins that leave as well", len(gone), "| left", len(left), "partners of a choice / of an act, middle", med(part(left, 0).values()), med(part(left, 1).values()), round(time.time() - t0), "s", flush=True)
        left2 = [k for k in left if k[0] not in newc and k[1] not in newa]; print("without 20 new choices and 15 new acts", len(left2), "choices", len(part(left2, 0)), "acts", len(part(left2, 1)), "partners", med(part(left2, 0).values()), med(part(left2, 1).values()))
        S = p.map(survive, random.Random(3).sample(J, 600), chunksize=2); S = [s for s in S if s[1] >= 8]
        print("pairs kept by 'no other part explains it'", round(100 * sum(s[2] for s in S) / sum(s[1] for s in S), 1), "% of", sum(s[1] for s in S), "| joinings that keep none of up to 16 pairs", round(100 * sum(s[2] == 0 for s in S) / len(S), 1), "%, fewer than one in four", round(100 * sum(s[2] < s[1] / 4 for s in S) / len(S), 1), "% of", len(S), round(time.time() - t0), "s")
        pickle.dump((R, S), open("out/keepback.pkl", "wb"))
