"""Kept-back joinings that the ORDINARY part of the batch practises all the same: does the whole program of an ARC training task (any of the 380 known) or one of the 379 practised bank operations give the same answer on all of 8 pictures?  met.py <processes> <many>"""
import sys, pickle, random, collections, time
sys.dont_write_bytecode = True; sys.path[:0] = ["/tmp/claude-1005/-home-minjun-dev-probefree-darkhole-/6fc75ba4-ff2e-53f3-9940-d34b112b8298/scratchpad/parts/design", ".", "/data/minjun_dev/toy-NEO/arc/external/mdlARC_neo_bank/src"]
from multiprocessing import Pool
import numpy as np, joined_tasks as j, matrix as m, across as a, twins as tw, best as z
from cuts_read import D
def job(k):
    rng = random.Random(f"met {k}"); F, B = z.FR[k[0]], z.AC[k[1]]; P = []
    for _ in range(200):
        x = z.picture(rng, {F["task"], B["task"]}); d = z.marks(F, x)
        if not z.good(x, d): continue
        y = z.does(B, x, d)
        if y is None or y == x or y == d: continue
        P.append((x, y))
        if len(P) == 8: break
    if len(P) < 6: return None
    whole = [t for t in z.TASKS if all(j.run(WHOLE[t], x, seconds=0.2) == y for x, y in P)]
    ops_ = [o for o in OPS if all((r := BK.result(ops.View(np.asarray(x, np.int8)), o)) is not None and tuple(map(tuple, r.tolist())) == y for x, y in P)]
    return k, whole, ops_
if __name__ == "__main__":
    import bank as BK, ops, bank_practice as BP
    t0 = time.time(); K = pickle.load(open(D / "matrix.pkl", "rb")); A = pickle.load(open(D / "across.pkl", "rb")); P = pickle.load(open(D / "pure.pkl", "rb")); J = [tuple(k) for k in P["joinings"]]
    z.FR = {f["front"]: f for f in K["fronts"] if f["front"] in P["good"]}; used = {k[1] for k in J}; z.AC = {b["back"]: b for b in A["acts"] if b["back"] in used}; a.K = K
    j.start(D, j.RE_ARC, None); z.TASKS = sorted(t for t in {c["task"] for c in j.MAKER.cuts} if j.MAKER.split[t] == "known"); WHOLE = {t: j.MAKER.whole(t) for t in z.TASKS}
    p0 = BP.practice(); OPS = [p0.bank.ops[i] for k in BP.KINDS for i in p0.members[k]]; back = [k for k in J if tw.held(*k)]
    with Pool(int(sys.argv[1]), j.start, (D, j.RE_ARC, None)) as p: R = [r for r in p.imap_unordered(job, random.Random(9).sample(back, int(sys.argv[2])), chunksize=2) if r]
    print("kept-back joinings looked at", len(R), "same as a whole ARC training task", sum(bool(r[1]) for r in R), "same as a practised bank operation", sum(bool(r[2]) for r in R), "either", sum(bool(r[1] or r[2]) for r in R), [r for r in R if r[1] or r[2]][:6], round(time.time() - t0), "s")
