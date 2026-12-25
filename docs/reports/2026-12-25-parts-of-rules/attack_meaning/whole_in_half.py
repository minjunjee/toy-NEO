"""How many of the practised halves are nearly the whole rule of the task they come from? A choice whose own task only paints/erases afterwards; an act whose own task only takes 'everything that is not ground' before it.
whole_in_half.py <design folder> <processes>"""
import collections, pickle, random, re, statistics as st, sys
sys.dont_write_bytecode = True; sys.path.insert(0, sys.argv[1])
from multiprocessing import Pool
import joined_tasks as j, matrix as m, across as a, pure as pu
from cuts_read import D
if __name__ == "__main__":
    j.start(D, j.RE_ARC, None); L = j.MAKER.language; K = pickle.load(open(D / "matrix.pkl", "rb")); J = pickle.load(open(D / "pure.pkl", "rb"))["joinings"]; AC = {b["back"]: b for b in pickle.load(open(D / "across.pkl", "rb"))["acts"]}; FR = {f["front"]: f for f in K["fronts"]}; kind = {(c["task"], c["value"]): c for c in j.MAKER.cuts}
    lines = lambda t, *w: [l.strip() for l in L.text(t, *w).split("\n") if l.strip()]     # noqa: E731
    N = [r for r in pickle.load(open(D / "natural.pkl", "rb")) if r[2] == "choice"]
    with Pool(int(sys.argv[2]), j.start, (D, j.RE_ARC, None)) as p: Q = p.map(pu.pure, [kind[r[0], r[1]] for r in N], chunksize=8)
    ok = [r for r, q in zip(N, Q) if q[2] > 0 and q[2] == q[3]]; F, B = collections.defaultdict(set), collections.defaultdict(set)
    for r in ok:
        if r[3] is not None: F[r[3]].add(r[0])
        if r[4] is not None: B[r[4]].add(r[0])
    top = max(F, key=lambda k: len(F[k])); S = [r for r in ok if r[3] is not None and len(lines(r[0], r[1])) <= 8]; T = [r for r in ok if r[4] is not None and len(lines(r[0], "RETURN", (r[1],))) <= 8]
    one = {}                                                                               # one entry a different half: the most a half can be of a task
    for r in S: x = len(lines(r[0], "RETURN", (r[1],))) - 1; one[r[3]] = min(one.get(r[3], 99), x)
    print("different choices the run asks alone", len(one), "| after which their own task only needs one more call (paint, fill, cover, cut out)", sum(v <= 1 for v in one.values()), "| two more", sum(v <= 2 for v in one.values()))
    act = {}
    for r in T: x = 0 if r[3] == top else len(lines(r[0], r[1])); act[r[4]] = min(act.get(r[4], 99), x)
    print("different acts the run asks alone", len(act), "| before which their own task only takes everything that is not ground", sum(v == 0 for v in act.values()), "| or a choice of one line", sum(v <= 1 for v in act.values()))
    G = {t for k, v in F.items() if len(v) > 1 for t in v}; print("halves that two ARC tasks share: choices", sum(len(v) > 1 for k, v in F.items() if k != top), "of them at most 8 lines, so practised", sum(len(v) > 1 and any(r[3] == k for r in S) for k, v in F.items() if k != top), "| acts", sum(len(v) > 1 for v in B.values()), "practised", sum(len(v) > 1 and any(r[4] == k for r in T) for k, v in B.items()))
