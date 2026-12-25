"""Choices that only choose: every drawn cell has the colour that the picture has at that place. Counts them, the joinings that stay, and the same for the first halves of the real 400 tasks."""
import collections, pickle, random, sys
from multiprocessing import Pool
import joined_tasks as j, matrix as m, across as a
from cuts_read import D
def pure(c):
    L = j.MAKER.language; n = ok = 0
    for t in random.Random("pure").sample(sorted({q["task"] for q in j.MAKER.cuts}), 80) + [c["task"]] * 3:
        for _, x in m.grids_of(t, "pure", 1):
            w = m.drawing(c["kind"], x, j.run(L.part(c["task"], c["value"]), x, seconds=0.3))
            if w is None or all(q == -1 for r in w for q in r): continue
            n += 1; ok += len(w) == len(x) and all(q in (-1, p) for r, s in zip(w, x) for q, p in zip(r, s))
    return c["task"], c["value"], n, ok
if __name__ == "__main__":
    j.start(D, j.RE_ARC, None); K = pickle.load(open(D / "matrix.pkl", "rb")); J = pickle.load(open(D / "joinings.pkl", "rb"))["joinings"]; N = [r for r in pickle.load(open(D / "natural.pkl", "rb")) if r[2] == "choice"]; kind = {(c["task"], c["value"]): c for c in j.MAKER.cuts}
    FR = [f for f in K["fronts"] if f["kind"] != "grid"]; full = lambda r: r[2] > 0 and r[3] == r[2]  # noqa: E731
    with Pool(int(sys.argv[1]), j.start, (D, j.RE_ARC, None)) as p: A = p.map(pure, FR); Q = p.map(pure, [kind[r[0], r[1]] for r in N], chunksize=8)
    good = {f["front"] for f, r in zip(FR, A) if full(r)}; left = [k for k in J if k[0] in good]; pb = collections.Counter(k[1] for k in left)
    print("library choices that only choose", len(good), "of", len(FR), "joinings left", len(left), "acts", len(pb), "partners of an act", sorted(pb.values())[len(pb) // 2])
    ok = [r for r, q in zip(N, Q) if full(q)]; F, B = collections.defaultdict(set), collections.defaultdict(set)
    for r in ok:
        if r[3] is not None: F[r[3]].add(r[0])
        if r[4] is not None: B[r[4]].add(r[0])
    L = j.MAKER.language; short = lambda r, *w: sum(bool(l.strip()) for l in L.text(r[0], *w).split("\n")); S8 = {r[3] for r in ok if r[3] is not None and short(r, r[1]) <= 8}; A8 = {r[4] for r in ok if r[4] is not None and short(r, "RETURN", (r[1],)) <= 8}
    tb, tf = max(B, key=lambda k: len(B[k])), max(F, key=lambda k: len(F[k])); two = lambda G, k, t: k is not None and k != t and len(G[k]) > 1  # noqa: E731
    print("real tasks: come apart", len({r[0] for r in ok}), "of 400; different choices of at most 8 lines", len(S8), "acts", len(A8), "| commonest choice in", len(F[tf]), "tasks, commonest act in", len(B[tb]), "| without these two: choice shared by another task", len({r[0] for r in ok if two(F, r[3], tf)}), "act shared", len({r[0] for r in ok if two(B, r[4], tb)}), "both", len({r[0] for r in ok if two(F, r[3], tf) and two(B, r[4], tb)}), "acts in three or more tasks", sum(len(v) > 2 for k, v in B.items() if k != tb))
    pickle.dump(dict(good=good, joinings=left), open(D / "pure.pkl", "wb"))
