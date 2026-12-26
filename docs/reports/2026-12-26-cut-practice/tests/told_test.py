"""told_test.py [questions a piece, 40]: are the practice questions about pieces, and the exam's, told by what is shown? On the processor, up to 90 processes, one to two minutes. For every drawn question: does the text of the piece leave a
choice open on a shown pair or on the asked grid (making/ties.py)? Does another practised piece, or the same one, from any of the eight sides and with one of its colours replaced, explain every shown pair and answer otherwise?
And does one of our 14 practised kinds, in any colour and direction? The table of the package is not used for this: every piece is run again. The same first question for all pairs and questions of the seven exams."""
import collections, lzma, multiprocessing, os, pickle, sys, tempfile, time; sys.dont_write_bytecode = True
from pathlib import Path
P = Path(__file__).resolve().parents[1]; os.environ.setdefault("WORK", tempfile.mkdtemp()); sys.path[:0] = [str(P / "making")]
from places import *  # noqa: E402,F403
sys.path.insert(0, str(P / "src"))
import numpy as np, random  # noqa: E402
import bank_practice as B, ops, ties  # noqa: E402
from bank import result  # noqa: E402
from cut import recolour, run, swap, tup  # noqa: E402
assert B.__file__.startswith(str(P)); MANY = int(sys.argv[1]) if len(sys.argv) > 1 else 40; p = B.Practice(True); S = [str(s) for s in B._cut["source"]]; X = pickle.load(lzma.open(P / "exam_cut.pkl.xz")); HAND = [i for k in B.FOUND for i in p.members[k]]
def side(g, k): a = np.rot90(np.array(g), k % 4); return tup((a[:, ::-1] if k >= 4 else a).tolist())
def back(g, k): a = np.array(g); a = a[:, ::-1] if k >= 4 else a; return tup(np.rot90(a, -(k % 4)).tolist())
def colours(s):
    out = [list(range(10))]
    for c in ties.named(s):
        for z in range(10):
            to = list(range(10)); to[c], to[z] = z, c; out += [to] if to not in out else []
    return out
READ = [(n, k, to) for n in B._list["pieces"] for to in colours(S[n]) for k in range(8)]
def does(r, g): n, k, to = r; y = run(S[n], recolour(back(g, k), {v: c for c, v in enumerate(to)}), .3); return None if y is None else recolour(side(y, k), dict(enumerate(to)))
def drawn(a):
    kind, seed = a; col = list(range(10)); random.Random(seed).shuffle(col); q = p.draw(seed * 1000 + 7, (kind,), colours=col); n = kind[1]
    pairs = [tuple(tup(x.tolist()) for x in p.grids_of(g, q["op"])) for g in (*q["shown"], q["asked"])]; (x, y), shown = pairs[-1], pairs[:-1]
    own = other = False
    for r in READ:
        if all(does(r, g) == o for g, o in shown):
            z = does(r, x)
            if z is not None and z != y: own |= r[0] == n; other |= r[0] != n
    v = [ops.View(np.array(g, np.int8)) for g, _ in pairs]; hand = False
    for i in HAND:
        z = [result(w, p.bank.ops[i]) for w in v[:-1]]
        if all(a_ is not None and tup(a_.tolist()) == o for a_, (_, o) in zip(z, shown)): z = result(v[-1], p.bank.ops[i]); hand |= z is not None and tup(z.tolist()) != y
    return n, len(shown), not all(ties.told(S[n], g, o) for g, o in shown), not ties.told(S[n], x, y), own, other, hand
def exam(a):
    part, (s, w), pairs = a; cs = COLOURS.get(s, ()); to = {v: k for k, v in swap(list(zip(cs, w))).items()} if cs and w != cs and len(cs) <= 3 else {c: c for c in range(10)}
    return part, sum(not ties.told(s, recolour(g, to), recolour(y, to)) for _, g, y in pairs), len(pairs)
COLOURS = {q[2][0]: q[2][1] for q in X["exams"][0]["Q"] if "piece" in q[0]}
if __name__ == "__main__":
    t0 = time.time()
    with multiprocessing.Pool(90) as pool:
        R = pool.map(drawn, [(k, s) for k in B.WIDE for s in range(MANY)], chunksize=1)
        E = pool.map(exam, [(q[0] + (", to read" if j == 3 else ", asked"), q[2], q[j]) for x in X["exams"] for q in x["Q"] if "piece" in q[0] for j in (3, 4)], chunksize=2)
    f = lambda j, rows=R: round(100 * float(np.mean([r[j] for r in rows])), 2)  # noqa: E731
    print(len(R), "questions about", len(B.WIDE), "pieces; shown pairs 1, 2, 3:", [sum(r[1] == m for r in R) for m in (1, 2, 3)], "\n  % with a shown pair that leaves a choice open", f(2), "| with an asked answer that does", f(3), "\n  % where another reading explains all shown pairs and answers otherwise: of the same piece", f(4), "| of another practised piece", f(5), "| of one of our practised kinds", f(6))
    bad = lambda r: any(r[2:]); by = collections.defaultdict(list); [by[r[0]].append(bad(r)) for r in R]; print("  not told in all", round(100 * float(np.mean([bad(r) for r in R])), 2), "%; pieces over 3%:", {n: round(100 * float(np.mean(v)), 1) for n, v in by.items() if np.mean(v) > .03})  # noqa: E731
    e = collections.defaultdict(lambda: [0, 0])
    for k, b, n in E: e[k][0] += b; e[k][1] += n
    print("the seven exams, pairs that leave a choice open:", {k: f"{b} of {n}" for k, (b, n) in e.items()}, "|", round(time.time() - t0), "s")
