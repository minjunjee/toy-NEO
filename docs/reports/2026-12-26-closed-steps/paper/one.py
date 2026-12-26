"""one worked exchange for the report: a square where the wanted task's own second code and the donor's are right"""
import pickle, os, sys, numpy as np, collections
H = os.path.dirname(os.path.abspath(__file__)); Q = pickle.load(open(H + "/../arc/squares.pkl", "rb"))
sm = sorted((max(x.size for x, _, _ in Q["tasks"][q["host"]]), i) for i, q in enumerate(Q["squares"]) if q["part"] == "do" and Q["names"][q["want"]][1][0] == "erase")
for a, i in sm[:6]:
    q = Q["squares"][i]; print(i, a, {k: Q["names"][q[k]] for k in ("host", "donor", "want", "wrong")}); x, y, m = Q["tasks"][q["want"]][4]; hy = Q["tasks"][q["host"]][4][1]; s = lambda v: ["".join("." if c == 0 else str(int(c)) for c in w) for w in v]
    for r in zip(s(x), s(hy), s(m), s(y)): print("    ", "  ".join(r))
