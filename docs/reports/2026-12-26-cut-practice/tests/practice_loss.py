"""practice_loss.py <run>      MDL_WORK=.. MDL_RUNS=.. CKPT=tiny.epoch001.pt tests/elsewhere.sh <run> <GPU> <this file> [questions an operation, 20]
Does the practice take? The same drawn practice questions for every checkpoint: loss a token of the answer and share of answers wholly right, the pieces and our kinds apart. Under a minute, 2 GiB."""
import sys, collections, numpy as np
from trained import *
import json
MANY = int(sys.argv[2]) if len(sys.argv) > 2 else 20; e = Run(sys.argv[1], 40000); import bank_practice as BP
p = BP.Practice(True); qs = []
for n, k in enumerate(BP.DRAWN):
    for i in range(MANY):
        d = p.draw(10 ** 6 + 1000 * n + i, (k,)); a = p.pair(d["asked"], d["op"]); qs.append(e.question([p.pair(g, d["op"]) for g in d["shown"]], a["input"], a["output"], key=(n, i)))
lp, n_, ok = (np.zeros(len(BP.DRAWN)) for _ in range(3))
for q, right, _ in e.answers(qs): k = q["key"][0]; lp[k] -= q["lp"]; n_[k] += q["n"]; ok[k] += bool(right)
loss = lp / n_; piece = np.array([k[0] == "piece" for k in BP.DRAWN]); s = lambda m: f"loss a token {lp[m].sum() / n_[m].sum():.4f}, mean over operations {loss[m].mean():.4f}, right {100 * ok[m].sum() / m.sum() / MANY:.1f}%"  # noqa: E731
print(f"epoch {e.trained['epoch']} | {len(qs)} questions | the {piece.sum()} pieces: {s(piece)} | the {(~piece).sum()} kinds: {s(~piece)}"); print("   loss by piece", {k[1]: round(float(v), 3) for k, v in zip(BP.DRAWN, loss) if k[0] == "piece"})
