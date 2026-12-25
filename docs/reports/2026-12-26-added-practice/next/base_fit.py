"""Base setting, leave-one-out right by epoch: which part of the training costs the fit, the changed (replaced) sequences or the short questions beside them. Files of judge/out (50, 100, 330) and out/ (150, 200, 250), paired by task."""
import sys, numpy as np
from pathlib import Path
N = Path(__file__).resolve().parent; sys.path[:0] = [str(N.parent / "cause")]
from an import SET, TASK, show
m = SET == "loo"; u, i = np.unique(TASK[m], return_inverse=True); by = lambda r: np.bincount(i, r) / np.bincount(i)
def get(run, e):
    f, g = N / f"out/{run}-e{e}.npz", N.parent / f"judge/out/loo-{run}-e{e}.npy"
    return by(np.load(f)["wrong"][m] == 0) if f.exists() else by(np.load(g)) if g.exists() else None
B = "neo_on_arc_base_"
for label, a, b in (("22 kinds beside, less the same run without them (both with replaced sequences), seed 42", "spliced_off_bank_all6_s42", "spliced_off_all6_s42"),
                    ("replaced sequences, less none, seed 42", "spliced_off_all6_s42", "all6_s42"), ("both, less none, seed 42", "spliced_off_bank_all6_s42", "all6_s42"), ("both, less none, seed 43", "spliced_off_bank_all6_s43", "all6_s43"),
                    ("vectors: 22 kinds beside, less without (both replaced)", "spliced_off_bank_all6_vectors_s42", "spliced_off_vectors_s42")):
    print(label); print("   ", "  ".join(f"e{e} {show(x - y)}" for e in (50, 100, 150, 200, 250, 330) for x, y in [(get(B + a, e), get(B + b, e))] if x is not None and y is not None))
