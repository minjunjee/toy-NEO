"""Paired by task: the light practice run against runs of the same setting at the same epochs, sets loo, few, new, unseen. Files of cause/out and out/."""
import sys, numpy as np
from pathlib import Path
N = Path(__file__).resolve().parent; sys.path[:0] = [str(N.parent / "cause")]
from an import Q, SET, by_task, show
def get(run, e):
    for f in (N / f"out/{run}-e{e}.npz", N.parent / f"cause/out/{run}-e{e}.npz"):
        if f.exists(): return np.load(f)["wrong"]
B, REF = "neo_on_arc_rearc_bank_all6_s42", dict(all6_s42="neo_on_arc_rearc_all6_s42", all6_s43="neo_on_arc_rearc_all6_s43", plain_s42="neo_on_arc_rearc_s42", plain_s43="neo_on_arc_rearc_s43", replaced="neo_on_arc_rearc_spliced_off_s42", added="neo_on_arc_rearc_spliced_off_added_practice_s42")
for e in (50, 100, 150, 200, 250, 300, 330):
    b = get(B, e)
    if b is None: continue
    print(f"epoch {e}: light practice", "  ".join(f"{s} {100 * by_task(b == 0, s).mean():.1f}" for s in ("loo", "few", "new", "unseen")))
    for n, r in REF.items():
        w = get(r, e)
        if w is not None: print(f"    less {n:10}", "  ".join(f"{s} {show(by_task(b == 0, s) - by_task(w == 0, s))}" for s in ("loo", "few", "new", "unseen")), f"   ({n} loo {100 * by_task(w == 0, 'loo').mean():.1f})")
