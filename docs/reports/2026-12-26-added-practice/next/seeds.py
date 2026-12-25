"""Seed against seed at the same epoch, paired by task: how far two trainings that differ in nothing but the seed lie apart."""
import sys, numpy as np
from pathlib import Path
N = Path(__file__).resolve().parent; sys.path[:0] = [str(N.parent / "cause")]
from an import SET, TASK, by_task, show
def get(run, e):
    for f in (N / f"out/{run}-e{e}.npz", N.parent / f"cause/out/{run}-e{e}.npz"):
        if f.exists(): return np.load(f)["wrong"] == 0
m = SET == "loo"; u, i = np.unique(TASK[m], return_inverse=True)
def base(run, e):
    f, g = N / f"out/{run}-e{e}.npz", N.parent / f"judge/out/loo-{run}-e{e}.npy"; r = np.load(f)["wrong"][m] == 0 if f.exists() else np.load(g) if g.exists() else None
    return None if r is None else np.bincount(i, r) / np.bincount(i)
for r in ("neo_on_arc_rearc", "neo_on_arc_rearc_all6", "neo_on_arc_rearc_spliced_off"):
    for e in (50, 100, 150, 200):
        a, b = get(r + "_s43", e), get(r + "_s42", e)
        if a is not None and b is not None: print(f"{r} seed 43 less 42, epoch {e}", "  ".join(f"{s} {show(by_task(a, s) - by_task(b, s))}" for s in ("loo", "few", "new", "unseen")))
for r in ("neo_on_arc_base_all6", "neo_on_arc_base_spliced_off_bank_all6", "neo_on_arc_base", "neo_on_arc_base_spliced_off", "neo_on_arc_base_vectors"):
    print(f"{r} seed 43 less 42, loo:", "  ".join(f"e{e} {show(a - b)}" for e in (50, 100, 150, 200, 250, 330) for a, b in [(base(r + '_s43', e), base(r + '_s42', e))] if a is not None and b is not None))
print("the two earlier practised runs of the best setting (seed 42) less the plain run, by its seed")
for a, n in (("neo_on_arc_rearc_spliced_off_s42", "replaced"), ("neo_on_arc_rearc_spliced_off_added_practice_s42", "added")):
    for s in ("s42", "s43"): print(f"  {n} less plain {s}, loo:", "  ".join(f"e{e} {show(by_task(get(a, e), 'loo') - by_task(get('neo_on_arc_rearc_' + s, e), 'loo'))}" for e in (50, 100, 150, 200)))
