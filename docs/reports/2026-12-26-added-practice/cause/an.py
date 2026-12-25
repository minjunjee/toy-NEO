"""Shared for the analysis: right answers by set, task and run; intervals over tasks."""
import pickle, collections, sys
from pathlib import Path
import numpy as np
C = Path(__file__).resolve().parent; Q = pickle.load(open(C / "lists.pkl", "rb")); KEY = [q["key"] for q in Q]; SET = np.array([k[0] for k in KEY]); TASK = np.array([k[1] for k in KEY]); VIEW = np.array([k[-1] if k[0] in ("loo", "test") else 0 for k in KEY])
FULL = dict(plain="neo_on_arc_rearc_s42", six="neo_on_arc_rearc_all6_s42", replaced="neo_on_arc_rearc_spliced_off_s42", added="neo_on_arc_rearc_spliced_off_added_practice_s42", vector="neo_once_rearc",
            plain43="neo_on_arc_rearc_s43", six43="neo_on_arc_rearc_all6_s43", replaced43="neo_on_arc_rearc_spliced_off_s43", bank="neo_on_arc_rearc_bank_all6_s42")
SCORE = dict(plain=67.5, six=67.5, replaced=62.125, added=61.625, vector=73.25); SETS = ("loo", "one", "few", "new", "unseen", "test")
def load(run, e):
    f = C / f"out/{FULL[run]}-e{e}.npz"
    if not f.exists(): return None
    z = np.load(f); return {k: z[k] for k in z.files} | {"right": z["wrong"] == 0}
_, TI = np.unique([f"{a} {b}" for a, b in zip(SET, TASK)], return_inverse=True)
def by_task(v, s, mask=None):
    m = SET == s if mask is None else mask & (SET == s); t = TI[m]; u = np.unique(t); n = np.bincount(t, minlength=TI.max() + 1)[u]; return np.bincount(t, np.asarray(v, float)[m], minlength=TI.max() + 1)[u] / n
def boot(d, draws=4000, seed=0):
    d = np.asarray(d, float); m = d[np.random.default_rng(seed).integers(0, len(d), (draws, len(d)))].mean(1); return 100 * d.mean(), *(100 * np.percentile(m, (2.5, 97.5)))
def show(d): return "%5.1f [%5.1f, %5.1f]" % boot(d)
