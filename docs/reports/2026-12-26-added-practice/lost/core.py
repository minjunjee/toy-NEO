"""Shared loading for the part "which evaluation tasks are lost". Reads only. Evaluation answers are used to describe, never to choose."""
import collections, gzip, json, sys, itertools
sys.dont_write_bytecode = True
from fractions import Fraction
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
WORK = Path("/data/minjun_dev/toy-NEO/arc/external/mdl_work")
BEST = dict(plain="neo_on_arc_rearc_s42", six="neo_on_arc_rearc_all6_s42", replaced="neo_on_arc_rearc_spliced_off_s42", added="neo_on_arc_rearc_spliced_off_added_practice_s42", vector="neo_once_rearc")
B = "neo_on_arc_base_"


def of(g): return {c for r in g for c in r}
def shape(g): return len(g), len(g[0])
def key(g): return tuple(map(tuple, g))


def questions():
    c = json.loads((WORK / "neo_on_arc_base_s42/assets/challenges.json").read_text()); s = json.loads((WORK / "neo_on_arc_base_s42/assets/solutions.json").read_text())
    return {t: dict(train=c[t]["train"], test=[p["input"] for p in c[t]["test"]], out=s[t]) for t in sorted(s)}


EV = questions(); T = sorted(EV); INDEX = {t: i for i, t in enumerate(T)}


def folder(run):
    p, = (WORK / run / "runs").glob("*/evals/final"); return p


def score(run):
    """Official score of every task, 0 to 1 (two submitted answers), checked against the run's own score.json."""
    sub = json.loads((folder(run) / "submission.json").read_text())
    v = np.array([np.mean([y in (g["attempt_1"], g["attempt_2"]) for g, y in zip(sub[t], EV[t]["out"], strict=True)]) for t in T])
    own = json.loads((folder(run) / "score.json").read_text())["percentage"]
    assert abs(100 * v.mean() - own) < 1e-6, (run, 100 * v.mean(), own)
    return v


def answers(run):
    """(task, i) -> [(votes, right, copy of the input, grid)] most votes first; and the number of views"""
    d = json.load(gzip.open(folder(run) / "candidates.json.gz")); out = {}
    for p in d["pairs"]:
        t, i = p["task_id"], p["pair_index"]; y = EV[t]["out"][i]
        assert p["num_generated"] == 80
        out[t, i] = sorted([(c["count"], c["grid"] == y, bool(c["input_copy"]), c["grid"]) for c in p["candidates"]], key=lambda c: -c[0])
    return out


def boot(d, draws=10000, seed=0):
    d = np.asarray(d, float); m = d[np.random.default_rng(seed).integers(0, len(d), (draws, len(d)))].mean(1)
    return 100 * d.mean(), 100 * np.percentile(m, 2.5), 100 * np.percentile(m, 97.5)


def show(d, n=1):
    a, b, c = boot(d); return f"{a:.{n}f} [{b:.{n}f}, {c:.{n}f}]"


def turned(g, k):
    a = np.array(g); a = np.rot90(a, k % 4); return (a[:, ::-1] if k > 3 else a).tolist()


def per_task(f): return np.array([np.mean([f(t, i) for i in range(len(EV[t]["out"]))]) for t in T], float)


def rankdata(v):
    v = np.asarray(v, float); _, inv, n = np.unique(v, return_inverse=True, return_counts=True); return (np.cumsum(n) - (n - 1) / 2)[inv]
