"""Paths, grids, renaming tests and intervals that every script here uses. No network."""
import collections, gzip, json, random
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
WORK = Path("/data/minjun_dev/toy-NEO/arc/external/mdl_work")
LISTS = HERE.parent.parent / "colour/acts/lists-new.json"
SHORT = {"neo_on_arc_base_s42": "NEO 42", "neo_on_arc_base_s43": "NEO 43", "neo_on_arc_base_vectors_s42": "vectors 42", "neo_on_arc_base_vectors_s43": "vectors 43",
         "neo_on_arc_base_all6_s42": "all six 42", "neo_on_arc_rearc_s42": "NEO best", "neo_once_rearc": "one vector best"}
PAIRS = [("neo_on_arc_base_s42", "neo_on_arc_base_vectors_s42"), ("neo_on_arc_base_s43", "neo_on_arc_base_vectors_s43"), ("neo_on_arc_rearc_s42", "neo_once_rearc")]


def of(grid): return {c for row in grid for c in row}
def shape(grid): return len(grid), len(grid[0])


def one_to_one(a, y, fixed=()):
    """The renaming (as a dict) that turns the cells a into the cells y, one colour to one colour with the colours in `fixed` staying; None if there is none."""
    there, back = {c: c for c in fixed}, {c: c for c in fixed}
    for p, q in zip(a, y):
        if there.setdefault(p, q) != q or back.setdefault(q, p) != p:
            return None
    return there


def tests(x, a, y):
    """Which renamings make the wrong answer a right? -> set of "new", "painted", "write", "all", and "size" if only the size is right"""
    if shape(a) != shape(y):
        return set()
    flat = lambda g: [c for row in g for c in row]  # noqa: E731
    fa, fy, out = flat(a), flat(y), {"size"}
    if one_to_one(fa, fy, of(x)) is not None:
        out.add("new")
    if one_to_one(fa, fy) is not None:
        out.add("all")
    if shape(x) == shape(y):
        fx = flat(x); changed = [i for i, (p, q) in enumerate(zip(fx, fy)) if p != q]
        if changed == [i for i, (p, q) in enumerate(zip(fx, fa)) if p != q] and one_to_one([fa[i] for i in changed], [fy[i] for i in changed]) is not None:
            out.add("painted")
    if out & {"new", "painted"}:
        out.add("write")
    return out


def interval(by_task, draws=2000, seed=0):
    """{task: value} -> mean and 95% in percent, tasks drawn again"""
    v = np.array([by_task[t] for t in sorted(by_task)], float)
    if not len(v):
        return float("nan"), float("nan"), float("nan")
    again = v[np.random.default_rng(seed).integers(0, len(v), (draws, len(v)))].mean(1)
    return 100 * v.mean(), *(100 * np.percentile(again, (2.5, 97.5)))


def show(by_task, digits=1):
    m, lo, hi = interval(by_task); return f"{m:.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}]"


def stored(run):
    """(task, output number) -> (candidates [(grid, votes, copy of the input)], views asked)"""
    path, = (WORK / run / "runs").glob("*/evals/final/candidates.json.gz")
    return {(p["task_id"], p["pair_index"]): ([(c["grid"], c["count"], c["input_copy"]) for c in p["candidates"]], p["num_generated"]) for p in json.load(gzip.open(path))["pairs"]}


def evaluation():
    c = json.loads((WORK / "neo_on_arc_base_s42/assets/challenges.json").read_text()); s = json.loads((WORK / "neo_on_arc_base_s42/assets/solutions.json").read_text())
    return {t: dict(train=c[t]["train"], test=[p["input"] for p in c[t]["test"]], out=s[t]) for t in s}


def turned(grid, k):
    g = np.array(grid); g = np.rot90(g, k % 4); return (g[:, ::-1] if k > 3 else g).tolist()
