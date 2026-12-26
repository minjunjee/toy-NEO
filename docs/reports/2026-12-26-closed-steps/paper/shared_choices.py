"""Counted on the 8,618 training tasks of the trial: how many have marks that one of the library's 70 choices names on every pair looked at (up to 4), and is it a choice of colour or one that tasks with other colours could share?"""
import sys, os, pickle, numpy as np, collections, random, multiprocessing as mp
os.environ["OMP_NUM_THREADS"] = "1"
H0 = os.path.dirname(os.path.abspath(__file__)); M = "/tmp/claude-1005/-home-minjun-dev-probefree-darkhole-/6fc75ba4-ff2e-53f3-9940-d34b112b8298/scratchpad/many_tasks/final/marks"; sys.path.insert(0, M); os.chdir(M)
from hand import *
SEL = [o[1] for o in OPS if o[0] == "erase"]; SEL = [s for s in SEL if s.split("|")[-1] not in ("any", "figure", "=0")]
def cells(x, s):
    try: ts = ops.View(x).which(s)
    except Exception: return None
    if ts is None: return None
    c = np.zeros(x.size, bool)
    for t in ts: c[t.cells] = True
    return c.reshape(x.shape)
def one(g): return [s for s in SEL if all((c := cells(x, s)) is not None and (c == m).all() for x, _, m in g[:4])], any((x.ravel()[m.ravel()].size and True) for x, _, m in g)
if __name__ == "__main__":
    D = [g for _, g in pickle.load(open(H0 + "/../arc/data.pkl", "rb"))["train"]]; print(len(D), "tasks", len(SEL), "choices")
    with mp.get_context("fork").Pool(24) as p: R = [a for a, _ in p.imap(one, D, 20)]
    word = lambda s: s.split("|", 1)[-1]; colour = lambda w: "=" in w  # noqa: E731
    n = len(R); named = [set(map(word, f)) for f in R]; k = sum(bool(f) for f in named); gen = [{w for w in f if not colour(w)} for f in named]
    print("named", k, round(100 * k / n, 1), "%; by a colour only", sum(bool(f) and not g for f, g in zip(named, gen)), "; by a choice that is not a colour", sum(bool(g) for g in gen), "; by such a choice and by no colour", sum(bool(g) and not any(map(colour, f)) for f, g in zip(named, gen)))
    C = collections.Counter(w for f in named for w in f); print("\n".join(f"{w:28s} {c}" for w, c in C.most_common()))
    print("choices with 50 tasks or more:", sum(c >= 50 for c in C.values()), "not a colour:", sum(c >= 50 and not colour(w) for w, c in C.items()))
