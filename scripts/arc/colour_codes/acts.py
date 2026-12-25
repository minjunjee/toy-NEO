"""Shared: a trained run, my own grids, programs read off pairs, and forced checks of a handed-over program."""
import collections, itertools, json, random, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, "/home/minjun_dev/toy-NEO/scripts/arc")
import mdl_primitives as P, mdl_model
HERE = Path("/data/minjun_dev/toy-NEO/runs_mdlarc/colour_codes")
L = json.loads((HERE / "lists-new.json").read_text()); OWN, NEW = L["own"], L["unseen"]; TASKS = sorted(OWN)
CELL = [{"input": [[0]], "output": [[1]]}]
TURN = [lambda g: [list(r) for r in g], lambda g: [list(r) for r in zip(*g[::-1])], lambda g: [list(r[::-1]) for r in g[::-1]], lambda g: [list(r) for r in zip(*g)][::-1]]
of = lambda g: {c for r in g for c in r}
size = lambda g: (len(g), len(g[0]))

class Run:
    def __init__(self, run, most=20000):
        import torch
        torch.cuda.set_per_process_memory_fraction(0.05)
        W, R = Path("/data/minjun_dev/toy-NEO/arc/external/mdl_work"), Path("/data/minjun_dev/toy-NEO/runs_mdlarc")
        common, model, saved = mdl_model.load(W / run / "src", R / f"{run.replace('_', '-')}-d384-e330/pretrain/tiny.pt")
        assert saved.get("epoch") == 330, saved.get("epoch")
        self.name, self.net, self.torch = run, P.Network(common, model, most, True), torch
    def read(self, pairs):
        """[pair] -> (pairs, 6) codes, each pair read alone"""
        out = [None] * len(pairs)
        for q, _, w in self.net.answers([self.net.question([p], [[0]], [[0]], key=i) for i, p in enumerate(pairs)]): out[q["key"]] = w["chosen"][0]
        return np.stack(out)
    def check(self, items):
        """[(x, y, six codes)] -> right or not"""
        cache, qs = {}, []
        for i, (x, y, c) in enumerate(items):
            c = tuple(int(v) for v in c)
            if c not in cache: cache[c] = self.net.reads(self.net.codes[list(c)][None])
            qs.append(self.net.question(CELL, x, y, key=i, program=cache[c]))
        out = np.zeros(len(items), bool)
        for q, ok, _ in self.net.answers(qs): out[q["key"]] = ok
        return out

def medoid(codes):
    """the pair's program that agrees most with the others"""
    same = (codes[:, None] == codes[None]).sum((1, 2)); return codes[int(same.argmax())]

def interval(values, groups=None, draws=2000, seed=0):
    """mean and 95% interval when the units (or groups of them) are drawn again"""
    values = np.asarray(values, float); rng = np.random.default_rng(seed)
    if groups is None: b = [values[rng.integers(0, len(values), len(values))].mean() for _ in range(draws)]
    else:
        g = collections.defaultdict(list)
        for v, k in zip(values, groups): g[k].append(v)
        s = np.array([(np.sum(v), len(v)) for v in g.values()], float); b = []
        for _ in range(draws):
            d = s[rng.integers(0, len(s), len(s))].sum(0); b.append(d[0] / d[1])
    return round(float(values.mean()), 4), [round(float(v), 4) for v in np.percentile(b, (2.5, 97.5))]
