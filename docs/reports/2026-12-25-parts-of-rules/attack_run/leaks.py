"""1 the 20 kept-out tasks in the finished run's training material   2 sizes of the pictures the run would draw   3 ARC tasks that come apart and whose own grids are at most 150 cells   4 where a kept-back act+colour pair is practised all the same"""
import sys, json, pickle, collections, random; sys.dont_write_bytecode = True
sys.path.insert(0, "/tmp/claude-1005/-home-minjun-dev-probefree-darkhole-/6fc75ba4-ff2e-53f3-9940-d34b112b8298/scratchpad/parts/design")
import numpy as np, joined_tasks as j
from cuts_read import D
j.start(D, j.RE_ARC, None); M = j.MAKER
C = json.load(open("/data/minjun_dev/toy-NEO/arc/external/mdl_work/neo_on_arc_base_spliced_off_bank_all6_s42/assets/challenges.json")); print({k: (len(v), type(v).__name__) for k, v in C.items()} if len(C) < 12 else (len(C), list(C)[:4]))
out = [t for t, s in M.split.items() if s == "kept out"]; flat = json.dumps(C); print("kept-out tasks", len(out), "of them in the training material of the base setting", sum(f'"{t}' in flat or t in flat for t in out))
E = "/data/minjun_dev/toy-NEO/arc/external"
R = json.load(open(D / "rearc_tasks.json")); idx = np.load(D / "rearc_index.npy"); print("index", idx.shape, idx.dtype, idx[:3].tolist(), type(R), str(R)[:200])
I = M.inputs; tasks = sorted({c["task"] for c in M.cuts}); rng = random.Random(0); cells = []; toks = []
for t in tasks:
    n = I.many(t)
    for i in rng.sample(range(n), min(n, 120)):
        x = I.grid(t, i); c = len(x) * len(x[0]); cells.append((t, c, c + len(x)))
small = [c for c in cells if c[1] <= 150]; print("sampled", len(cells), "share <=150", len(small) / len(cells), "mean cells", np.mean([c[1] for c in small]), "mean tokens", np.mean([c[2] for c in small]), "sd", np.std([c[2] for c in small]), "tasks with any <=150", len({c[0] for c in small}))
import re
nat = pickle.load(open(D / "natural.pkl", "rb")); apart = {r[0] for r in nat if r[2] == "choice"}
ch = C if "train" not in C else C
def pairs(t):
    v = C.get(t) or next((C[k][t] for k in C if isinstance(C[k], dict) and t in C[k]), None); return v
some = pairs(sorted(apart)[0]); print("form", str(some)[:200])
med = {}
for t in apart:
    v = pairs(t)
    if v: med[t] = [len(p["input"]) * len(p["input"][0]) for p in v["train"]]
print("tasks that come apart", len(apart), "found", len(med), "all own demonstrations <=150 cells", sum(max(v) <= 150 for v in med.values()), "any <=150", sum(min(v) <= 150 for v in med.values()), "median above 150", sum(np.median(v) > 150 for v in med.values()))
