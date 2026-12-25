"""Are the 'new' grids of the training tasks (lists-new.json; first and second of each task were used for the 80 views) in the training file once turning, flipping and renaming colours are undone? Training shows every pair turned and recoloured."""
import json
from pathlib import Path
A = Path("/data/minjun_dev/toy-NEO/arc/external/mdl_work/neo_on_arc_rearc_s42/assets"); L = json.load(open("/data/minjun_dev/toy-NEO/runs_mdlarc/colour_codes/lists-new.json")); NEW = L["unseen"]; tr = json.load(open(A / "rearc_challenges.json")); ch = json.load(open(A / "challenges.json"))
def turns(g):
    for _ in range(4):
        yield g; yield [r[::-1] for r in g]; g = [list(r) for r in zip(*g[::-1])]
def names(g):
    m = {}; return (len(g[0]), bytes(m.setdefault(c, len(m)) for r in g for c in r))
canon = lambda g: min(names(x) for x in turns(g)); plain = lambda g: (len(g[0]), bytes(c for r in g for c in r)); same = again = first = n = small = 0
for t, qs in NEW.items():
    known = [p["input"] for p in tr[t]["train"]] + [p["input"] for p in L["own"][t]]; a = {plain(g) for g in known}; b = {canon(g) for g in known}
    for i, q in enumerate(qs): n += 1; same += plain(q["input"]) in a; c = canon(q["input"]) in b; again += c; first += c and i < 2
print(f"new grids {n}: input in the training file as it is {same}; after undoing turns and colour names {again}, of them among the first two of a task {first}")
