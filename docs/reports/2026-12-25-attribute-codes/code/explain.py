"""What does the executor draw when the right act code and the right attribute code are put together for a held out pair? Written after the
first result of arm C; no mark uses it. The changed objects are given.

    python code/explain.py --run runs/C_acts_s0
Every drawing is compared with what each of the 71 WHAT parts would have made: right, the right act with another value, another act with the
right value, some other part, or nothing the world has.
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch

import parts
import probe
from model import Learner, nets
from parts import WHAT_PARTS, world

parser = argparse.ArgumentParser(); parser.add_argument("--run", type=Path, required=True); parser.add_argument("--group", default="held"); parser.add_argument("--queries", type=int, default=48); args = parser.parse_args()
saved = torch.load(args.run / "model.pt", map_location="cpu", weights_only=False); a = saved["args"]
rules = [tuple(r) for r in saved["rules"]]
model = Learner(a["arm"], len(rules), a["reader"]); model.load_state_dict(saved["model"]); model.eval().requires_grad_(False)
known = probe.Known(model, rules)
folder = parts.DATA / f"{a['split']}_s{a['seed']}"
tests = json.loads((folder / "tests.json").read_text())["tests"]
total, each = {}, {}
with np.load(folder / "tests.npz") as f:
    X, Y, O = f["x"], f["y"], f["objects"]
for i, t in enumerate(tests):
    if t["group"] != args.group or WHAT_PARTS[t["rule"][1]][1] is None:
        continue
    (where, what), (act, value) = t["rule"], WHAT_PARTS[t["rule"][1]]
    codes = known.variants(act, value)["right"]
    if not codes:
        continue
    at = slice(probe.POOL, probe.POOL + args.queries)
    x, y = torch.from_numpy(X[i, at]).long(), torch.from_numpy(Y[i, at]).long()
    mark = world.observed(x, y)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        drawn = torch.where(nets.still(x, mark), x, model.drawing(nets.selected(x, mark), codes[0].expand(len(x), -1)).argmax(-1)).numpy().astype(np.uint8)
    kind = "turn" if act == "turn" else "colours" if value.startswith("colour") else "directions"
    for d, objs in zip(drawn, O[i, at]):
        objects = [tuple(int(v) for v in o) for o in objs if o[0] >= 0]
        picked = world.chosen(where, objects)
        fits = [b for b in range(len(world.WHAT)) if world.outcome(b, objects, picked) == d.tobytes()]
        if what in fits:
            word = "right"
        elif any(WHAT_PARTS[b][0] == act for b in fits):
            word = "right act, other value"
        elif any(WHAT_PARTS[b][1] == value for b in fits):
            word = "other act, right value"
        else:
            word = "some other part" if fits else "nothing the world has"
        total.setdefault(kind, Counter())[word] += 1
        each.setdefault(t["what"], Counter())[word + (f": {world.WHAT[fits[0]]}" if fits and word != "right" else "")] += 1
print(args.run.name, args.group)
for k, c in total.items():
    print(" ", k, {w: round(100 * n / sum(c.values()), 1) for w, n in c.most_common()})
for k, c in each.items():
    print("     ", k, {w: round(100 * n / sum(c.values())) for w, n in c.most_common(4)})
