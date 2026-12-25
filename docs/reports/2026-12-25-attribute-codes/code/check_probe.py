"""Checks of the probe on known rules of seed 3 (early models, no held out pair is asked). CPU.

    python code/check_probe.py --run runs/early_A
The codes of a known part are taken away, so that part is as good as new. FIND must then fail, the search in views must find it in a view,
and the queries must come out right. Also: a sum of codes for a known part, made without that part's own code (what A_told tries).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

import parts
import probe
import fewshot
from model import Learner, nets
from parts import WHAT_PARTS

parser = argparse.ArgumentParser(); parser.add_argument("--run", type=Path, required=True); run = parser.parse_args().run
torch.manual_seed(0); probe.CHUNK = fewshot.CHUNK = 1024
saved = torch.load(run / "model.pt", map_location="cpu", weights_only=False)
rules = [tuple(r) for r in saved["rules"]]
model = Learner(saved["args"]["arm"], len(rules), saved["args"]["reader"]); model.load_state_dict(saved["model"]); model.eval().requires_grad_(False)
known = probe.Known(model, rules)
folder = parts.DATA / f"{saved['args']['split']}_s{saved['args']['seed']}"
meta = json.loads((folder / "tests.json").read_text())
for name in ("recolour_3", "slide_right", "outline_2"):
    at = [i for i, t in enumerate(meta["tests"]) if t["group"] == "known" and t["what"] == name]
    if not at:
        print(name, "is not a known test"); continue
    with np.load(folder / "tests.npz") as f:
        asked = probe.Asked(f["x"][at][:, :52], f["y"][at][:, :52], f["support"][at][:, :2], [tuple(meta["tests"][i]["rule"]) for i in at], probe.POOL, torch.device("cpu"))
    everything = known.what_codes
    if model.arm == "A":
        entry = model.what.entry.tolist()
        gone = {entry[i] for i, (_, b) in enumerate(rules) if parts.world.WHAT[b] == name}
        known.what_codes = torch.stack([model.what.book[e] for e in model.what.used().tolist() if e not in gone])
    else:
        out = known.act_entry(WHAT_PARTS[parts.world.WHAT.index(name)][0], None), known.value_entry(None, WHAT_PARTS[parts.world.WHAT.index(name)][1])
        keep = ~((known.halves[:, 0] == out[0]) & (known.halves[:, 1] == out[1]))
        known.what_codes, halves, known.halves = known.what_codes[keep], known.halves, known.halves[keep]
    row = probe.ask(model, known, asked, False, nets.Views("cpu"))[0]
    known.what_codes = everything
    if model.arm != "A":
        known.halves = halves
    print(name, {k: v for k, v in row.items() if "find" in k or "views" in k or "arith" in k or "together, right" in k or k == "chosen"})
if model.arm == "A":
    code, all_sums, have = known.part_codes(), parts.sums(rules), parts.groups(rules)
    print("sums:", len(probe.Known(model, rules, True).what_codes) - len(everything), "new cells beside", len(everything), "codes")
