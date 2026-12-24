#!/usr/bin/env python3
"""Where the next-object step of a Phase B step model (scripts/arc/typed_executor.py) fails on held-out rows: the last row (nothing
left) against rows with an object to output, by the size of that object, by the cells already taken, and what a miss looks like
(first cell right, more cells than the object, part of it).

    python scripts/arc/typed_split_report.py --steps data/arc/typed_steps16_b.npz --run runs/typed_exec_b_s0
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from typed_executor import FIELDS, build, held_out, loss_and_right  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--steps", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--held", type=int, default=10)
    args = parser.parse_args()
    d = dict(np.load(args.steps))
    idx = np.flatnonzero(held_out(d["task"], d["example"], args.held) & (d["type"] == 3))
    device = torch.device("cuda")
    saved = torch.load(args.run / "executor.pt", map_location=device)
    model = build(saved).to(device); model.load_state_dict(saved["state"]); model.eval()
    gpu = [torch.from_numpy(np.ascontiguousarray(d[k])).to(device) for k in FIELDS]
    right, pred = [], []
    with torch.no_grad():
        for s in range(0, len(idx), 1024):
            j = torch.tensor(idx[s: s + 1024], device=device)
            b = [t[j] for t in gpu]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                _, r = loss_and_right(model, b)
                _, lm, _ = model(*[x.long() for x in b[:4]], b[8].long())
            right.append(r.cpu().numpy()); pred.append(lm.argmax(-1).cpu().numpy())
    right, pred = np.concatenate(right), np.concatenate(pred)
    tgt = d["out_mask"][idx].reshape(len(idx), -1)
    size, taken = (tgt != 0).sum(1), d["done"][idx].reshape(len(idx), -1).sum(1)
    last = size == 0
    out = {"held-out next-object rows": int(len(idx)), "exact %": round(100 * float(right.mean()), 2),
           "last row, nothing left": [int(last.sum()), round(100 * float(right[last].mean()), 1)],
           "an object to output": [int((~last).sum()), round(100 * float(right[~last].mean()), 1)]}
    for lo, hi in ((1, 2), (2, 5), (5, 10), (10, 20), (20, 50), (50, 300)):
        m = ~last & (size >= lo) & (size < hi)
        out[f"object of {lo} to {hi - 1} cells"] = [int(m.sum()), round(100 * float(right[m].mean()), 1)]
    for lo, hi in ((0, 1), (1, 10), (10, 40), (40, 300)):
        m = (taken >= lo) & (taken < hi)
        out[f"cells taken {lo} to {hi - 1}"] = [int(m.sum()), round(100 * float(right[m].mean()), 1)]
    w = ~right & ~last
    p, t = pred[w] != 0, tgt[w] != 0
    inter, pc, tc = (p & t).sum(1), p.sum(1), t.sum(1)
    first = [len(np.flatnonzero(a)) > 0 and np.flatnonzero(a)[0] == np.flatnonzero(b)[0] for a, b in zip(pred[w], tgt[w])]
    out["misses with an object to output"] = {"count": int(w.sum()), "first cell right": int(sum(first)), "covers it and adds cells": int(((inter == tc) & (pc > tc)).sum()),
                                              "part of it only": int(((inter < tc) & (inter == pc)).sum()), "right cells, wrong colour mark": int((p == t).all(1).sum())}
    print(json.dumps(out, indent=1))
    (args.run / "split_report.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
