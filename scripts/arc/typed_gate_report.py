#!/usr/bin/env python3
"""Where the typed step model (scripts/arc/typed_executor.py) fails on held-out steps: exact share per operation, grouped by how many
training steps the operation has and by how many tasks use it, per type; and the most frequent operations that fail most.

    python scripts/arc/typed_gate_report.py --steps data/arc/typed_steps16_v2.npz --run runs/typed_exec_v2_s0
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from typed_executor import FIELDS, TYPES, build, held_out, loss_and_right  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--steps", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--held", type=int, default=10)
    parser.add_argument("--show", nargs="*", default=[], help="also list held-out exact %% of every operation whose text starts with one of these")
    args = parser.parse_args()
    device = torch.device("cuda")
    with np.load(args.steps) as f:
        d = {k: f[k] for k in f.files}
    saved = torch.load(args.run / "executor.pt", map_location=device)
    model = build(saved).to(device)
    model.load_state_dict(saved["state"]); model.eval()
    held = held_out(d["task"], d["example"], args.held)
    if "done" not in d:
        d["done"] = np.zeros_like(d["out_mask"])
    gpu = [torch.from_numpy(np.ascontiguousarray(d[k])).to(device) for k in FIELDS]
    test = np.flatnonzero(held)
    right = []
    with torch.no_grad():
        for s in range(0, len(test), 1024):
            j = torch.tensor(test[s: s + 1024], device=device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                _, r = loss_and_right(model, [t[j] for t in gpu])
            right.append(r.cpu().numpy())
    right = np.concatenate(right)
    ops = d["op"][test]
    train_count = np.bincount(d["op"][~held], minlength=len(d["ops"]))
    tasks_of = defaultdict(set)
    for o, t in zip(d["op"], d["task"]):
        tasks_of[int(o)].add(int(t))
    names = {k: n for k, n in TYPES if bool((d["type"] == k).any())}
    out = {}
    for k, name in names.items():
        sel = d["type"][test] == k
        rows = {}
        for lo, hi in ((0, 60), (60, 300), (300, 3000), (3000, 10**9)):
            m = sel & (train_count[ops] >= lo) & (train_count[ops] < hi)
            if m.any():
                rows[f"ops with {lo} to {hi} training steps"] = {"held-out steps": int(m.sum()), "exact %": round(100 * float(right[m].mean()), 1)}
        for label, cond in (("op used by one task", lambda o: len(tasks_of[o]) == 1), ("op used by two or more tasks", lambda o: len(tasks_of[o]) >= 2)):
            m = sel & np.array([cond(int(o)) for o in ops])
            if m.any():
                rows[label] = {"held-out steps": int(m.sum()), "exact %": round(100 * float(right[m].mean()), 1)}
        miss = defaultdict(lambda: [0, 0])
        for o, r in zip(ops[sel], right[sel]):
            miss[int(o)][0] += 1; miss[int(o)][1] += int(not r)
        worst = sorted(miss.items(), key=lambda kv: -kv[1][1])[:8]
        rows["ops with the most held-out misses"] = [[str(d["ops"][o])[:90], n, m, len(tasks_of[o])] for o, (n, m) in worst]
        out[name] = rows
    if args.show:
        shown = []
        for o in np.unique(ops):
            name = str(d["ops"][o])
            if any(name.startswith(p) for p in args.show):
                m = ops == o
                shown.append([name[:90], int(m.sum()), round(100 * float(right[m].mean()), 1), int(train_count[o]), len(tasks_of[int(o)])])
        out["named operations: text, held-out steps, exact %, training steps, tasks"] = sorted(shown, key=lambda r: -r[1])
    print(json.dumps(out, indent=1))
    (args.run / "gate1_breakdown.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
