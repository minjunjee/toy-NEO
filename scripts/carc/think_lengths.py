#!/usr/bin/env python3
"""How long the programs a trained thinking programmer finds are (scripts/carc/think.py), against the length of the task.

Test bed (data from scripts/carc/depth_tasks.py): for each task length, the lengths of the programs found at a budget. Long dreams
(random code programs of 5 to 8 steps, as in the rounds of think.py): the length found against the length of the dream's own
program; a found program shorter than the dream's means the dream could be done in fewer steps with the codes there are.

    python scripts/carc/think_lengths.py --run runs/carc10_hard_neo_em_k32_nc_s0 --weights runs/think_s0/thinking_round2.pt --tasks data/carc/depth_tasks.npz
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "carc"))
import think as th  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--budget", type=int, default=1024)
    parser.add_argument("--dreams", type=int, default=600)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    device = torch.device("cuda")
    model, _, _ = th.load_run(args.run, device)
    with np.load(REPO / "data/carc/carchard1860nc_train_steps.npz") as f:
        dreams = th.Dreams(model, f["inputs"][:200_000], device)
    net = th.Programmer(model.size).to(device)
    net.load_state_dict(torch.load(args.weights, map_location=device)); net.eval()
    with np.load(args.tasks) as f:
        tasks = {k: f[k] for k in f.files}
    t = lambda a: torch.tensor(a, device=device).long()  # noqa: E731
    width = max(1, args.budget // 10)
    out = {"weights": str(args.weights), "budget": args.budget, "test bed": {}, "long dreams": {}}
    for length in sorted(set(tasks["length"].tolist())):
        idx = np.flatnonzero(tasks["length"] == length)[:100]
        found = Counter()
        for e in idx:
            p, _ = th.think_search(net, dreams, t(tasks["study_x"][e]), t(tasks["study_y"][e]), width, length + 2, args.budget)
            found["not found" if p is None else int((p >= 0).sum())] += 1
        out["test bed"][str(length)] = dict(sorted(found.items(), key=lambda kv: str(kv[0])))
        print("test bed length", length, out["test bed"][str(length)], flush=True)
    torch.manual_seed(7)
    path, prog, length, keep = dreams.make(args.dreams, 5, 8)
    path, prog, length = path[keep], prog[keep], length[keep]
    table = {}
    for e in range(len(prog)):
        p, _ = th.think_search(net, dreams, path[e, 0], path[e, int(length[e])], width, int(length[e]) + 2, args.budget)
        row = table.setdefault(str(int(length[e])), Counter())
        row["not found" if p is None else int((p >= 0).sum())] += 1
    out["long dreams"] = {k: dict(sorted(v.items(), key=lambda kv: str(kv[0]))) for k, v in sorted(table.items())}
    print("long dreams, own length: found lengths", json.dumps(out["long dreams"]), flush=True)
    if args.out:
        args.out.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
