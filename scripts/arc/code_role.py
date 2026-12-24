#!/usr/bin/env python3
"""What the code does in a trained model, on the unseen examples of its training tasks (heldout split, tasks it was trained on).

The test inputs of every task are executed, weights frozen, under five codes:
  own      the task's own code from the table (view 0), what training used;
  read     the programmer's reading of the task's demonstration pairs (mean over pairs);
  other    the table code of another task (task t gets task t+1's);
  mean     the mean of all table codes of view 0, the same code for every task;
  zero     a code of zeros.
Exact whole-grid accuracy over test pairs. If other, mean or zero solve many tasks, the executor finds the rule from the test
input alone and the code is not where the task is held; if only own does, the code names the task.

    python scripts/arc/code_role.py --run runs/arc30_refine3_given_moved_more_s0
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts" / "arc"))
from evals.arc import predict, read_codes  # noqa: E402
from evaluate import load_run  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--file", type=Path, default=REPO / "data" / "arc" / "rearc_heldout_30.npz")
    parser.add_argument("--tasks", type=int, default=400)
    args = parser.parse_args()
    device = torch.device("cuda")
    model, config, step = load_run(args.run, device)
    f = np.load(args.file)
    t = lambda a: torch.from_numpy(np.ascontiguousarray(a)).long().to(device)  # noqa: E731
    variants = config["model"].get("variants", 1)
    tasks = min(args.tasks, len(f["names"]))
    with torch.no_grad():
        table = model.table.weight.float()[torch.arange(tasks, device=device) * variants]      # view 0 of every task
    mean = table.mean(dim=0, keepdim=True)
    rows = np.flatnonzero(f["test_task"] < tasks)
    x, y, task = t(f["test_inputs"][rows]), t(f["test_outputs"][rows]), t(f["test_task"][rows])
    read = torch.zeros(tasks, table.shape[1], device=device)
    for k in range(tasks):
        d = np.flatnonzero(f["demo_task"] == k)
        read[k] = read_codes(model, t(f["demo_inputs"][d]), t(f["demo_outputs"][d]), 64).mean(dim=0)
    codes = {"own": table[task], "read": read[task], "other": table[(task + 1) % tasks], "mean": mean.expand(len(x), -1),
             "zero": torch.zeros(len(x), table.shape[1], device=device)}
    print(f"{args.run.name} step {step}: {len(x)} test pairs of {tasks} trained tasks")
    for name, code in codes.items():
        right = (predict(model, x, code.to(model.table.weight.dtype), 64) == y).flatten(1).all(dim=1).float().cpu().numpy()
        per_task = np.array([right[(task.cpu().numpy() == k)].mean() for k in range(tasks)])
        print(f"  {name:6s} test pairs {100 * right.mean():5.1f}%   tasks with every test right {100 * (per_task == 1).mean():5.1f}%")


if __name__ == "__main__":
    main()
