#!/usr/bin/env python3
"""How sure is a 16-cell model of a task's code, and do similar tasks get similar codes? For runs trained on the first 100 tasks.

For every re-ARC task (the first 100, trained on, and 100 to 202, new), the programmer reads `--draws` random sets of 3 pairs
of the task's unseen examples (rearc_heldout_16.npz). Reported, for trained and for new tasks:
  consistency   mean cosine between each reading and the task's mean reading: 1 when every set of pairs gives the same code;
  separation    mean cosine between the mean readings of two different tasks: low when tasks are told apart;
  concept auc   from the mean readings, the AUC of telling task pairs whose re-ARC families overlap at least 0.5 from pairs
                that overlap at most 0.1 (scripts/arc/primitive_labels.py): similar concepts, similar codes.

    python scripts/arc/code_confidence.py arc16_ntasks100_k4_s0 arc16_ntasks100_k16_s0 arc16_ntasks100_k64_s0 arc16_ntasks100_s0
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts" / "arc"))
from evals.arc import read_codes  # noqa: E402
from evaluate import load_run  # noqa: E402
from code_similarity import auc  # noqa: E402


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+")
    parser.add_argument("--draws", type=int, default=8)
    args = parser.parse_args()
    device = torch.device("cuda")
    held = np.load(REPO / "data" / "arc" / "rearc_heldout_16.npz")
    labels = np.load(REPO / "data" / "arc" / "primitive_labels_16.npz")["labels"].astype(float)
    tasks = len(held["names"])
    rng = np.random.default_rng(0)
    pools = []
    for t in range(tasks):
        x = np.concatenate([held["demo_inputs"][held["demo_task"] == t], held["test_inputs"][held["test_task"] == t]])
        y = np.concatenate([held["demo_outputs"][held["demo_task"] == t], held["test_outputs"][held["test_task"] == t]])
        pools.append((x, y))
    picks = [[rng.choice(len(pools[t][0]), 3, replace=False) for _ in range(args.draws)] for t in range(tasks)]
    inter = labels @ labels.T
    jac = inter / np.maximum(labels.sum(1)[:, None] + labels.sum(1)[None] - inter, 1)
    report = {}
    for run in args.runs:
        model, _, _ = load_run(REPO / "runs" / run, device)
        xs = np.stack([pools[t][0][p] for t in range(tasks) for p in picks[t]])          # (T*D,3,S,S)
        ys = np.stack([pools[t][1][p] for t in range(tasks) for p in picks[t]])
        codes = read_codes(model, torch.from_numpy(xs).long().flatten(0, 1).to(device), torch.from_numpy(ys).long().flatten(0, 1).to(device), 512)
        codes = codes.view(tasks, args.draws, 3, -1).mean(dim=2)                              # a reading = mean over its 3 pairs
        mean = codes.mean(dim=1)
        consistency = F.cosine_similarity(codes, mean[:, None], dim=-1).mean(dim=1).cpu().numpy()
        m = F.normalize(mean, dim=-1)
        sim = (m @ m.T).cpu().numpy()
        out = {}
        for part, sel in (("trained", np.arange(tasks) < 100), ("new", np.arange(tasks) >= 100)):
            idx = np.flatnonzero(sel)
            sub = sim[np.ix_(idx, idx)]
            iu = np.triu_indices(len(idx), 1)
            j = jac[np.ix_(idx, idx)][iu]
            out[part] = {"consistency": float(consistency[idx].mean()), "separation": float(sub[iu].mean()),
                         "concept_auc": auc(sub[iu], j >= 0.5, j <= 0.1)}
        report[run] = out
        print(run, json.dumps({k: {kk: round(vv, 3) for kk, vv in v.items()} for k, v in out.items()}))
    (REPO / "docs" / "reports" / "2026-12-11-stream" / "code_confidence.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
