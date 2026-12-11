#!/usr/bin/env python3
"""When do two learned codes do the same thing? Signals of functional similarity, checked against the re-ARC programs.

The run's table holds a code for every training task (and view). Two tasks are similar in fact when their re-ARC programs use
the same primitive families (scripts/arc/primitive_labels.py): the Jaccard overlap of their family sets is the answer key.
For every pair of the 400 training tasks, four signals of similarity are computed with the trained model, weights untouched:

  vector      cosine similarity of the two table codes (the plain view);
  reading     cosine similarity of the programmer's readings of the two tasks' pairs (mean over `--examples` pairs);
  crossrun    execute the code of one task on the other task's inputs and score the other task's outputs: the mean cell
              log-probability, minus the same task's own code on its own inputs, averaged over both directions. 0 means each
              code does the other's job as well as its own;
  probes      execute both codes on the same `--probes` grids taken from all tasks and count the cells on which their outputs
              agree: what a code does to any grid, independent of either task's inputs.

Reported per signal: the Spearman correlation with the Jaccard overlap over all pairs; the AUC for telling pairs with overlap at
least 0.5 from pairs with overlap at most 0.1; and for each task, the overlap with its most similar other task by that signal,
averaged (chance is the mean overlap). Saved with the full matrices.

    python scripts/arc/code_similarity.py --run runs/arc30_refine3_given_moved_more_s0 --out docs/reports/2026-12-11-stream/similarity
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

from evals.arc import autocast, read_codes  # noqa: E402
from evaluate import load_run  # noqa: E402


def rank(a: np.ndarray) -> np.ndarray:
    order = a.argsort()
    r = np.empty(len(a))
    r[order] = np.arange(len(a))
    return r


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.corrcoef(rank(a), rank(b))[0, 1])


def auc(score: np.ndarray, positive: np.ndarray, negative: np.ndarray) -> float:
    s = np.concatenate([score[positive], score[negative]])
    y = np.concatenate([np.ones(positive.sum()), np.zeros(negative.sum())])
    r = rank(s)
    n1, n0 = y.sum(), len(y) - y.sum()
    return float((r[y == 1].sum() - n1 * (n1 - 1) / 2) / (n1 * n0))


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--train", type=Path, default=REPO / "data" / "arc" / "rearc_train_30.npz")
    parser.add_argument("--labels", type=Path, default=REPO / "data" / "arc" / "primitive_labels_30.npz")
    parser.add_argument("--examples", type=int, default=8)
    parser.add_argument("--probes", type=int, default=128)
    parser.add_argument("--batch", type=int, default=384)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    device = torch.device("cuda")
    model, config, step = load_run(args.run, device, args.checkpoint)
    with np.load(args.train) as f:
        task_of, names = f["task"], [str(n) for n in f["names"]]
        rng = np.random.default_rng(0)
        pick = np.stack([rng.choice(np.flatnonzero(task_of == t), args.examples, replace=False) for t in range(len(names))])     # (T,E)
        x = torch.from_numpy(f["inputs"][pick.flatten()]).long().view(len(names), args.examples, *f["inputs"].shape[1:]).to(device)
        y = torch.from_numpy(f["outputs"][pick.flatten()]).long().view(len(names), args.examples, *f["outputs"].shape[1:]).to(device)
        probe_rows = rng.choice(len(task_of), args.probes, replace=False)
        probes = torch.from_numpy(f["inputs"][probe_rows]).long().to(device)
    with np.load(args.labels) as g:
        if [str(n) for n in g["names"]] != names:
            raise SystemExit("labels are of another task list")
        labels = g["labels"].astype(bool)
    tasks = len(names)
    table = model.table.weight.detach().float().view(tasks, -1, model.code_dim)[:, 0]          # the plain view
    reading = read_codes(model, x.flatten(0, 1), y.flatten(0, 1), args.batch).view(tasks, args.examples, -1).mean(dim=1)

    # crossrun: loss[a, b] = mean cell log-probability of task b's outputs under code a on task b's inputs
    logp = torch.zeros(tasks, tasks, device=device)
    for b in range(tasks):
        xs, ys = x[b], y[b]                                                                     # (E,S,S)
        for a0 in range(0, tasks, max(args.batch // args.examples, 1)):
            a1 = min(tasks, a0 + max(args.batch // args.examples, 1))
            codes = table[a0:a1].repeat_interleave(args.examples, dim=0)
            with autocast(device):
                logits = model.execute(xs.repeat(a1 - a0, 1, 1), codes).float()
            lp = -F.cross_entropy(logits.flatten(0, 2), ys.repeat(a1 - a0, 1, 1).flatten(), reduction="none").view(a1 - a0, -1).mean(dim=1)
            logp[a0:a1, b] = lp.view(a1 - a0)
        if (b + 1) % 50 == 0:
            print(f"crossrun {b + 1}/{tasks}", flush=True)
    own = logp.diagonal()
    rel = logp - own[None, :]                                                                   # code a on task b, relative to b's own code
    crossrun = ((rel + rel.T) / 2).cpu().numpy()

    # probes: outputs of every code on the same grids
    outs = []
    for a0 in range(0, tasks, max(args.batch // args.probes, 1)):
        a1 = min(tasks, a0 + max(args.batch // args.probes, 1))
        with autocast(device):
            o = model.execute(probes.repeat(a1 - a0, 1, 1), table[a0:a1].repeat_interleave(args.probes, dim=0)).argmax(dim=-1)
        outs.append(o.view(a1 - a0, args.probes, -1).to(torch.uint8))
    outs = torch.cat(outs)                                                                      # (T,P,S*S)
    agree = torch.zeros(tasks, tasks, device=device)
    for a in range(tasks):
        same = outs[a][None] == outs                                                             # (T,P,S*S)
        some = (outs[a][None] != 10) | (outs != 10)                                              # cells where either output is not pad
        agree[a] = (same & some).flatten(1).sum(1).float() / some.flatten(1).sum(1).clamp(min=1).float()
    probes_sim = agree.cpu().numpy()

    cos = lambda m: (F.normalize(m, dim=1) @ F.normalize(m, dim=1).T).cpu().numpy()  # noqa: E731
    signals = {"vector": cos(table), "reading": cos(reading), "crossrun": crossrun, "probes": probes_sim}
    inter = labels.astype(np.float32) @ labels.T.astype(np.float32)
    union = labels.sum(1)[:, None] + labels.sum(1)[None, :] - inter
    jaccard = inter / np.maximum(union, 1)
    iu = np.triu_indices(tasks, 1)
    j = jaccard[iu]
    positive, negative = j >= 0.5, j <= 0.1
    report = {"run": args.run.name, "step": step, "tasks": tasks, "pairs": int(len(j)), "pairs_overlap_ge_0.5": int(positive.sum()), "pairs_overlap_le_0.1": int(negative.sum()),
              "mean_overlap": float(j.mean()), "signals": {}}
    for name, m in signals.items():
        s = m[iu]
        nn_overlap = []
        for t in range(tasks):
            row = m[t].copy()
            row[t] = -np.inf
            nn_overlap.append(jaccard[t, int(row.argmax())])
        report["signals"][name] = {"spearman_with_overlap": spearman(s, j), "auc_high_vs_low_overlap": auc(s, positive, negative),
                                   "nearest_task_overlap": float(np.mean(nn_overlap))}
        print(f"{name:9s} spearman {report['signals'][name]['spearman_with_overlap']:+.3f}  auc {report['signals'][name]['auc_high_vs_low_overlap']:.3f}  "
              f"nearest-task overlap {np.mean(nn_overlap):.3f} (chance {j.mean():.3f})", flush=True)
    # how often does a code do another task's job as well as that task's own code
    report["crossrun_share_within_0.05_of_own"] = float(((logp - own[None, :]) > -0.05).float().mean().item())
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "similarity.json").write_text(json.dumps(report, indent=1))
    np.savez_compressed(args.out / "similarity.npz", jaccard=jaccard, names=np.asarray(names), **signals)
    print(json.dumps({k: v for k, v in report.items() if k != "signals"}, indent=1))


if __name__ == "__main__":
    main()
