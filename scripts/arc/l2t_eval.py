#!/usr/bin/env python3
"""Frozen support-to-query evaluation, as Learning to Theorize evaluates NEO: a task's demonstration pairs are the support, its tests
the queries. Weights are never changed.

For a step model (models/neo_arc_l2t.py) the program is built on the support: at every step the programmer proposes an operation for
every demonstration from its current and target states, the proposals are averaged, the codebook quantizes the mean, and the executor
applies that code to the demonstrations and to the test inputs alike. The length is the shortest at which every demonstration is
reproduced, otherwise the one with the smallest support loss times mdl^length; the test answer is the test state at that length.
For a one-code model (models/neo_arc.py and descendants) the code is the programmer's reading of the demonstrations, as before.
One view, one guess. Also reported: the share of tasks whose demonstrations the program reproduces, and the chosen lengths.

    python scripts/arc/l2t_eval.py --run runs/arc16_l2t_book_s0 --file data/arc/rearc_heldout_16.npz --tasks 150 203
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts" / "arc"))
from evals.arc import autocast, predict, read_codes  # noqa: E402
from evaluate import load_run  # noqa: E402


@torch.no_grad()
def l2t_task(model, dx, dy, qx):
    with autocast(dx.device):
        cur_d, tgt_d, cur_q = model.encoder(dx), model.encoder(dy), model.encoder(qx)
        outs_d, outs_q, losses = [], [], []
        for _ in range(model.max_steps):
            prop = model.proposals(cur_d, tgt_d, dx).mean(dim=0, keepdim=True)
            code_d, code_q = prop.expand(len(dx), -1), prop.expand(len(qx), -1)
            cur_d, cur_q = model.step(cur_d, code_d, dx), model.step(cur_q, code_q, qx)
            ld, lq = model.decoder(cur_d), model.decoder(cur_q)
            outs_d.append(ld.argmax(dim=-1)); outs_q.append(lq.argmax(dim=-1))
            if getattr(model, "reencode", False):          # only a grid passes to the next step
                cur_d, cur_q = model.encoder(outs_d[-1]), model.encoder(outs_q[-1])
            losses.append(float(F.cross_entropy(ld.float().flatten(1, 2).transpose(1, 2), dy.flatten(1))))
    exact = [bool((o == dy).flatten(1).all(dim=1).all()) for o in outs_d]
    if any(exact):
        length = exact.index(True)
    else:
        length = int(np.argmin([l * model.mdl ** (t + 1) for t, l in enumerate(losses)]))
    return outs_q[length], length + 1, any(exact)


@torch.no_grad()
def mono_task(model, dx, dy, qx):
    code = read_codes(model, dx, dy, 64).mean(dim=0, keepdim=True)
    demo = predict(model, dx, code.expand(len(dx), -1), 64)
    return predict(model, qx, code.expand(len(qx), -1), 64), 1, bool((demo == dy).flatten(1).all(dim=1).all())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--file", type=Path, required=True)
    parser.add_argument("--tasks", type=int, nargs=2)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    device = torch.device("cuda")
    model, config, step = load_run(args.run, device)
    is_l2t = hasattr(model, "max_steps")
    f = np.load(args.file)
    t = lambda a: torch.from_numpy(np.ascontiguousarray(a)).long().to(device)  # noqa: E731
    lo, hi = args.tasks if args.tasks else (0, len(f["names"]))
    rows = []
    for k in range(lo, hi):
        d, q = np.flatnonzero(f["demo_task"] == k), np.flatnonzero(f["test_task"] == k)
        if len(d) == 0 or len(q) == 0:
            continue
        dx, dy, qx, qy = t(f["demo_inputs"][d]), t(f["demo_outputs"][d]), t(f["test_inputs"][q]), t(f["test_outputs"][q])
        answer, length, support = (l2t_task if is_l2t else mono_task)(model, dx, dy, qx)
        right = (answer == qy).flatten(1).all(dim=1).float().mean().item()
        rows.append({"task": k, "name": str(f["names"][k]), "right": right, "length": length, "support_reproduced": support})
    out = {"run": args.run.name, "step": step, "file": args.file.name, "tasks": len(rows),
           "tests right": float(np.mean([r["right"] for r in rows])),
           "support reproduced": float(np.mean([r["support_reproduced"] for r in rows])),
           "tests right where the support is reproduced": float(np.mean([r["right"] for r in rows if r["support_reproduced"]])) if any(r["support_reproduced"] for r in rows) else None,
           "lengths": dict(sorted(Counter(r["length"] for r in rows).items())), "per_task": rows}
    for key, v in out.items():
        if key != "per_task":
            print(f"{key}: {v}")
    if args.out:
        args.out.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
