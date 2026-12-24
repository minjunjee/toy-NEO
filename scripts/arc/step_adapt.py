#!/usr/bin/env python3
"""A new primitive learned with the weights: for every step of a new task, all parts of a step model are trained on its three
held-out demonstrations seen through random views (symmetries and colour permutations) for --steps steps, each pair predicted from
the other pairs' code as in training; then the tests are answered with the code read from the demonstrations. The weights are put
back after every step. Reported for steps a trained step's code already does (known primitives) and for the others.

    python scripts/arc/step_adapt.py --run runs/arc16_csteps_free_s0 --steps-file data/arc/csteps16.npz --heldout data/arc/csteps16_heldout.npz
"""
from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts" / "arc"))
from data.arc_tasks import PAD, color_tables, transform  # noqa: E402
from evals.arc import autocast, predict, read_codes  # noqa: E402
from evaluate import load_run  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--steps-file", type=Path, help="one-step pairs file; without it the tasks of --tasks in --heldout are used, all counted as new")
    parser.add_argument("--tasks", type=int, nargs=2)
    parser.add_argument("--heldout", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--views", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--new-from", type=int, default=150)
    args = parser.parse_args()
    device = torch.device("cuda")
    model, config, _ = load_run(args.run, device)
    base = copy.deepcopy(model.state_dict())
    h = np.load(args.heldout)
    if args.steps_file:
        s = np.load(args.steps_file)
        does = np.load(args.run / "eval" / "step_codes_does.npz")["does"]
        src = s["source_task"]
        covered = does[src < args.new_from].any(axis=0)
        items = np.flatnonzero(src >= args.new_from)
    else:
        items = np.arange(*args.tasks)
        covered = np.zeros(items.max() + 1, dtype=bool)
    tables = color_tables(8, 0)
    size = h["demo_inputs"].shape[-1]
    ctx = "demo_contexts" in h.files
    t = lambda a: torch.from_numpy(np.ascontiguousarray(a)).long().to(device)  # noqa: E731
    rng = np.random.default_rng(0)
    res = {"known": [], "new": []}

    def shape(g):
        m = g != PAD
        return int(m.any(1).sum()), int(m.any(0).sum())

    for j in items:
        model.load_state_dict(base)
        d, q = np.flatnonzero(h["demo_task"] == j), np.flatnonzero(h["test_task"] == j)
        ins, outs = h["demo_inputs"][d], h["demo_outputs"][d]
        cons = h["demo_contexts"][d] if ctx else ins
        opt = torch.optim.Adam(model.parameters(), lr=args.lr)
        model.train()
        for _ in range(args.steps):
            X = np.full((args.views, len(d), size, size), PAD, np.uint8); Y = X.copy(); C = X.copy()
            for v in range(args.views):
                sym, tab = int(rng.integers(8)), tables[int(rng.integers(len(tables)))]
                for i in range(len(d)):
                    X[v, i] = transform(ins[i], *shape(ins[i]), sym, tab, size)
                    Y[v, i] = transform(outs[i], *shape(outs[i]), sym, tab, size)
                    C[v, i] = transform(cons[i], *shape(cons[i]), sym, tab, size)
            batch = {"inputs": t(X), "outputs": t(Y), "mask": torch.ones(args.views, len(d), dtype=torch.bool, device=device),
                     "task": torch.full((args.views,), -1, device=device), "variant": torch.zeros(args.views, dtype=torch.long, device=device)}
            if ctx:
                batch["contexts"] = t(C)
            with autocast(device):
                out = model(batch, 10 ** 9)
                loss = sum(F.cross_entropy(lg[out.valid].float().flatten(0, 2), out.targets[out.valid].flatten()) for lg in out.logits_by_loop) / len(out.logits_by_loop)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        model.eval()
        dx, dy, qx, qy = t(ins), t(outs), t(h["test_inputs"][q]), t(h["test_outputs"][q])
        if ctx:
            model.encoder.current = t(cons)
        code = read_codes(model, dx, dy, 64).mean(dim=0, keepdim=True)
        if ctx:
            model.encoder.current = t(h["test_contexts"][q])
        right = float((predict(model, qx, code.expand(len(q), -1), 64) == qy).flatten(1).all(dim=1).float().mean())
        if ctx:
            model.encoder.current = None
        res["known" if covered[j] else "new"].append(right)
    for k, v in res.items():
        print(f"{k} primitives: {len(v)} steps; tests right after {args.steps} steps of training on the demonstrations {100 * np.mean(v):.1f}%")


if __name__ == "__main__":
    main()
