#!/usr/bin/env python3
"""Solve whole tasks with a model trained on one-step pairs, weights frozen: a program is a sequence of known step codes.

The codes are read by the programmer from the held-out demonstration pairs of the trained steps (data/arc/steps16_heldout.npz,
steps of source tasks below --new-from), and optionally the codebook entries. A task's demonstration inputs are run through the
executor under one code, the argmax grid is fed to the next, and so on. Beam search: at every length the --beam programs whose
outputs agree most with the demonstration outputs (share of cells) are extended by every code. A program solves the
demonstrations when it reproduces all of them; the first such program, shortest first and then by agreement, answers the tests.
Also reported: the code read from the task's own demonstrations (one step), for comparison with the task-level models.

    python scripts/arc/step_search.py --run runs/arc16_steps_free_s0 --file data/arc/rearc_heldout_16.npz --tasks 150 203
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts" / "arc"))
from evals.arc import predict, read_codes  # noqa: E402
from evaluate import load_run  # noqa: E402


def with_context(model, contexts):
    """Set the context grids the next encodings use (models/neo_arc_context.py); a model without contexts ignores it."""
    if hasattr(model.encoder, "current"):
        model.encoder.current = contexts


def read_ctx(model, x, y, c, batch):
    with_context(model, c)
    try:
        return read_codes(model, x, y, batch)
    finally:
        with_context(model, None)


def predict_ctx(model, x, code, c, batch):
    if c is None or not hasattr(model.encoder, "current"):
        return predict(model, x, code, batch)
    out = []
    for i in range(0, len(x), batch):
        with_context(model, c[i: i + batch])
        out.append(predict(model, x[i: i + batch], code[i: i + batch], batch))
    with_context(model, None)
    return torch.cat(out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--file", type=Path, required=True)
    parser.add_argument("--tasks", type=int, nargs=2, default=None, help="task range [lo, hi) of the file")
    parser.add_argument("--steps", type=Path, default=REPO / "data" / "arc" / "steps16.npz")
    parser.add_argument("--steps-heldout", type=Path, default=REPO / "data" / "arc" / "steps16_heldout.npz")
    # for a context model pass --steps data/arc/csteps16.npz --steps-heldout data/arc/csteps16_heldout.npz; the task's input is the context of every step
    parser.add_argument("--new-from", type=int, default=150)
    parser.add_argument("--length", type=int, default=3)
    parser.add_argument("--beam", type=int, default=16)
    parser.add_argument("--book", action="store_true", help="also use the codebook entries as codes")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    device = torch.device("cuda")
    model, config, step = load_run(args.run, device)
    dtype = next(model.parameters()).dtype
    t = lambda a: torch.from_numpy(np.ascontiguousarray(a)).long().to(device)  # noqa: E731
    s, sh = np.load(args.steps), np.load(args.steps_heldout)
    trained = np.flatnonzero(s["source_task"] < args.new_from)
    ctx = "demo_contexts" in sh.files
    pool = torch.stack([read_ctx(model, t(sh["demo_inputs"][d]), t(sh["demo_outputs"][d]), t(sh["demo_contexts"][d]) if ctx else None, 64).mean(dim=0)
                        for d in (np.flatnonzero(sh["demo_task"] == k) for k in trained)])
    if args.book and getattr(model, "book", None) is not None:
        pool = torch.cat([pool, model.book.weight.float()])
    pool = pool.to(dtype)
    K = len(pool)
    f = np.load(args.file)
    lo, hi = args.tasks if args.tasks else (0, len(f["names"]))
    results = []
    for k in range(lo, hi):
        d, q = np.flatnonzero(f["demo_task"] == k), np.flatnonzero(f["test_task"] == k)
        if len(d) == 0 or len(q) == 0:
            continue
        dx, dy, qx, qy = t(f["demo_inputs"][d]), t(f["demo_outputs"][d]), t(f["test_inputs"][q]), t(f["test_outputs"][q])
        m = len(d)
        own = read_ctx(model, dx, dy, dx, 64).mean(dim=0, keepdim=True).to(dtype)
        own_test = float((predict_ctx(model, qx, own.expand(len(q), -1), qx, 64) == qy).flatten(1).all(dim=1).float().mean())
        beams = [((), dx)]                      # program, its outputs on the demonstrations
        found = None
        for length in range(1, args.length + 1):
            scored = []
            for prog, state in beams:
                x = state.repeat(K, 1, 1)
                c = pool.repeat_interleave(m, dim=0)
                outs = predict_ctx(model, x, c, dx.repeat(K, 1, 1), 512).view(K, m, *state.shape[1:])
                agree = (outs == dy[None]).float().flatten(2).mean(dim=2).mean(dim=1)
                exact = (outs == dy[None]).flatten(2).all(dim=2).all(dim=1)
                for i in torch.nonzero(exact).flatten().tolist():
                    if found is None:
                        found = prog + (i,)
                for i in torch.topk(agree, min(args.beam, K)).indices.tolist():
                    scored.append((float(agree[i]), prog + (i,), outs[i]))
            if found is not None:
                break
            scored.sort(key=lambda z: -z[0])
            beams = [(p, o) for _, p, o in scored[: args.beam]]
        test_right = 0.0
        if found is not None:
            state = qx
            for i in found:
                state = predict_ctx(model, state, pool[i].expand(len(state), -1), qx, 64)
            test_right = float((state == qy).flatten(1).all(dim=1).float().mean())
        results.append({"task": int(k), "name": str(f["names"][k]), "own_read_test": own_test, "program": list(found) if found else None,
                        "demos_solved": found is not None, "test_right": test_right})
    n = len(results)
    out = {"run": args.run.name, "file": args.file.name, "tasks": n, "codes": K, "length": args.length, "beam": args.beam,
           "own read code, tests right": float(np.mean([r["own_read_test"] for r in results])),
           "program found that reproduces the demonstrations": float(np.mean([r["demos_solved"] for r in results])),
           "program, tests right": float(np.mean([r["test_right"] for r in results])),
           "program lengths": dict(sorted({str(len(r["program"])): sum(1 for x in results if x["program"] and len(x["program"]) == len(r["program"]))
                                           for r in results if r["program"]}.items())),
           "per_task": results}
    for key, v in out.items():
        if key != "per_task":
            print(f"{key}: {v}")
    if args.out:
        args.out.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
