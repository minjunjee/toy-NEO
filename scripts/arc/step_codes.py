#!/usr/bin/env python3
"""What the codes of a model mean, measured on one-step pairs (data/arc/steps16.npz, scripts/arc/trace_steps.py).

For every step its code is read from its three held-out demonstration pairs (programmer, mean over pairs), weights frozen. Then:
  cross    every step's code is executed on every other step's demonstration inputs; a code "does" a step when it reproduces
           all three of its demonstrations. Reported for pairs of steps from different tasks with the same head primitive and with
           different heads: if codes mean operations, same-head pairs are done by each other's codes;
  reuse    for every step of a new task (source task 150 or more), whether some code of a trained step does it, and whether the
           code read from its own demonstrations does;
  book     with a codebook, the codebook entry nearest to each read code, and the normalised mutual information between entry and
           head primitive.
The steps of the same head are grouped as given by the program's head primitive, which is only a label: two fill steps may do
different things. Written: <run>/eval/step_codes.json.

    python scripts/arc/step_codes.py --run runs/arc16_steps_free_s0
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


def nmi(a, b) -> float:
    a, b = np.asarray(a), np.asarray(b)
    n = len(a)
    ca, cb, cab = Counter(a), Counter(b), Counter(zip(a, b))
    mi = sum(c / n * np.log((c / n) / (ca[x] / n * cb[y] / n)) for (x, y), c in cab.items())
    ha = -sum(c / n * np.log(c / n) for c in ca.values())
    hb = -sum(c / n * np.log(c / n) for c in cb.values())
    return float(2 * mi / (ha + hb)) if ha + hb > 0 else 0.0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--steps", type=Path, default=REPO / "data" / "arc" / "steps16.npz")
    parser.add_argument("--heldout", type=Path, default=REPO / "data" / "arc" / "steps16_heldout.npz")
    parser.add_argument("--name", default="step_codes")
    parser.add_argument("--new-from", type=int, default=150, help="source tasks from this number on are new")
    args = parser.parse_args()
    device = torch.device("cuda")
    model, config, step = load_run(args.run, device)
    s = np.load(args.steps)
    h = np.load(args.heldout)
    heads = np.array([str(s["primitives"][k]) for k in s["head"]])
    source = s["source_task"]
    n = len(heads)
    t = lambda a: torch.from_numpy(np.ascontiguousarray(a)).long().to(device)  # noqa: E731
    demos = [np.flatnonzero(h["demo_task"] == k) for k in range(n)]
    X = t(h["demo_inputs"]); Y = t(h["demo_outputs"])
    C = t(h["demo_contexts"]) if "demo_contexts" in h.files else None
    codes = torch.stack([read_ctx(model, X[d], Y[d], C[d] if C is not None else None, 64).mean(dim=0) for d in demos])
    # does code i reproduce all demonstrations of step j
    does = np.zeros((n, n), dtype=bool)
    dtype = next(model.parameters()).dtype
    for j in range(n):
        d = demos[j]
        xj, yj = X[d], Y[d]
        m = len(d)
        x = xj.repeat(n, 1, 1)
        c = codes.repeat_interleave(m, dim=0)
        cx = C[d].repeat(n, 1, 1) if C is not None else None
        right = (predict_ctx(model, x, c.to(dtype), cx, 512) == yj.repeat(n, 1, 1)).flatten(1).all(dim=1).view(n, m).all(dim=1)
        does[:, j] = right.cpu().numpy()
    own = np.diag(does)
    new = source >= args.new_from
    out = {"run": str(args.run.name), "step": step, "steps": n, "new_steps": int(new.sum())}
    out["own code does its step, trained steps"] = float(own[~new].mean())
    out["own code does its step, new steps"] = float(own[new].mean())
    same = (heads[:, None] == heads[None, :]) & (source[:, None] != source[None, :])
    diff = (heads[:, None] != heads[None, :])
    ok = own[None, :]                                   # only steps whose own code does them
    out["another task's same-head code does the step"] = float(does[same & ok].mean())
    out["a different-head code does the step"] = float(does[diff & ok].mean())
    per_head = {}
    for head in sorted(set(heads)):
        m = (heads[:, None] == head) & (heads[None, :] == head) & (source[:, None] != source[None, :]) & ok
        if m.sum() >= 4:
            per_head[head] = (float(does[m].mean()), int(m.sum()))
    out["same-head reuse by head"] = dict(sorted(per_head.items(), key=lambda kv: -kv[1][1])[:20])
    trained = ~new
    some_trained = does[trained][:, new].any(axis=0)
    out["new steps done by some trained step's code"] = float(some_trained.mean())
    out["new steps done by their own read code"] = float(own[new].mean())
    out["new steps done by either"] = float((some_trained | own[new]).mean())
    if getattr(model, "book", None) is not None:
        with torch.no_grad():
            entry = torch.cdist(codes.to(model.book.weight.dtype), model.book.weight).argmin(dim=1).cpu().numpy()
        out["codebook entries used"] = int(len(set(entry)))
        out["nmi(entry, head)"] = nmi(entry, heads)
        out["nmi(entry, source task)"] = nmi(entry, source)
    for k, v in out.items():
        print(f"{k}: {v}")
    (args.run / "eval").mkdir(exist_ok=True)
    np.savez_compressed(args.run / "eval" / f"{args.name}_does.npz", does=does, heads=heads, source=source)
    (args.run / "eval" / f"{args.name}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
