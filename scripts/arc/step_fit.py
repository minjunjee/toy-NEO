#!/usr/bin/env python3
"""How cheaply a step model takes a new primitive as a code, weights frozen (models/neo_arc_context.py or neo_arc on steps).

For every step of a new task (source task 150 or more) the code is read from its three held-out demonstrations and then moved by
Adam on them for --fit-steps steps; the two held-out tests of the step are run under it. Reported for steps that some trained step's
code already does (known primitives) and for the others (new primitives), with the read code and the fitted one.

    python scripts/arc/step_fit.py --run runs/arc16_csteps_free_s0 --steps data/arc/csteps16.npz --heldout data/arc/csteps16_heldout.npz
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
from evals.arc import fit_codes, predict, read_codes  # noqa: E402
from evaluate import load_run  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--steps", type=Path, required=True)
    parser.add_argument("--heldout", type=Path, required=True)
    parser.add_argument("--fit-steps", type=int, default=100)
    parser.add_argument("--new-from", type=int, default=150)
    args = parser.parse_args()
    device = torch.device("cuda")
    model, config, step = load_run(args.run, device)
    s, h = np.load(args.steps), np.load(args.heldout)
    does = np.load(args.run / "eval" / "step_codes_does.npz")["does"]
    src = s["source_task"]
    covered = does[src < args.new_from].any(axis=0)
    t = lambda a: torch.from_numpy(np.ascontiguousarray(a)).long().to(device)  # noqa: E731
    ctx = "demo_contexts" in h.files
    res = {"known": [], "new": []}
    for j in np.flatnonzero(src >= args.new_from):
        d, q = np.flatnonzero(h["demo_task"] == j), np.flatnonzero(h["test_task"] == j)
        dx, dy, qx, qy = t(h["demo_inputs"][d]), t(h["demo_outputs"][d]), t(h["test_inputs"][q]), t(h["test_outputs"][q])
        cd = t(h["demo_contexts"][d]) if ctx else None
        cq = t(h["test_contexts"][q]) if ctx else None
        if ctx:
            model.encoder.current = cd
        code = read_codes(model, dx, dy, 64).mean(dim=0, keepdim=True)
        fitted = fit_codes(model, dx, dy, torch.zeros(len(d), dtype=torch.long, device=device), code, args.fit_steps, 0.05, 64)
        out = []
        for c in (code, fitted):
            if ctx:
                model.encoder.current = cq
            out.append(float((predict(model, qx, c.expand(len(q), -1), 64) == qy).flatten(1).all(dim=1).float().mean()))
        if ctx:
            model.encoder.current = None
        res["known" if covered[j] else "new"].append(out)
    for k, v in res.items():
        v = np.array(v)
        print(f"{k} primitives: {len(v)} steps; tests right with the read code {100 * v[:, 0].mean():.1f}%, with the code fitted {args.fit_steps} steps {100 * v[:, 1].mean():.1f}%")


if __name__ == "__main__":
    main()
