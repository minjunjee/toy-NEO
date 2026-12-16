#!/usr/bin/env python3
"""COGITAO's compositional study with the weights frozen: every named transformation of a row's suite is run as one step of
the model, only a decoded grid passing from a step to the next. Exact-match accuracy per file and per suite.

    python scripts/cogitao/eval_named.py --run runs/cog_named_s1e1_s0 --files data/cogitao/s1e1_test.npz data/cogitao/s1e1_test_ood.npz
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts" / "arc"))
from evals.arc import autocast  # noqa: E402
from evaluate import load_run  # noqa: E402


@torch.no_grad()
def answer(model, x, program, piece: int = 2048):
    if hasattr(model, "predict"):                    # MODELS["cog_e2e"]: one pass from the input and the names to the final grid
        out = []
        for s in range(0, len(x), piece):
            with autocast(x.device):
                out.append(model.predict(x[s: s + piece], program[s: s + piece]).argmax(dim=-1))
        return torch.cat(out)
    out = []
    for s in range(0, len(x), piece):
        grid, ctx, codes = x[s: s + piece], x[s: s + piece], program[s: s + piece]
        current = getattr(model, "step_context", "input") == "current"
        for t in range(codes.shape[1]):
            on = codes[:, t] >= 0
            if on.any():
                with autocast(grid.device):
                    made = model.run_code(model.encoder(grid[on]), (grid if current else ctx)[on], codes[on, t]).argmax(dim=-1)
                grid = grid.clone()
                grid[on] = made
        out.append(grid)
    return torch.cat(out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--files", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    device = torch.device("cuda")
    model, config, step = load_run(args.run, device, args.checkpoint)
    out = {"run": args.run.name, "step": step}
    for path in args.files:
        with np.load(path) as f:
            x, y, program, names = torch.from_numpy(f["inputs"]).long().to(device), torch.from_numpy(f["outputs"]).long().to(device), torch.from_numpy(f["program"]).long().to(device), [str(n) for n in f["names"]]
        right = (answer(model, x, program) == y).flatten(1).all(dim=1).cpu().numpy()
        by = defaultdict(list)
        for row, r in zip(program.cpu().numpy(), right):
            by[" > ".join(names[i] for i in row if i >= 0)].append(r)
        out[path.stem] = {"rows": len(right), "exact": float(right.mean()), "by suite": {k: round(float(np.mean(v)), 4) for k, v in sorted(by.items())}}
        print(f"{args.run.name} step {step} {path.stem}: exact {100 * right.mean():.1f}% of {len(right)}; " + "; ".join(f"{k} {100 * np.mean(v):.0f}" for k, v in sorted(by.items())[:14]), flush=True)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
