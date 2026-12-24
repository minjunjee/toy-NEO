#!/usr/bin/env python3
"""Which code each one-step operation gets, and whether a code means an operation: the table of codes against the functions of
the solution programs, for a step model with its weights frozen.

A one-step file (data/arc/tsteps16.npz) holds, for every statement of a re-ARC solution program that maps a grid to a grid, pairs
that share it and the name of the function it calls (`head`). For every such step, on its first `--pairs` pairs:

  named     the code the programmer names from the pairs (the mean proposal; for MODELS["neo_arc_em"] the most similar code, for
            MODELS["neo_arc_l2t"] the nearest code of its codebook), and whether running it reproduces every pair;
  executed  (neo_arc_em only) the code that reproduces the pairs best when every code is run, and whether it reproduces every pair.

Reported: how many codes are in use; the share of steps whose code's most common function is their own (purity; a function has
arguments, so one function can rightly own several codes); the normalized mutual information between code and function; the mean
number of functions per code and of codes per function; the share of steps reproduced. Nothing here is used in training.

    python scripts/arc/code_table.py --run runs/arc16_neo_em_s0 --file data/arc/tsteps16.npz
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts" / "arc"))
from evals.arc import autocast  # noqa: E402
from evaluate import load_run  # noqa: E402


def nmi(a: list[int], b: list[int]) -> float:
    """Normalized mutual information of two labelings (0 when either has one label)."""
    n = len(a)
    pa, pb, pab = Counter(a), Counter(b), Counter(zip(a, b))
    h = lambda c: -sum(v / n * np.log(v / n) for v in c.values())  # noqa: E731
    mutual = sum(v / n * np.log(v * n / (pa[i] * pb[j])) for (i, j), v in pab.items())
    return float(2 * mutual / (h(pa) + h(pb))) if h(pa) > 0 and h(pb) > 0 else 0.0


def summary(codes: list[int], heads: list[int], right: list[bool]) -> dict:
    by_code, by_head = defaultdict(Counter), defaultdict(set)
    for c, h in zip(codes, heads):
        by_code[c][h] += 1
        by_head[h].add(c)
    pure = sum(max(v.values()) for v in by_code.values()) / len(codes)
    return {"codes in use": len(by_code), "purity": pure, "nmi": nmi(codes, heads),
            "functions per code": float(np.mean([len(v) for v in by_code.values()])),
            "codes per function": float(np.mean([len(v) for v in by_head.values()])), "steps reproduced": float(np.mean(right))}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--file", type=Path, default=REPO / "data/arc/tsteps16.npz")
    parser.add_argument("--pairs", type=int, default=6)
    parser.add_argument("--batch", type=int, default=32, help="steps handled together")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    device = torch.device("cuda")
    model, config, step = load_run(args.run, device, args.checkpoint)
    em = hasattr(model, "try_codes")
    f = np.load(args.file, allow_pickle=True)
    t = lambda a: torch.from_numpy(np.ascontiguousarray(a)).long().to(device)  # noqa: E731
    order = np.argsort(f["task"], kind="stable")
    starts = np.searchsorted(f["task"][order], np.arange(len(f["names"]) + 1))
    heads, named, named_right, executed, executed_right, agree = [], [], [], [], [], []
    steps = [k for k in range(len(f["names"])) if starts[k + 1] - starts[k] >= args.pairs]
    p = args.pairs
    with torch.no_grad(), autocast(device):
        for at in range(0, len(steps), args.batch):
            chunk = steps[at: at + args.batch]
            rows = np.concatenate([order[starts[k]: starts[k] + p] for k in chunk])
            x, y, c = t(f["inputs"][rows]), t(f["outputs"][rows]), t(f["contexts"][rows])
            current = model.encoder(x)
            proposal = model.proposals(current, model.encoder(y), c).view(len(chunk), p, -1).mean(dim=1).repeat_interleave(p, dim=0)
            state = model.step(current, proposal, c)
            named += model.last_indices.view(len(chunk), p, -1)[:, 0, 0].tolist()
            named_right += (model.decoder(state).argmax(dim=-1) == y).flatten(1).all(dim=1).view(len(chunk), p).all(dim=1).tolist()
            heads += [int(f["head"][k]) for k in chunk]
            if em:
                every = torch.arange(model.size, device=device).expand(len(x), -1)
                best = model.try_codes(model.with_context(current, c), y, every).view(len(chunk), p, -1).sum(dim=1).argmin(dim=1)
                made = model.run_code(current, c, best.repeat_interleave(p)).argmax(dim=-1)
                executed += best.tolist()
                executed_right += (made == y).flatten(1).all(dim=1).view(len(chunk), p).all(dim=1).tolist()
    agree = [a == b for a, b in zip(executed, named)]
    out = {"run": args.run.name, "step": step, "file": args.file.name, "steps": len(heads), "functions": len(set(heads)),
           "codebook": int(getattr(model, "size", 0)), "named by the programmer": summary(named, heads, named_right)}
    if em:
        out["chosen by execution"] = summary(executed, heads, executed_right)
        out["programmer names the executed code"] = float(np.mean(agree))
    print(json.dumps(out, indent=1))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({**out, "names": [str(f["names"][k]) for k in steps], "heads": heads, "named": named, "executed": executed,
                                        "named_right": named_right, "executed_right": executed_right}, indent=1))


if __name__ == "__main__":
    main()
