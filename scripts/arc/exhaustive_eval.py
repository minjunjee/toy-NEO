#!/usr/bin/env python3
"""Is there any short program of known codes that explains a task? Every program of one and of two codebook codes is run.

The search that answers tasks (scripts/arc/search_eval.py) follows the programmer's preference, so a task it does not solve can
fail for two reasons: no program of known codes reproduces the demonstrations (the operations are missing), or one exists and the
search does not reach it. Here nothing is ranked: for every task all K programs of one code and all K * K programs of two codes
are run on the demonstration inputs with the weights frozen (only a grid passes between the steps), and the programs that
reproduce every demonstration pair are counted. First steps that give the same grids are run once. The test answer: the verified
programs vote with weight 0.5^length; up to two answers.

Reported per file: tasks with a verified program of one code, of at most two codes; tests right with one and two guesses; how many
verified programs a task has. A task with none cannot be solved by any search over programs this short.

    python scripts/arc/exhaustive_eval.py --run runs/arc16_neo_em_place_long_s0 --file data/arc/arc_evaluation_16.npz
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
def run_all(model, grids, contexts, codes, rows: int = 8192):
    """Every grid (G,S,S) with its context under every code (C,) -> (C,G,S,S)."""
    g, c = len(grids), len(codes)
    grid_index = torch.arange(g, device=grids.device).repeat(c)
    code_index = codes.repeat_interleave(g)
    out = []
    for start in range(0, g * c, rows):
        take = slice(start, start + rows)
        out.append(model.run_code(model.encoder(grids[grid_index[take]]), contexts[grid_index[take]], code_index[take]).argmax(dim=-1))
    return torch.cat(out).view(c, g, *grids.shape[1:])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--file", type=Path, required=True)
    parser.add_argument("--part", type=int, nargs=2, default=[0, 1])
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    device = torch.device("cuda")
    model, config, step = load_run(args.run, device, args.checkpoint)
    f = np.load(args.file)
    t = lambda a: torch.from_numpy(np.ascontiguousarray(a)).long().to(device)  # noqa: E731
    every = torch.arange(model.size, device=device)
    rows = []
    with autocast(device):
        for k in list(range(len(f["names"])))[args.part[0]::args.part[1]]:
            d, q = np.flatnonzero(f["demo_task"] == k), np.flatnonzero(f["test_task"] == k)
            if len(d) == 0 or len(q) == 0:
                continue
            dx, dy, qx, qy = t(f["demo_inputs"][d]), t(f["demo_outputs"][d]), t(f["test_inputs"][q]), t(f["test_outputs"][q])
            n = len(dx)
            grids, contexts = torch.cat([dx, qx]), torch.cat([dx, qx])
            first = run_all(model, grids, contexts, every)                                      # (K, n+q, S, S)
            ok1 = (first[:, :n] == dy[None]).flatten(1).all(dim=1)                              # (K,)
            ballots = [defaultdict(float) for _ in q]
            kept = {}
            for c in torch.nonzero(ok1).flatten().tolist():
                for j in range(len(q)):
                    key = first[c, n + j].cpu().numpy().tobytes()
                    ballots[j][key] += 0.5
                    kept[key] = first[c, n + j]
            # first steps that give the same grids on the demonstrations and tests are one first step
            unique, inverse = torch.unique(first.flatten(1), dim=0, return_inverse=True)
            members = torch.bincount(inverse, minlength=len(unique))
            two = 0
            for u in range(len(unique)):
                start = unique[u].view(n + len(q), *grids.shape[1:])
                second = run_all(model, start, contexts, every)                                 # (K, n+q, S, S)
                ok2 = (second[:, :n] == dy[None]).flatten(1).all(dim=1)
                for c in torch.nonzero(ok2).flatten().tolist():
                    two += int(members[u])
                    for j in range(len(q)):
                        key = second[c, n + j].cpu().numpy().tobytes()
                        ballots[j][key] += 0.25 * int(members[u])
                        kept[key] = second[c, n + j]
            guesses = [[kept[key] for key, _ in sorted(b.items(), key=lambda kv: -kv[1])[:2]] for b in ballots]
            right1 = float(np.mean([bool(g and (g[0] == qy[j]).all()) for j, g in enumerate(guesses)]))
            right2 = float(np.mean([any(bool((a == qy[j]).all()) for a in g) for j, g in enumerate(guesses)]))
            rows.append({"task": k, "name": str(f["names"][k]), "one": int(ok1.sum()), "two": two, "first_steps": int(len(unique)), "right1": right1, "right2": right2})
            print(f"{k} {rows[-1]['name']} one-code programs {rows[-1]['one']}, two-code {two}, distinct first steps {len(unique)}, right {right2:.0f}", flush=True)
    out = {"run": args.run.name, "step": step, "file": args.file.name, "tasks": len(rows),
           "tasks with a verified program of one code": float(np.mean([r["one"] > 0 for r in rows])),
           "tasks with a verified program of at most two codes": float(np.mean([r["one"] + r["two"] > 0 for r in rows])),
           "tests right, one guess": float(np.mean([r["right1"] for r in rows])), "tests right, two guesses": float(np.mean([r["right2"] for r in rows])),
           "tests right where a program is verified": float(np.mean([r["right2"] for r in rows if r["one"] + r["two"] > 0])) if any(r["one"] + r["two"] > 0 for r in rows) else None,
           "distinct first steps per task, mean": float(np.mean([r["first_steps"] for r in rows])), "per_task": rows}
    print(json.dumps({k: v for k, v in out.items() if k != "per_task"}, indent=1))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
