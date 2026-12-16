#!/usr/bin/env python3
"""Awake with a codebook: try the codes the model already has on a new task, by searching programs and checking them.

For a run of MODELS["neo_arc_codebook"] with a codebook. Weights and codebook are frozen. A task is seen through the eight
symmetries; in every view:

  read      the programmer reads the demonstration pairs and every step of its code is given its nearest codebook code;
            if that program reproduces every demonstration pair it is taken;
  search    else the program is changed one step at a time: for a step, every code of the codebook is put there and the
            demonstration inputs are executed; the code with the lowest loss on the demonstration outputs stays. All steps
            are visited `--sweeps` times. If the program then reproduces every pair it is taken;
  none      no program found: the last program still answers.

Nothing is fitted by gradient and no code is made: the only thing that changes for a task is which existing codes are
called, in which order. The test inputs are executed under the view's program and the answers are voted over the views.
Test answers are read only to score. Reported: the share of views that ended in each step, the share of tests solved with
one and two guesses, and the same for the tasks whose views mostly ended in each step.

    python scripts/arc/program_search.py --run runs/arc16_codes_three_book_s0 --out runs/arc16_codes_three_book_s0/program_search.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts" / "arc"))

from core.registry import DATASETS, build  # noqa: E402
from evals.arc import autocast, crop, predict, read_codes, undo, view  # noqa: E402
from evaluate import load_run  # noqa: E402

STEPS = ("read", "search", "none")


@torch.no_grad()
def losses(model, x: torch.Tensor, y: torch.Tensor, programs: torch.Tensor, batch: int) -> tuple[torch.Tensor, torch.Tensor]:
    """x, y (P,S,S) the pairs of one view; programs (C,L) code indices -> (C,) mean loss on the pairs and (C,) whether every pair is reproduced."""

    pairs, count = len(x), len(programs)
    flat = model.book.weight[programs].flatten(1).float()                        # (C,D)
    loss, exact = [], []
    per = max(batch // pairs, 1)
    for i in range(0, count, per):
        codes = flat[i: i + per].repeat_interleave(pairs, dim=0)
        xs, ys = x.repeat(len(flat[i: i + per]), 1, 1), y.repeat(len(flat[i: i + per]), 1, 1)
        with autocast(x.device):
            logits = model.execute(xs, codes).float()
        cell = F.cross_entropy(logits.flatten(0, 2), ys.flatten(), reduction="none").view(-1, pairs, ys[0].numel())
        loss.append(cell.mean(dim=(1, 2)))
        exact.append((logits.argmax(dim=-1) == ys).flatten(1).all(dim=1).view(-1, pairs).all(dim=1))
    return torch.cat(loss), torch.cat(exact)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--split", default="evaluation")
    parser.add_argument("--sweeps", type=int, default=2)
    parser.add_argument("--batch", type=int, default=1536)
    parser.add_argument("--max-tasks", type=int)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, config, step = load_run(args.run, device, args.checkpoint)
    if getattr(model, "book", None) is None:
        raise SystemExit("the run has no codebook")
    data = build(DATASETS, config["data"])
    f = data.eval_tasks(args.split)
    names = [str(n) for n in f["names"]]
    plain = data.tables[0]
    tensor = lambda a: torch.from_numpy(np.ascontiguousarray(a)).long().to(device)  # noqa: E731
    everything = torch.arange(model.size, device=device)
    rows, started = [], time.time()
    for position in range(min(len(names), args.max_tasks or len(names))):
        dx, dy = f["demo_inputs"][f["demo_task"] == position], f["demo_outputs"][f["demo_task"] == position]
        tx, ty = f["test_inputs"][f["test_task"] == position], f["test_outputs"][f["test_task"] == position]
        pairs = len(dx)
        ballots, right, ended = [Counter() for _ in range(len(tx))], [dict() for _ in range(len(tx))], []
        truth = [crop(t) for t in ty]
        for s in range(8):
            vx, vy = tensor(view(dx, s, plain)), tensor(view(dy, s, plain))
            reading = read_codes(model, vx, vy, 256).mean(dim=0, keepdim=True)                 # (1,D)
            program = model.nearest(reading.view(1, model.steps, -1))[0]                       # (L,)
            _, ok = losses(model, vx, vy, program[None], args.batch)
            how = "read" if bool(ok[0]) else "none"
            if how == "none":
                for _ in range(args.sweeps):
                    for at in range(len(program)):
                        candidates = program[None].repeat(model.size, 1)
                        candidates[:, at] = everything + model.size * (at % model.groups)
                        loss, ok = losses(model, vx, vy, candidates, args.batch)
                        best = int(torch.where(ok, loss - 1e6, loss).argmin())                 # a program that reproduces the pairs wins over a lower loss
                        program[at] = best
                        if bool(ok[best]):
                            how = "search"
                            break
                    if how == "search":
                        break
            ended.append(how)
            flat = model.book.weight[program].flatten()[None].float().expand(len(tx), -1)
            answers = predict(model, tensor(view(tx, s, plain)), flat, 256).cpu().numpy().astype(np.uint8)
            for i, answer in enumerate(answers):
                back = undo(answer, s, plain)
                grid = None if back is None else crop(back)
                key = "none" if grid is None else hashlib.sha1(grid.tobytes() + bytes(grid.shape)).hexdigest()[:16]
                ballots[i][key] += 1
                right[i][key] = grid is not None and truth[i] is not None and grid.shape == truth[i].shape and bool((grid == truth[i]).all())
        top = [[key for key, _ in ballot.most_common(3) if key != "none"][:2] for ballot in ballots]
        rows.append({"index": position, "name": names[position], "pairs": pairs, "ended": ended,
                     "vote1": float(np.mean([bool(t[:1]) and right[i][t[0]] for i, t in enumerate(top)])),
                     "vote2": float(np.mean([any(right[i][key] for key in t) for i, t in enumerate(top)]))})
        if (position + 1) % 20 == 0:
            print(f"{position + 1} tasks, vote2 so far {100 * np.mean([r['vote2'] for r in rows]):.1f}%, {(time.time() - started) / (position + 1):.1f} s per task", flush=True)
    ended = Counter(e for r in rows for e in r["ended"])
    main_step = lambda r: Counter(r["ended"]).most_common(1)[0][0]  # noqa: E731
    by = {s: [r for r in rows if main_step(r) == s] for s in STEPS}
    result = {"run": args.run.name, "step": step, "split": args.split, "sweeps": args.sweeps, "tasks": len(rows), "codes": model.size, "program_steps": model.steps,
              "vote1": float(np.mean([r["vote1"] for r in rows])), "vote2": float(np.mean([r["vote2"] for r in rows])),
              "views_ended": {s: ended[s] / (8 * len(rows)) for s in STEPS},
              "tasks_by_step": {s: {"tasks": len(by[s]), "vote2": float(np.mean([r["vote2"] for r in by[s]])) if by[s] else None} for s in STEPS}, "per_task": rows}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1))
    print(json.dumps({k: v for k, v in result.items() if k != "per_task"}, indent=1))


if __name__ == "__main__":
    main()
