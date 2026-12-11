#!/usr/bin/env python3
"""Awake on a stream of tasks with frozen weights and a growing memory of codes: reuse a code before making a new one.

The model is not trained. Its memory of codes starts as the table of the run (one code for every training task and view) and
grows while the tasks of a split arrive one by one. A task is seen through the eight symmetries; in every view the steps
are tried in this order and the first that works is taken:

  read      the programmer's reading: every demonstration pair is reproduced from the mean code of the other pairs;
  reuse     a code of the memory: the `--nearest` codes closest to the reading are executed on the demonstration inputs, and
            the closest one that reproduces every demonstration pair is taken;
  new       a new code: the reading is moved by `--fit-steps` steps of Adam on the demonstration pairs (weights untouched);
            if it then reproduces every pair it is added to the memory;
  none      no code reproduces the pairs: the task is one for a sleep. The moved code still answers.

The test inputs are executed under the view's code and the answers are voted over the views. Test answers are read only to
score. Reported for the whole stream and for every `--window` tasks: the share of views that ended in each step, the number
of new codes, where reused codes came from (the run's table, or a task met earlier in the stream), and the share of tests
solved with one and two guesses, for all tasks and by the step most of a task's views ended in.

    python scripts/arc/wake_stream.py --run runs/arc30_refine3_given_moved_more_s0 --out runs/arc30_refine3_given_moved_more_s0/wake_stream.json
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

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts" / "arc"))

from core.registry import DATASETS, build  # noqa: E402
from evals.arc import crop, fit_codes, predict, read_codes, undo, view  # noqa: E402
from evaluate import load_run  # noqa: E402

STEPS = ("read", "reuse", "new", "none")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--split", default="evaluation")
    parser.add_argument("--nearest", type=int, default=64)
    parser.add_argument("--fit-steps", type=int, default=100)
    parser.add_argument("--fit-lr", type=float, default=0.05)
    parser.add_argument("--window", type=int, default=100)
    parser.add_argument("--max-tasks", type=int)
    parser.add_argument("--no-table", action="store_true", help="start with an empty memory instead of the run's table")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, config, step = load_run(args.run, device, args.checkpoint)
    for p in model.parameters():
        p.requires_grad_(False)
    data = build(DATASETS, {**config["data"], "evals": config["data"]["evals"]})
    f = data.eval_tasks(args.split)
    names = [str(n) for n in f["names"]]
    plain = data.tables[0]
    tensor = lambda a: torch.from_numpy(np.ascontiguousarray(a)).long().to(device)  # noqa: E731
    memory = torch.zeros(0, model.code_dim, device=device)
    source: list[int] = []                                   # for every code of the memory: -1 the run's table, else the stream position of its task
    if model.tasks and not args.no_table:
        memory = model.table.weight.detach().float().clone()
        source = [-1] * len(memory)
    views = 8
    rows, started = [], time.time()
    tasks = range(min(len(names), args.max_tasks or len(names)))
    for position in tasks:
        dx, dy = f["demo_inputs"][f["demo_task"] == position], f["demo_outputs"][f["demo_task"] == position]
        tx, ty = f["test_inputs"][f["test_task"] == position], f["test_outputs"][f["test_task"] == position]
        pairs = len(dx)
        vx = torch.stack([tensor(view(dx, s, plain)) for s in range(views)])            # (8,P,S,S)
        vy = torch.stack([tensor(view(dy, s, plain)) for s in range(views)])
        codes = read_codes(model, vx.flatten(0, 1), vy.flatten(0, 1), 256).view(views, pairs, -1)
        reading = codes.mean(dim=1)                                                        # (8,D)
        reproduces = lambda code: (predict(model, vx.flatten(0, 1), code.repeat_interleave(pairs, dim=0), 256).view(views, pairs, -1)  # noqa: E731
                                   == vy.flatten(2)).all(dim=-1).all(dim=-1)              # (8,D) codes -> (8,) every pair of the view reproduced
        chosen, ended, origin = reading.clone(), ["none"] * views, [None] * views
        if pairs > 1:                                                                      # read: each pair from the others' codes
            others = (codes.sum(dim=1, keepdim=True) - codes) / (pairs - 1)               # (8,P,D)
            held = (predict(model, vx.flatten(0, 1), others.flatten(0, 1), 256).view(views, pairs, -1) == vy.flatten(2)).all(dim=-1).all(dim=-1)
            for s in range(views):
                if bool(held[s]):
                    ended[s] = "read"
        open_views = [s for s in range(views) if ended[s] == "none"]
        if open_views and len(memory):                                                     # reuse: the nearest codes of the memory, checked by executing them
            near = torch.cdist(reading[open_views], memory).topk(min(args.nearest, len(memory)), largest=False).indices     # (V,K)
            for row, s in enumerate(open_views):
                candidates = memory[near[row]]                                             # (K,D)
                x = vx[s].repeat(len(candidates), 1, 1)
                ok = (predict(model, x, candidates.repeat_interleave(pairs, dim=0), 256).view(len(candidates), pairs, -1) == vy[s].flatten(1)).all(dim=-1).all(dim=-1)
                if bool(ok.any()):
                    first = int(torch.nonzero(ok)[0])
                    chosen[s], ended[s], origin[s] = candidates[first], "reuse", source[int(near[row, first])]
        open_views = [s for s in range(views) if ended[s] == "none"]
        if open_views and args.fit_steps:                                                  # new: move the reading on the pairs, weights untouched
            index = torch.tensor(open_views, device=device)
            owner = torch.arange(len(open_views), device=device).repeat_interleave(pairs)
            moved = fit_codes(model, vx[index].flatten(0, 1), vy[index].flatten(0, 1), owner, reading[index], args.fit_steps, args.fit_lr, 256)
            full = reading.clone()
            full[index] = moved
            fits = reproduces(full)
            for row, s in enumerate(open_views):
                chosen[s] = moved[row]
                if bool(fits[s]):
                    ended[s] = "new"
                    memory = torch.cat([memory, moved[row: row + 1]])
                    source.append(position)
        ballots = [Counter() for _ in range(len(tx))]
        truth = [crop(t) for t in ty]
        right = [dict() for _ in range(len(tx))]
        for s in range(views):
            answers = predict(model, tensor(view(tx, s, plain)), chosen[s].expand(len(tx), -1), 256).cpu().numpy().astype(np.uint8)
            for i, answer in enumerate(answers):
                back = undo(answer, s, plain)
                grid = None if back is None else crop(back)
                key = "none" if grid is None else hashlib.sha1(grid.tobytes() + bytes(grid.shape)).hexdigest()[:16]
                ballots[i][key] += 1
                right[i][key] = grid is not None and truth[i] is not None and grid.shape == truth[i].shape and bool((grid == truth[i]).all())
        top = [[key for key, _ in ballot.most_common(2) if key != "none"] for ballot in ballots]
        vote1 = float(np.mean([bool(t[:1]) and right[i][t[0]] for i, t in enumerate(top)]))
        vote2 = float(np.mean([any(right[i][key] for key in t) for i, t in enumerate(top)]))
        rows.append({"index": position, "name": names[position], "pairs": pairs, "ended": ended, "origin": origin, "vote1": vote1, "vote2": vote2,
                     "memory": len(memory)})
        if (position + 1) % 20 == 0:
            print(f"{position + 1} tasks, vote2 so far {100 * np.mean([r['vote2'] for r in rows]):.1f}%, memory {len(memory)}, {(time.time() - started) / (position + 1):.1f} s per task", flush=True)

    def summary(part: list[dict]) -> dict:
        ended = Counter(e for r in part for e in r["ended"])
        origins = Counter("table" if o == -1 else "stream" for r in part for o in r["origin"] if o is not None)
        main_step = lambda r: Counter(r["ended"]).most_common(1)[0][0]  # noqa: E731
        by = {s: [r for r in part if main_step(r) == s] for s in STEPS}
        return {"tasks": len(part), "vote1": float(np.mean([r["vote1"] for r in part])), "vote2": float(np.mean([r["vote2"] for r in part])),
                "views_ended": {s: ended[s] / (8 * len(part)) for s in STEPS}, "new_codes": ended["new"], "reused_from": dict(origins),
                "tasks_by_step": {s: {"tasks": len(by[s]), "vote2": float(np.mean([r["vote2"] for r in by[s]])) if by[s] else None} for s in STEPS}}

    result = {"run": args.run.name, "step": step, "split": args.split, "nearest": args.nearest, "fit_steps": args.fit_steps, "table": bool(model.tasks) and not args.no_table,
              "all": summary(rows), "windows": [summary(rows[i: i + args.window]) for i in range(0, len(rows), args.window)], "per_task": rows}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1))
    print(json.dumps({k: v for k, v in result.items() if k != "per_task"}, indent=1))


if __name__ == "__main__":
    main()
