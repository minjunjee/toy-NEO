#!/usr/bin/env python3
"""Answer tasks that own codes in a run's table with those stored codes, weights as they are, no training on the task.

The table holds a code for every task of a train-format file (`--tasks`, written by scripts/arc/sleep_data.py) and every view
(colour permutation and symmetry). For each of those tasks the test inputs (from the split's task file, matched by name) are
executed in every view under the view's stored code, mapped back and voted. With `--read` the code is instead what the
programmer reads from the demonstration pairs in that view: the same views and vote, so the two can be compared.
Reported: the share of tests solved with one and two guesses, for all tasks and for each block (position in the split
modulo 4). Test answers are read only to score.

    python scripts/arc/table_answers.py --run runs/arc30_stream_sleep3_s0 --tasks data/arc/stream_blocks3_30.npz --out runs/arc30_stream_sleep3_s0/table_answers.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts" / "arc"))

from core.registry import DATASETS, build  # noqa: E402
from evals.arc import crop, predict, read_codes, undo, view  # noqa: E402
from evaluate import load_run  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--split", default="evaluation")
    parser.add_argument("--read", action="store_true", help="answer with the programmer's reading instead of the stored codes")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, config, step = load_run(args.run, device, args.checkpoint)
    data = build(DATASETS, config["data"])
    f = data.eval_tasks(args.split)
    place = {str(n): i for i, n in enumerate(f["names"])}
    with np.load(args.tasks) as g:
        owned = [str(n) for n in g["names"]]
    if not args.read and (model.table is None or model.tasks != len(owned) or model.variants != data.variants):
        raise SystemExit("the run's table does not hold these tasks")
    tensor = lambda a: torch.from_numpy(np.ascontiguousarray(a)).long().to(device)  # noqa: E731
    rows = []
    for row, name in enumerate(owned):
        t = place[name]
        dx, dy = f["demo_inputs"][f["demo_task"] == t], f["demo_outputs"][f["demo_task"] == t]
        tx, ty = f["test_inputs"][f["test_task"] == t], f["test_outputs"][f["test_task"] == t]
        ballots, right = [Counter() for _ in range(len(tx))], [dict() for _ in range(len(tx))]
        truth = [crop(y) for y in ty]
        for color, colors in enumerate(data.tables):
            for s in range(data.symmetries):
                if args.read:
                    code = read_codes(model, tensor(view(dx, s, colors)), tensor(view(dy, s, colors)), 256).mean(dim=0)
                else:
                    code = model.table.weight[row * model.variants + color * data.symmetries + s].float()
                answers = predict(model, tensor(view(tx, s, colors)), code.expand(len(tx), -1), 256).cpu().numpy().astype(np.uint8)
                for i, answer in enumerate(answers):
                    back = undo(answer, s, colors)
                    grid = None if back is None else crop(back)
                    key = "none" if grid is None else hashlib.sha1(grid.tobytes() + bytes(grid.shape)).hexdigest()[:16]
                    ballots[i][key] += 1
                    right[i][key] = grid is not None and truth[i] is not None and grid.shape == truth[i].shape and bool((grid == truth[i]).all())
        top = [[key for key, _ in ballot.most_common(3) if key != "none"][:2] for ballot in ballots]
        rows.append({"index": t, "name": name, "vote1": float(np.mean([bool(k[:1]) and right[i][k[0]] for i, k in enumerate(top)])),
                     "vote2": float(np.mean([any(right[i][key] for key in k) for i, k in enumerate(top)]))})
    blocks = {b: [r for r in rows if r["index"] % 4 == b] for b in range(4)}
    result = {"run": args.run.name, "step": step, "code": "read" if args.read else "stored", "tasks": len(rows),
              "vote1": float(np.mean([r["vote1"] for r in rows])), "vote2": float(np.mean([r["vote2"] for r in rows])),
              "blocks": {str(b): {"tasks": len(v), "vote1": float(np.mean([r["vote1"] for r in v])), "vote2": float(np.mean([r["vote2"] for r in v]))} for b, v in blocks.items() if v},
              "per_task": rows}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1))
    print(json.dumps({k: v for k, v in result.items() if k != "per_task"}, indent=1))


if __name__ == "__main__":
    main()
