#!/usr/bin/env python3
"""Which trained tasks a step model reproduces, against how long their solution program is.

For every task of a re-ARC train file: `--episodes` episodes of four of its examples (as stored, no view), the program the model's E
step chooses (find_programs), and whether it reproduces all four pairs. Next to it, from the hand-written solution programs of
re-ARC (verifiers.py), the number of statements of the task's program and the number that make data and not a function.

    python scripts/arc/whole_fit_by_task.py --run runs/arc16_neo_em_prog_long_s0 --checkpoint runs/arc16_neo_em_prog_long_s0/ckpt/step-048000.pt
"""
from __future__ import annotations

import argparse
import ast
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts" / "arc"))
from evals.arc import autocast  # noqa: E402
from evaluate import load_run  # noqa: E402

DSL = Path("/data/minjun_dev/toy-NEO/arc/re-arc")


def program_sizes() -> dict:
    returns = {n.name: (ast.unparse(n.returns) if n.returns else "?") for n in ast.parse((DSL / "dsl.py").read_text()).body if isinstance(n, ast.FunctionDef)}
    out = {}
    for fn in ast.parse((DSL / "verifiers.py").read_text()).body:
        if isinstance(fn, ast.FunctionDef) and fn.name.startswith("verify_"):
            body = [s for s in fn.body if isinstance(s, ast.Assign)]
            heads = [s.value.func.id if isinstance(s.value, ast.Call) and isinstance(s.value.func, ast.Name) else "" for s in body]
            out[fn.name[7:]] = (len(body), sum(returns.get(h) != "Callable" for h in heads), heads)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--file", type=Path, default=REPO / "data/arc/rearc_train_16.npz")
    parser.add_argument("--episodes", type=int, default=4)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    device = torch.device("cuda")
    model, config, step = load_run(args.run, device, args.checkpoint)
    em = hasattr(model, "find_programs")
    if em and not model.whole_beam:
        model.whole_beam, model.whole_branch, model.whole_random = 8, 4, 2
    f = np.load(args.file, allow_pickle=True)
    t = lambda a: torch.from_numpy(np.ascontiguousarray(a)).long().to(device)  # noqa: E731
    sizes = program_sizes()
    rng = np.random.default_rng(0)
    torch.manual_seed(0)
    rows = []
    with torch.no_grad(), autocast(device):
        for k, name in enumerate(f["names"]):
            members = np.flatnonzero(f["task"] == k)
            pick = np.stack([rng.choice(members, size=4, replace=False) for _ in range(args.episodes)])
            x, y = t(f["inputs"][pick]), t(f["outputs"][pick])                    # (E,4,S,S)
            e, n = x.shape[:2]
            flat_x, flat_y = x.flatten(0, 1), y.flatten(0, 1)
            there = torch.ones(e, n, device=device)
            if em:
                program, ends, verified = model.find_programs(flat_x, flat_y, flat_x, there, there.sum(dim=1, keepdim=True))
                done, length = verified.float().mean().item(), float((ends + 1).float().mean())
            else:
                out = model({"inputs": x, "outputs": y, "mask": there.bool()})
                done = ((out.logits_by_loop[0].argmax(dim=-1) == flat_y).flatten(1).all(dim=1).view(e, n)).all(dim=1).float().mean().item()
                length = float(model.last_lengths.float().mean())
            name = str(name)
            rows.append({"name": name, "reproduced": done, "length": length, "statements": sizes[name][0], "data_statements": sizes[name][1], "heads": sizes[name][2][:6]})
    done = np.array([r["reproduced"] for r in rows]); data = np.array([r["data_statements"] for r in rows])
    print(f"{args.run.name} step {step}: {len(rows)} tasks, episodes with every pair reproduced {100 * done.mean():.1f}%, tasks reproduced in at least half their episodes {int((done >= 0.5).sum())}")
    for lo, hi in ((1, 2), (3, 4), (5, 8), (9, 12), (13, 20), (21, 999)):
        m = (data >= lo) & (data <= hi)
        if m.any():
            print(f"  solution programs with {lo} to {hi if hi < 999 else 'more'} data statements: {int(m.sum()):3d} tasks, reproduced {100 * done[m].mean():5.1f}%, tasks at least half {int((done[m] >= 0.5).sum())}")
    solved = [r for r in rows if r["reproduced"] >= 0.5]
    print("  chosen program length among the reproduced tasks:", dict(sorted(Counter(round(r["length"]) for r in solved).items())))
    print("  reproduced tasks and the first functions of their solution programs:")
    for r in sorted(solved, key=lambda r: r["data_statements"])[:40]:
        print(f"    {r['name']} data statements {r['data_statements']:2d}, chosen length {r['length']:.1f}: {' '.join(r['heads'])}")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
