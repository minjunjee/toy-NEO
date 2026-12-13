#!/usr/bin/env python3
"""The benchmark protocol for any model of this repo at 16 or 30 cells: for every task, all parts are trained on its demonstration
pairs seen through random views (symmetries and colour permutations) for --steps steps, each pair predicted from the others as in
training (the model's own forward: one code per task for neo_arc models, a program of codes for neo_arc_l2t); then every one of
--votes views of the task is answered and the answers, mapped back, are voted: two guesses. The weights are put back after every
task. Test answers are read only to score.

    python scripts/arc/task_adapt.py --run runs/arc16_l2t_book_long_s0 --file data/arc/arc_evaluation_16.npz --out runs/arc16_l2t_book_long_s0/eval/adapt_arceval.json
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts" / "arc"))
from data.arc_tasks import PAD, color_tables, transform  # noqa: E402
from evals.arc import autocast, crop, predict, read_codes  # noqa: E402
from evaluate import load_run  # noqa: E402


def on30(key: bytes) -> str:
    """The digest scripts/arc/sleep_per_task.py gives the same grid on its 30-cell canvas, so that results of both can be voted together."""
    h, w = key[-2], key[-1]
    canvas = np.full((30, 30), PAD, dtype=np.uint8)
    canvas[:h, :w] = np.frombuffer(key[:-2], dtype=np.uint8).reshape(h, w)
    return hashlib.md5(canvas.tobytes()).hexdigest()[:16]


def shape(g):
    m = g != PAD
    return int(m.any(1).sum()), int(m.any(0).sum())


def undo(grid: np.ndarray, symmetry: int, table: np.ndarray) -> np.ndarray | None:
    g = crop(grid)
    if g is None:
        return None
    inverse = np.argsort(table[:10])
    g = np.where(g < 10, inverse[np.minimum(g, 9)], g)
    g = np.rot90(g, -(symmetry % 4))
    if symmetry >= 4:
        g = g[:, ::-1]
    return g


@torch.no_grad()
def answer(model, dx, dy, qx):
    """The answers to the test inputs of one view, and whether the program or code used reproduces every demonstration of the view."""
    if hasattr(model, "max_steps"):
        from l2t_eval import l2t_task
        out, _, verified = l2t_task(model, dx, dy, qx)
        return out, verified
    code = read_codes(model, dx, dy, 64).mean(dim=0, keepdim=True)
    verified = bool((predict(model, dx, code.expand(len(dx), -1), 64) == dy).flatten(1).all(dim=1).all())
    return predict(model, qx, code.expand(len(qx), -1), 64), verified


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--file", type=Path, required=True)
    parser.add_argument("--tasks", type=int, nargs=2)
    parser.add_argument("--every", type=int, default=1)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--views", type=int, default=16)
    parser.add_argument("--votes", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--verified-weight", type=float, default=3.0, help="the weight of a view's vote when its program reproduces its demonstrations")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    device = torch.device("cuda")
    model, config, step = load_run(args.run, device)
    base = copy.deepcopy(model.state_dict())
    # the step the model is told: its own last training step, so that a codebook model keeps its closed codebook and does not
    # move unused codes onto the task's proposals (a step that is a multiple of revive_every would do that at every update)
    at = int(model.at) if hasattr(model, "at") else 0
    if hasattr(model, "revive_every") and model.revive_every and at % model.revive_every == 0:
        at += 1
    f = np.load(args.file)
    size = f["demo_inputs"].shape[-1]
    tables = color_tables(8, 0)
    rng = np.random.default_rng(0)
    t = lambda a: torch.from_numpy(np.ascontiguousarray(a)).long().to(device)  # noqa: E731
    lo, hi = args.tasks if args.tasks else (0, len(f["names"]))
    rows = []
    for k in range(lo, hi):
        if (k - lo) % args.every != args.offset:
            continue
        d, q = np.flatnonzero(f["demo_task"] == k), np.flatnonzero(f["test_task"] == k)
        if len(d) == 0 or len(q) == 0:
            continue
        ins, outs, tests, truth = f["demo_inputs"][d], f["demo_outputs"][d], f["test_inputs"][q], f["test_outputs"][q]
        model.load_state_dict(base)
        if args.steps:
            opt = torch.optim.Adam(model.parameters(), lr=args.lr)
            model.train()
            # every symmetry and colour table of the task once, on the GPU; a step draws its views from them
            every = [(sym, tab) for sym in range(8) for tab in tables]
            all_x = t(np.stack([[transform(g, *shape(g), sym, tab, size) for g in ins] for sym, tab in every]))
            all_y = t(np.stack([[transform(g, *shape(g), sym, tab, size) for g in outs] for sym, tab in every]))
            for _ in range(args.steps):
                pick = torch.from_numpy(rng.integers(len(every), size=args.views)).to(device)
                batch = {"inputs": all_x[pick], "outputs": all_y[pick], "mask": torch.ones(args.views, len(d), dtype=torch.bool, device=device),
                         "task": torch.full((args.views,), -1, device=device), "variant": torch.zeros(args.views, dtype=torch.long, device=device)}
                with autocast(device):
                    out = model(batch, at)
                    loss = sum(F.cross_entropy(lg[out.valid].float().flatten(0, 2), out.targets[out.valid].flatten()) for lg in out.logits_by_loop) / len(out.logits_by_loop)
                    loss = loss + out.tie
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            model.eval()
        ballots = [Counter() for _ in q]
        for v in range(args.votes):
            sym, tab = v % 8, tables[(v // 8) % len(tables)]
            dx = t(np.stack([transform(g, *shape(g), sym, tab, size) for g in ins]))
            dy = t(np.stack([transform(g, *shape(g), sym, tab, size) for g in outs]))
            qx = t(np.stack([transform(g, *shape(g), sym, tab, size) for g in tests]))
            guess, verified = answer(model, dx, dy, qx)
            guess = guess.cpu().numpy()
            for i in range(len(q)):
                g = undo(guess[i], sym, tab)
                if g is not None:                  # a view whose program reproduces its demonstrations counts more
                    ballots[i][g.astype(np.uint8).tobytes() + bytes(g.shape)] += args.verified_weight if verified else 1
        right1, right2, saved = [], [], []
        for i in range(len(q)):
            g = crop(truth[i])
            key = g.astype(np.uint8).tobytes() + bytes(g.shape)
            top = [x for x, _ in ballots[i].most_common(2)]
            right1.append(bool(top[:1] == [key])); right2.append(key in top)
            saved.append([[hashlib.sha1(x).hexdigest()[:16], float(c), x == key, on30(x)] for x, c in ballots[i].most_common(5)])
        rows.append({"task": k, "name": str(f["names"][k]), "vote1": float(np.mean(right1)), "vote2": float(np.mean(right2)), "ballots": saved})
        torch.cuda.empty_cache()          # several of these processes share a GPU: give back what the largest task so far took
        print(f"{k} {rows[-1]['name']} vote2 {rows[-1]['vote2']:.2f}  running {np.mean([r['vote2'] for r in rows]):.3f}", flush=True)
    out = {"run": args.run.name, "step": step, "file": args.file.name, "tasks": len(rows), "adapt_steps": args.steps, "votes": args.votes,
           "vote1": float(np.mean([r["vote1"] for r in rows])), "vote2": float(np.mean([r["vote2"] for r in rows])), "per_task": rows}
    print(f"vote1 {out['vote1']:.3f} vote2 {out['vote2']:.3f} on {len(rows)} tasks")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
