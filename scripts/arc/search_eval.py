#!/usr/bin/env python3
"""Whole tasks answered with the weights frozen by a search over programs of known codes, verified on the demonstration pairs:
how the grid world's best model composed its one-step codes, for MODELS["neo_arc_em"].

A program is a sequence of codebook codes; only a grid passes from a step to the next. The beam is ordered by the programmer's
preference, not by how close the grids are to the outputs (ordering by closeness cut the right programs in the grid world, whose
middle grids are far from the target): at every length each program in the beam is extended by the `--branch` codes the
programmer prefers for its current grids, a program's score is the sum of the log-preferences of its codes, and the `--beam`
best are run. A program that reproduces every demonstration pair is verified and leaves the beam. The search goes to `--length`.

The answer to a test input: every verified program is run on it and votes with weight 0.5^length (a shorter explanation is
trusted more; equal lengths follow the majority); up to two answers are given. With no verified program the task is not
answered by search, and the programmer's own program (scripts/arc/l2t_eval.py) is reported next to it for comparison.

    python scripts/arc/search_eval.py --run runs/arc16_neo_em_s0 --file data/arc/arc_evaluation_16.npz --out runs/arc16_neo_em_s0/eval/search_evaluation.json
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts" / "arc"))
from evals.arc import autocast  # noqa: E402
from evaluate import load_run  # noqa: E402
from l2t_eval import l2t_task  # noqa: E402


@torch.no_grad()
def search(model, dx, dy, qx, beam: int, branch: int, length: int, critic=None, critic_weight: float = 1.0) -> list[dict]:
    """Verified programs for one task: [{"length", "program", "answers" (q,S,S), "score"}], in the order they were found.

    With a critic (scripts/arc/train_critic.py) every extension is run before the beam is cut, and an extension's rank is its
    preference score minus `critic_weight` times the steps the critic expects to be left from the grids it makes (the mean over
    the demonstration pairs): where a step lands counts, not only how much the programmer liked it."""
    n, q, size = len(dx), len(qx), dx.shape[-1]
    found = []
    with autocast(dx.device):
        target = model.encoder(dy)
        grid_d, grid_q = dx[None], qx[None]                                  # (W,n,S,S), (W,q,S,S)
        score = torch.zeros(1, device=dx.device)
        program = torch.zeros(1, 0, dtype=torch.long, device=dx.device)
        for t in range(length):
            w = len(grid_d)
            current = model.encoder(grid_d.flatten(0, 1))
            proposal = model.proposals(current, target.repeat(w, 1, 1), dx.repeat(w, 1, 1)).view(w, n, -1).mean(dim=1)
            preference = F.log_softmax(model.programmer_scale * model.similarity(proposal), dim=-1)       # (W,K)
            top = preference.topk(min(branch, preference.shape[1]), dim=1)
            total = (score[:, None] + top.values).flatten()
            if critic is not None:
                # run every extension, then rank by preference and by where it lands
                parent = torch.arange(w, device=dx.device).repeat_interleave(top.values.shape[1])
                code = top.indices.flatten()
                made = model.run_code(model.encoder(grid_d[parent].flatten(0, 1)), dx.repeat(len(parent), 1, 1), code.repeat_interleave(n)).argmax(dim=-1)
                left = critic(model.with_context(model.encoder(made), dx.repeat(len(parent), 1, 1)), model.with_context(target.repeat(len(parent), 1, 1), dx.repeat(len(parent), 1, 1)))
                left = torch.softmax(left.flatten(1).float(), dim=1)
                expected = (left * torch.arange(left.shape[1], device=dx.device)).sum(dim=1).view(len(parent), n).mean(dim=1)
                keep = (total - critic_weight * expected).topk(min(beam, len(total))).indices
            else:
                keep = total.topk(min(beam, len(total))).indices
            parent, code = keep // top.values.shape[1], top.indices.flatten()[keep]
            score, program = total[keep], torch.cat([program[parent], code[:, None]], dim=1)
            w = len(keep)
            grid_d = model.run_code(model.encoder(grid_d[parent].flatten(0, 1)), dx.repeat(w, 1, 1), code.repeat_interleave(n)).argmax(dim=-1).view(w, n, size, size)
            grid_q = model.run_code(model.encoder(grid_q[parent].flatten(0, 1)), qx.repeat(w, 1, 1), code.repeat_interleave(q)).argmax(dim=-1).view(w, q, size, size)
            solved = (grid_d == dy[None]).flatten(1).all(dim=1)
            for i in torch.nonzero(solved).flatten().tolist():
                found.append({"length": t + 1, "program": program[i].tolist(), "answers": grid_q[i].clone(), "score": float(score[i])})
            alive = ~solved
            grid_d, grid_q, score, program = grid_d[alive], grid_q[alive], score[alive], program[alive]
            if len(grid_d) == 0:
                break
    return found


def vote(found: list[dict], q: int) -> list[list[torch.Tensor]]:
    """Per test input, up to two answers: the verified programs vote with weight 0.5^length."""
    answers = []
    for j in range(q):
        tally, grids = defaultdict(float), {}
        for f in found:
            key = f["answers"][j].cpu().numpy().tobytes()
            tally[key] += 0.5 ** f["length"]
            grids[key] = f["answers"][j]
        answers.append([grids[k] for k, _ in sorted(tally.items(), key=lambda kv: -kv[1])[:2]])
    return answers


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--file", type=Path, required=True)
    parser.add_argument("--tasks", type=int, nargs=2)
    parser.add_argument("--part", type=int, nargs=2, help="i n: every n-th task from the i-th")
    parser.add_argument("--beam", type=int, default=64)
    parser.add_argument("--branch", type=int, default=16)
    parser.add_argument("--length", type=int, default=6)
    parser.add_argument("--critic", type=Path, help="a remaining-steps critic written by scripts/arc/train_critic.py, added to the ranking")
    parser.add_argument("--critic-weight", type=float, default=1.0)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    device = torch.device("cuda")
    model, config, step = load_run(args.run, device, args.checkpoint)
    critic = None
    if args.critic:
        from core.registry import PROGRAMMERS, build
        saved = torch.load(args.critic, map_location="cpu", weights_only=False)
        critic = build(PROGRAMMERS, dict(saved["config"])).to(device).eval()
        critic.load_state_dict(saved["state"])
    f = np.load(args.file)
    t = lambda a: torch.from_numpy(np.ascontiguousarray(a)).long().to(device)  # noqa: E731
    lo, hi = args.tasks if args.tasks else (0, len(f["names"]))
    tasks = list(range(lo, hi))
    if args.part:
        tasks = tasks[args.part[0]::args.part[1]]
    rows = []
    for k in tasks:
        d, q = np.flatnonzero(f["demo_task"] == k), np.flatnonzero(f["test_task"] == k)
        if len(d) == 0 or len(q) == 0:
            continue
        dx, dy, qx, qy = t(f["demo_inputs"][d]), t(f["demo_outputs"][d]), t(f["test_inputs"][q]), t(f["test_outputs"][q])
        found = search(model, dx, dy, qx, args.beam, args.branch, args.length, critic, args.critic_weight)
        guesses = vote(found, len(qx))
        first = float(np.mean([bool(g and (g[0] == qy[j]).all()) for j, g in enumerate(guesses)]))
        two = float(np.mean([any(bool((a == qy[j]).all()) for a in g) for j, g in enumerate(guesses)]))
        answer, length, support = l2t_task(model, dx, dy, qx)
        shortest = min((p["length"] for p in found), default=0)
        rows.append({"task": k, "name": str(f["names"][k]), "verified": len(found), "shortest": shortest, "right1": first, "right2": two,
                     "programs": [p["program"] for p in found[:8]],
                     "programmer_alone": float((answer == qy).flatten(1).all(dim=1).float().mean()), "programmer_alone_reproduces": support})
    solved = [r for r in rows if r["verified"]]
    codes = Counter(c for r in solved for c in r["programs"][0])
    out = {"run": args.run.name, "step": step, "file": args.file.name, "tasks": len(rows), "beam": args.beam, "branch": args.branch, "length": args.length,
           "tasks with a verified program": float(np.mean([bool(r["verified"]) for r in rows])),
           "tests right, one guess": float(np.mean([r["right1"] for r in rows])),
           "tests right, two guesses": float(np.mean([r["right2"] for r in rows])),
           "tests right where a program is verified, one guess": float(np.mean([r["right1"] for r in solved])) if solved else None,
           "shortest verified length": dict(sorted(Counter(r["shortest"] for r in solved).items())),
           "distinct codes in the first verified programs": len(codes),
           "the programmer's own program: tests right": float(np.mean([r["programmer_alone"] for r in rows])),
           "the programmer's own program: reproduces the demonstrations": float(np.mean([r["programmer_alone_reproduces"] for r in rows])),
           "per_task": rows}
    for key, v in out.items():
        if key != "per_task":
            print(f"{key}: {v}")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
