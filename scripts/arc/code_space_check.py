#!/usr/bin/env python3
"""Can a known operation be found again by fitting a free code? A check of the space between the codes of a step model.

The wake's new codes are free vectors fitted by gradient with the weights frozen (scripts/arc/wake_block.py). That can only work
if the executor does something sensible for vectors that are not codebook codes and if the loss leads from a wrong vector to a
right one. Here that is measured where the right answer is known: one-step operations of data/arc/tsteps16.npz that a code of the
codebook already reproduces on six pairs. For each, a free vector is fitted on four of the pairs from three starts (the right code
with noise of half its length, a random other code, the mean of the codebook) and counted as found when it reproduces the two
pairs left out. The right code itself reproduces them by construction, so every miss is a failure of the fitting.

Also: along the straight line from one code to another, how often the executor's output is the output of one of the two ends.

    python scripts/arc/code_space_check.py --run runs/arc16_neo_em_prog_s0
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts" / "arc"))
from evals.arc import autocast  # noqa: E402
from evaluate import load_run  # noqa: E402


def run(model, x, c, codes):
    """Grids (M,S,S), contexts, one free vector per grid (M,D) -> logits, with no codebook in between."""
    return model.decoder(model.executor(model.with_context(model.encoder(x), c), codes[:, None, :].to(model.encoder.embedding.weight.dtype)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--tasks", type=int, default=160)
    args = parser.parse_args()
    device = torch.device("cuda")
    model, config, step = load_run(args.run, device, args.checkpoint)
    for p in model.parameters():
        p.requires_grad_(False)
    f = np.load(REPO / "data/arc/tsteps16.npz", allow_pickle=True)
    t = lambda a: torch.from_numpy(np.ascontiguousarray(a)).long().to(device)  # noqa: E731
    order = np.argsort(f["task"], kind="stable")
    starts = np.searchsorted(f["task"][order], np.arange(len(f["names"]) + 1))
    book = model.book.weight.float()
    rng = np.random.default_rng(0)
    em = hasattr(model, "try_codes")
    # operations a codebook code reproduces on six pairs
    known = []
    with torch.no_grad(), autocast(device):
        for k in rng.permutation(len(f["names"])):
            rows = order[starts[k]: starts[k] + 6]
            if len(rows) < 6:
                continue
            x, y, c = t(f["inputs"][rows]), t(f["outputs"][rows]), t(f["contexts"][rows])
            if em:
                every = torch.arange(model.size, device=device).expand(6, -1)
                code = int(model.try_codes(model.with_context(model.encoder(x), c), y, every).sum(dim=0).argmin())
            else:
                current = model.encoder(x)
                model.step(current, model.proposals(current, model.encoder(y), c).mean(dim=0, keepdim=True).expand(6, -1), c)
                code = int(model.last_indices[0, 0])
            if bool((run(model, x, c, book[code][None].expand(6, -1)).argmax(dim=-1) == y).flatten(1).all()):
                known.append((x, y, c, code))
            if len(known) >= args.tasks:
                break
    n = len(known)
    x, y, c = (torch.stack([k[i] for k in known]) for i in range(3))             # (n,6,S,S)
    right = torch.tensor([k[3] for k in known], device=device)
    length = book[right].norm(dim=-1, keepdim=True)
    other = torch.tensor([int(rng.choice([j for j in range(len(book)) if j != int(r)])) for r in right], device=device)
    torch.manual_seed(0)
    begin = {"the right code with noise": book[right] + 0.5 * length * F.normalize(torch.randn_like(book[right]), dim=-1),
             "another code": book[other], "the mean code": book.mean(dim=0, keepdim=True).expand(n, -1).clone()}
    out = {"run": args.run.name, "step": step, "operations a code reproduces": n, "code size": int(book.shape[1])}
    for name, start in begin.items():
        codes = start.clone().requires_grad_(True)
        optimizer = torch.optim.Adam([codes], lr=args.lr)
        fit_x, fit_y, fit_c = x[:, :4].flatten(0, 1), y[:, :4].flatten(0, 1), c[:, :4].flatten(0, 1)
        for _ in range(args.steps):
            with autocast(device):
                logits = run(model, fit_x, fit_c, codes.repeat_interleave(4, dim=0))
                loss = F.cross_entropy(logits.float().flatten(0, 2), fit_y.flatten(), reduction="none").view(n, -1).mean(dim=1).sum()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        with torch.no_grad(), autocast(device):
            before = (run(model, x[:, 4:].flatten(0, 1), c[:, 4:].flatten(0, 1), start.repeat_interleave(2, dim=0)).argmax(dim=-1) == y[:, 4:].flatten(0, 1)).flatten(1).all(dim=1).view(n, 2).all(dim=1)
            fitted = (run(model, fit_x, fit_c, codes.detach().repeat_interleave(4, dim=0)).argmax(dim=-1) == fit_y).flatten(1).all(dim=1).view(n, 4).all(dim=1)
            held = (run(model, x[:, 4:].flatten(0, 1), c[:, 4:].flatten(0, 1), codes.detach().repeat_interleave(2, dim=0)).argmax(dim=-1) == y[:, 4:].flatten(0, 1)).flatten(1).all(dim=1).view(n, 2).all(dim=1)
        out[f"start: {name}"] = {"held-out pairs reproduced before fitting": float(before.float().mean()), "fitted pairs reproduced": float(fitted.float().mean()),
                                 "held-out pairs reproduced after fitting": float(held.float().mean()),
                                 "distance moved, in code lengths": float(((codes.detach() - start).norm(dim=-1) / length.squeeze(1)).mean())}
    # the line between two codes
    with torch.no_grad(), autocast(device):
        xs, cs = x[:, 0], c[:, 0]
        ends = [run(model, xs, cs, book[right]).argmax(dim=-1), run(model, xs, cs, book[other]).argmax(dim=-1)]
        differ = (ends[0] != ends[1]).flatten(1).any(dim=1)
        line = {}
        for lam in (0.25, 0.5, 0.75):
            mid = run(model, xs, cs, (1 - lam) * book[right] + lam * book[other]).argmax(dim=-1)
            same = torch.stack([(mid == e).flatten(1).all(dim=1) for e in ends], dim=1).any(dim=1)
            line[str(lam)] = float(same[differ].float().mean())
        out["on the line between two codes whose outputs differ, the output equals one of the ends"] = line
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
