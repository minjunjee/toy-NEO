#!/usr/bin/env python3
"""Train the prior (scripts/carc/prior.py) to say which codes apply to an object, from what execution found
(scripts/carc/prior_labels.py).

A sample is an episode, one code of its theory, and one object asked about: three times in four a study pair left out of the
episode (the other eleven are the examples, the answer is what execution found for the pair), else a query whose output the
whole theory reproduces (the twelve study pairs are the examples, the answer is yes). Pairs whose answer cannot be told are
examples with that label and are never asked about.

Reported on episodes the prior has not seen: how often it is right about a left-out study pair, by the answer, and about a query.

    python scripts/carc/train_prior.py --train data/carc/carc1860_train_labels_*.npz --held data/carc/carc1860_val_labels.npz --out runs/carc_prior_1860_s0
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
sys.path.insert(0, str(REPO / "scripts" / "carc"))
from prior import Prior  # noqa: E402
from theory import own_frame  # noqa: E402


def load(paths, device):
    parts = [np.load(p) for p in paths]
    keys = ("attended", "beside", "shows", "length", "query_attended", "query_beside", "query_fine")
    return {k: torch.from_numpy(np.concatenate([p[k] for p in parts])).to(device) for k in keys}


def batch(data, count: int, generator, study_share: float = 0.75):
    """-> examples' grids (B,12,S,S) twice, labels (B,12), which are there (B,12), the asked object's grids (B,S,S) twice, the answer (B,)."""
    device = data["shows"].device
    usable = torch.nonzero(data["length"] > 0).flatten()
    ep = usable[torch.randint(len(usable), (count,), generator=generator, device=device)]
    slot = (torch.rand(count, generator=generator, device=device) * data["length"][ep]).long()
    shows = data["shows"][ep].gather(2, slot[:, None, None].expand(-1, 12, 1)).squeeze(2).long()         # (B,12) in -1,0,1,2
    sure = (shows == 0) | (shows == 1)
    study = (torch.rand(count, generator=generator, device=device) < study_share) & sure.any(dim=1)
    pick = torch.multinomial(sure.float() + 1e-9, 1, generator=generator).squeeze(1)                       # a study pair whose answer is known
    fine = data["query_fine"][ep]
    query = torch.multinomial(fine.float() + 1e-9, 1, generator=generator).squeeze(1)
    keep = study | fine.any(dim=1)                                                                        # an episode with nothing to ask is dropped
    rows = torch.arange(count, device=device)
    asked_a = torch.where(study[:, None, None], data["attended"][ep, pick], data["query_attended"][ep, query]).long()
    asked_b = torch.where(study[:, None, None], data["beside"][ep, pick], data["query_beside"][ep, query]).long()
    answer = torch.where(study, shows[rows, pick], torch.ones_like(pick)).float()
    there = torch.ones(count, 12, dtype=torch.bool, device=device)
    there[rows[study], pick[study]] = False
    labels = torch.where(shows < 0, torch.full_like(shows, 2), shows)                                     # a pair the theory does not explain: cannot be told
    return (data["attended"][ep].long()[keep], data["beside"][ep].long()[keep], labels[keep], there[keep], asked_a[keep], asked_b[keep], answer[keep], study[keep])


def logits(prior, a, b, labels, there, asked_a, asked_b):
    n, m, size = a.shape[0], a.shape[1], a.shape[-1]
    examples = prior.encode(own_frame(a.reshape(-1, size, size)), b.reshape(-1, size, size)).view(n, m, -1)
    return prior.decide(examples, labels, prior.encode(own_frame(asked_a), asked_b), there)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--train", type=Path, nargs="+", required=True)
    parser.add_argument("--held", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=8000)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    device = torch.device("cuda")
    torch.manual_seed(args.seed)
    generator = torch.Generator(device=device).manual_seed(args.seed)
    data, held = load(args.train, device), load([args.held], device)
    prior = Prior().to(device)
    optimizer = torch.optim.AdamW(prior.parameters(), lr=args.lr, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=args.lr, total_steps=args.steps, pct_start=0.05)
    args.out.mkdir(parents=True, exist_ok=True)
    for step in range(1, args.steps + 1):
        *inputs, answer, _ = batch(data, args.batch, generator)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = logits(prior, *inputs)
        loss = F.binary_cross_entropy_with_logits(out.float(), answer)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(prior.parameters(), 1.0)
        optimizer.step(); schedule.step()
        if step % 500 == 0 or step == args.steps:
            prior.eval()
            right = {"yes": [], "no": [], "query": []}
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                check = torch.Generator(device=device).manual_seed(1)
                for _ in range(20):
                    *inputs, answer, study = batch(held, 512, check)
                    said = logits(prior, *inputs).float() > 0
                    ok = said == (answer > 0.5)
                    right["yes"].append(ok[study & (answer > 0.5)]); right["no"].append(ok[study & (answer < 0.5)]); right["query"].append(ok[~study])
            report = {k: float(torch.cat(v).float().mean()) for k, v in right.items()}
            print(json.dumps({"step": step, "loss": round(float(loss), 4), **{f"held-out, {k}": round(v, 4) for k, v in report.items()}}), flush=True)
            prior.train()
    torch.save({"state": prior.state_dict(), "report": report, "steps": args.steps, "parameters": sum(p.numel() for p in prior.parameters())}, args.out / "prior.pt")
    print("saved", args.out / "prior.pt", "parameters", sum(p.numel() for p in prior.parameters()))


if __name__ == "__main__":
    main()
