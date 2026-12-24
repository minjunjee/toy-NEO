#!/usr/bin/env python3
"""A remaining-steps critic for a trained hard EM step model, learned from the model's own dreams. No label is used.

The search over programs (scripts/arc/search_eval.py) ranks partial programs by the programmer's preference alone. In the grid
world a critic added to that ranking raised what the search found (scripts/babytheorist/train_critic.py); this is the same part
for ARC. In a dream the number of steps left to the target is known: a random program of one to `--max-dream` codes in use (drawn
by their share of first places) is run by the frozen executor on training inputs, grids decoded between steps; the last grid is
the target. From a grid on the way and the target, the critic predicts how many grid-changing steps are left (steps that do not
change the grid are not counted, and a grid the dream passes again later is left out). The critic has the programmer's form, a
transformer over the grid and the target joined cell by cell with the task's input as context, smaller, with `--max-dream` + 1
outputs read as a distribution. The model is not changed.

    python scripts/arc/train_critic.py --run runs/arc16_neo_em_place_long_s0 --out runs/arc16_neo_em_place_long_s0/critic.pt
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from torch.nn import functional as F

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts" / "arc"))
from core.registry import DATASETS, PROGRAMMERS, build  # noqa: E402
from evaluate import load_run  # noqa: E402


def critic_config(model_config: dict, d_model: int, layers: int, max_dream: int) -> dict:
    programmer = model_config["programmer"]
    return {"type": "token_pair_transformer", "state_dim": programmer["state_dim"], "d_model": d_model, "action_dim": max_dream + 1, "num_heads": 8,
            "d_ff": 4 * d_model, "num_layers": layers, "grid_dim": programmer["grid_dim"], "dropout": 0.0, "layer_norm_eps": 1.0e-6}


def read(model, critic, grids, targets, contexts):
    """(M,S,S) grids, targets and contexts -> (M, max_dream + 1) logits of the steps left."""
    return critic(model.with_context(model.encoder(grids), contexts), model.with_context(model.encoder(targets), contexts)).flatten(1).float()


@torch.no_grad()
def dream(model, x, contexts, max_dream: int, min_share: float):
    """Grids along dreamed programs from the inputs x (M,S,S), with the dream's target and the grid-changing steps left."""
    m, size = len(x), model.size
    used = torch.nonzero(model.usage >= min_share / size).flatten()
    share = model.usage[used].float()
    lengths = torch.randint(1, max_dream + 1, (m,), device=x.device)
    programs = used[torch.multinomial(share / share.sum(), m * max_dream, replacement=True)].view(m, max_dream)
    grids = [x]
    for t in range(max_dream):
        out = model.run_code(model.encoder(grids[-1]), contexts, programs[:, t]).argmax(dim=-1)
        grids.append(torch.where((t < lengths).view(-1, 1, 1), out, grids[-1]))
    target = grids[-1]
    moved = torch.stack([grids[t + 1].ne(grids[t]).flatten(1).any(dim=1) & (t < lengths) for t in range(max_dream)], dim=1)
    left = moved.flip(1).long().cumsum(1).flip(1)
    states, targets, ctx, labels = [], [], [], []
    for t in range(max_dream + 1):
        fresh = torch.ones(m, dtype=torch.bool, device=x.device)
        for later in range(t + 1, max_dream + 1):
            fresh &= ~(grids[later].eq(grids[t]).flatten(1).all(dim=1) & (later <= lengths) & grids[t].ne(target).flatten(1).any(dim=1))
        keep = (t <= lengths) & fresh & ((moved[:, t] if t < max_dream else torch.zeros_like(fresh)) | grids[t].eq(target).flatten(1).all(dim=1))
        index = torch.nonzero(keep).flatten()
        states.append(grids[t][index]); targets.append(target[index]); ctx.append(contexts[index])
        labels.append(left[index, t] if t < max_dream else torch.zeros(len(index), dtype=torch.long, device=x.device))
    return torch.cat(states), torch.cat(targets), torch.cat(ctx), torch.cat(labels)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=6000)
    parser.add_argument("--examples", type=int, default=512)
    parser.add_argument("--max-dream", type=int, default=6)
    parser.add_argument("--min-share", type=float, default=0.25)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3.0e-4)
    args = parser.parse_args()
    device = torch.device("cuda")
    torch.manual_seed(0)
    model, config, step = load_run(args.run, device, args.checkpoint)
    for p in model.parameters():
        p.requires_grad_(False)
    cfg = critic_config(config["model"], args.d_model, args.layers, args.max_dream)
    critic = build(PROGRAMMERS, dict(cfg)).to(device)
    optimizer = torch.optim.AdamW(critic.parameters(), lr=args.lr, weight_decay=0.01)
    data = build(DATASETS, config["data"])
    loader = data.train_loader(32, args.steps, 0, 7, 0, 1, 4, True)
    for i, batch in enumerate(loader):
        x = batch["inputs"].to(device).flatten(0, 1)
        c = batch["contexts"].to(device).flatten(0, 1) if "contexts" in batch else x
        present = batch["mask"].to(device).flatten().bool()
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            states, targets, ctx, labels = dream(model, x[present], c[present], args.max_dream, args.min_share)
            pick = torch.randint(len(labels), (args.examples,), device=device)
            logits = read(model, critic, states[pick], targets[pick], ctx[pick])
        loss = F.cross_entropy(logits, labels[pick])
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
        optimizer.step()
        if i % 500 == 0 or i == args.steps - 1:
            exact = (logits.argmax(dim=1) == labels[pick]).float().mean()
            print(f"step {i} loss {loss.item():.3f} exact {exact:.3f} mean left {labels[pick].float().mean():.2f}", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"config": cfg, "state": critic.state_dict(), "max_dream": args.max_dream, "run": args.run.name, "step": step}, args.out)
    print(args.out)


if __name__ == "__main__":
    main()
