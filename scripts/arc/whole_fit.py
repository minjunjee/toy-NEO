#!/usr/bin/env python3
"""How well a step model reproduces the whole tasks it is trained on, measured the same way for every model: on training
episodes of the whole-task train files (seen through the training views), the share of pairs and of episodes whose output the
model's program reproduces exactly.

For MODELS["neo_arc_em"] the program is the one its E step would choose (find_programs with `--beam`, also for a checkpoint
trained without it) and, next to it, the programmer's own program. For MODELS["neo_arc_l2t"] it is the program the model runs
in evaluation mode (each pair from the other pairs' proposals), at the length the model chooses.

    python scripts/arc/whole_fit.py --run runs/arc16_neo_em_prog_s0 --checkpoint runs/arc16_neo_em_prog_s0/ckpt/step-008000.pt
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts" / "arc"))
from core.registry import DATASETS, build  # noqa: E402
from evals.arc import autocast  # noqa: E402
from evaluate import load_run  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--batches", type=int, default=12)
    parser.add_argument("--beam", type=int, default=8)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    device = torch.device("cuda")
    model, config, step = load_run(args.run, device, args.checkpoint)
    data = build(DATASETS, config["data"])
    loader = data.train_loader(64, args.batches, 0, 12345, 0, 1, 4, True)
    em = hasattr(model, "find_programs")
    single_sources = torch.tensor(list(getattr(model, "one_step_sources", []) or [-1]), device=device)
    stats = {"pairs": [], "episodes": [], "own_pairs": [], "own_episodes": [], "length": [], "source": []}
    torch.manual_seed(0)
    with torch.no_grad(), autocast(device):
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items() if isinstance(v, torch.Tensor)}
            whole = ~torch.isin(batch["source"], single_sources)
            x, y, m = batch["inputs"][whole], batch["outputs"][whole], batch["mask"][whole]
            c = batch["contexts"][whole] if "contexts" in batch else x
            r, n = x.shape[:2]
            flat_x, flat_y, flat_c, there = x.flatten(0, 1), y.flatten(0, 1), c.flatten(0, 1), m.float()
            count = there.sum(dim=1, keepdim=True)
            each = lambda v: v.repeat_interleave(n)  # noqa: E731
            if em:
                def run(program, ends):
                    grid, final = flat_x, flat_x
                    for t in range(program.shape[1]):
                        grid = model.run_code(model.encoder(grid), flat_c, each(program[:, t])).argmax(dim=-1)
                        final = torch.where(each(ends == t)[:, None, None], grid, final)
                    return final
                kept = (model.whole_beam, model.whole_branch, model.whole_random)
                model.whole_beam, model.whole_branch, model.whole_random = args.beam, 4, 2
                program, ends, _ = model.find_programs(flat_x, flat_y, flat_c, there, count)
                model.whole_beam, model.whole_branch, model.whole_random = kept
                made = run(program, ends)
                # the programmer's own program: its first choice at every step, the shortest length that reproduces, else the last
                target, cur = model.encoder(flat_y), flat_x
                own, grids = torch.zeros(r, model.max_steps, dtype=torch.long, device=device), []
                for t in range(model.max_steps):
                    prop = (model.proposals(model.encoder(cur), target, flat_c).view(r, n, -1) * there[..., None]).sum(dim=1) / count
                    own[:, t] = model.similarity(prop).argmax(dim=-1)
                    cur = model.run_code(model.encoder(cur), flat_c, each(own[:, t])).argmax(dim=-1)
                    grids.append(cur)
                right = torch.stack([((g == flat_y).flatten(1).all(dim=1).view(r, n) | ~m).all(dim=1) for g in grids], dim=1)
                own_end = torch.where(right.any(dim=1), right.float().argmax(dim=1), torch.full((r,), model.max_steps - 1, device=device))
                own_made = run(own, own_end)
                stats["length"] += (ends + 1).tolist()
            else:
                out = model({"inputs": x, "outputs": y, "mask": m, "contexts": c, "source": batch["source"][whole]})
                made = own_made = out.logits_by_loop[0].argmax(dim=-1)
                stats["length"] += model.last_lengths.tolist()
            for key, grid in (("", made), ("own_", own_made)):
                pair = (grid == flat_y).flatten(1).all(dim=1).view(r, n)
                stats[key + "pairs"] += pair[m].tolist()
                stats[key + "episodes"] += (pair | ~m).all(dim=1).tolist()
            stats["source"] += batch["source"][whole].tolist()
    source = np.array(stats["source"])
    out = {"run": args.run.name, "step": step, "episodes": len(stats["episodes"]), "beam": args.beam if em else None,
           "pairs reproduced": float(np.mean(stats["pairs"])), "episodes with every pair reproduced": float(np.mean(stats["episodes"])),
           "mean program length": float(np.mean(stats["length"]))}
    if em:
        out["the programmer's own program: pairs reproduced"] = float(np.mean(stats["own_pairs"]))
        out["the programmer's own program: episodes"] = float(np.mean(stats["own_episodes"]))
    for k in np.unique(source):
        out[f"episodes with every pair reproduced, train file {k}"] = float(np.mean(np.array(stats["episodes"])[source == k]))
    print(json.dumps(out, indent=1))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
