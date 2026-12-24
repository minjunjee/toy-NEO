#!/usr/bin/env python3
"""What execution finds in the episodes of a split, written down for training the prior (scripts/carc/prior.py).

With a hard EM model frozen, per episode: the theory that explains the most study pairs (scripts/carc/theory.py), for every
study pair which of the theory's codes it shows, and for every query whether the whole theory reproduces its output. Saved with
the attended objects and the objects that stay. Nothing of the benchmark's true transformations is read.

    python scripts/carc/prior_labels.py --run runs/carc10_neo_em_k16_s0 --file data/carc/carc1860_train_episodes.npz --episodes 30000 --out data/carc/carc1860_train_labels.npz
"""
from __future__ import annotations

import argparse
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts" / "arc"))
sys.path.insert(0, str(REPO / "scripts" / "carc"))
from evaluate import load_run  # noqa: E402
from theory import cut, explain, member, run, theories  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--file", type=Path, required=True)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--episodes", type=int, default=30000)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--pool", type=int, default=8)
    parser.add_argument("--processes", type=int, default=48)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    device = torch.device("cuda")
    model, config, step = load_run(args.run, device, args.checkpoint)
    with np.load(args.file) as f:
        sx, sy, qx, qy = (f[k][args.start: args.start + args.episodes] for k in ("study_x", "study_y", "query_x", "query_y"))
    with Pool(args.processes) as pool:
        parts = pool.map(cut, [(a, b, c, False) for a, b, c in zip(sx, sy, qx)], chunksize=32)
    t = lambda a: torch.from_numpy(np.ascontiguousarray(a)).long().to(device)  # noqa: E731
    shows, lengths, programs, fine = [], [], [], []
    for s in range(0, len(sx), args.batch):
        block = parts[s: s + args.batch]
        sl, st, _, ql, qr = (t(np.stack([b[i] for b in block])) for i in range(5))
        ctx, qctx, goal = t(sx[s: s + args.batch]), t(qx[s: s + args.batch]), t(qy[s: s + args.batch])
        codes, live, one, two = explain(model, sl, st, ctx, args.pool, True)
        chosen, _ = theories(one, two, live, 1)
        one_c, two_c = one.cpu().numpy(), two.cpu().numpy()
        e, q, size = ql.shape[0], ql.shape[1], ql.shape[-1]
        program = torch.full((e, 3), -1, dtype=torch.long, device=device)
        for i, found in enumerate(chosen):
            theory = found[0] if found else ()
            shows.append(member(one_c[i], two_c[i], theory) if theory else np.full((sl.shape[1], 3), -1, dtype=np.int8))
            lengths.append(len(theory))
            if theory:
                program[i, : len(theory)] = codes[i][list(theory)]
        grid = ql.reshape(-1, size, size)
        for step_ in range(3):
            code = program[:, step_].repeat_interleave(q)
            on = code >= 0
            if on.any():
                grid = grid.clone()
                grid[on] = run(model, grid[on], qctx.reshape(-1, size, size)[on], code[on])
        made = torch.where(qr != 0, qr, grid.view(e, q, size, size))
        fine.append((made == goal).flatten(2).all(dim=2).cpu().numpy())
        programs.append(program.cpu().numpy())
    np.savez(args.out, attended=np.stack([p[0] for p in parts]).astype(np.uint8), beside=np.stack([p[2] for p in parts]).astype(np.uint8),
             shows=np.stack(shows), length=np.array(lengths, dtype=np.int8), query_attended=np.stack([p[3] for p in parts]).astype(np.uint8),
             query_beside=np.stack([p[4] for p in parts]).astype(np.uint8), query_fine=np.concatenate(fine), program=np.concatenate(programs))
    shows_all, fine_all = np.stack(shows), np.concatenate(fine)
    print(f"{args.out.name}: {len(sx)} episodes; theory length {np.bincount(lengths, minlength=4).tolist()}; study pairs explained {(shows_all[:, :, 0] >= 0).mean():.3f}; "
          f"labels yes {(shows_all == 1).mean():.3f} no {(shows_all == 0).mean():.3f} cannot be told {(shows_all == 2).mean():.3f}; queries the whole theory reproduces {fine_all.mean():.3f}")


if __name__ == "__main__":
    main()
