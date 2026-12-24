#!/usr/bin/env python3
"""Which transformations a frozen model still has a code for: of the pairs of a split that show one transformation, the share
some code of the codebook reproduces exactly, per transformation. The true transformation is read only to group the report.

    python scripts/carc/retention.py --run runs/cont1860_p1_s0 --file data/carc/carc1860_val_episodes.npz --episodes 2000
"""
from __future__ import annotations

import argparse
import json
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
from theory import cut, run  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--file", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=2000)
    parser.add_argument("--selector", action="store_true", help="the model's own selector cuts the grids (MODELS[neo_carc_masked]), not the rule")
    parser.add_argument("--no-context", action="store_true", help="a step sees nothing of the original input")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    device = torch.device("cuda")
    model, config, step = load_run(args.run, device, args.checkpoint)
    with np.load(args.file) as f:
        sx, sy, qx, true, names = f["study_x"][: args.episodes], f["study_y"][: args.episodes], f["query_x"][: args.episodes], f["transformations"][: args.episodes], [str(n) for n in f["names"]]
    t = lambda a: torch.from_numpy(np.ascontiguousarray(a)).long().to(device)  # noqa: E731
    if args.selector:
        from eval_systematicity import cut_learned
        parts = []
        for s in range(0, len(sx), 64):
            layer, goal = cut_learned(model, t(sx[s: s + 64]), t(sy[s: s + 64]), t(qx[s: s + 64]), seed=s)[:2]
            parts += list(zip(layer.cpu().numpy(), goal.cpu().numpy()))
    else:
        with Pool(32) as pool:
            parts = pool.map(cut, [(a, b, c, False) for a, b, c in zip(sx, sy, qx)], chunksize=32)
    if args.no_context:
        sx = np.zeros_like(sx)
    k, got = model.size, []
    for s in range(0, len(sx), 64):
        block = parts[s: s + 64]
        layer, goal, ctx = t(np.stack([b[0][:6] for b in block])), t(np.stack([b[1][:6] for b in block])), t(sx[s: s + 64, :6])
        e, size = layer.shape[0], layer.shape[-1]
        made = run(model, layer[:, :, None].expand(-1, -1, k, -1, -1).reshape(-1, size, size), ctx[:, :, None].expand(-1, -1, k, -1, -1).reshape(-1, size, size),
                   torch.arange(k, device=device).repeat(e * 6)).view(e, 6, k, size, size)
        got.append((made == goal[:, :, None]).flatten(3).all(dim=3).any(dim=2).cpu().numpy())
    got = np.concatenate(got)                                    # (E,6): two pairs per rule, in the file's order
    which = np.repeat(true, 2, axis=1)                           # (E,6) the transformation each pair shows
    out = {"run": args.run.name, "step": step, "episodes": len(sx), "by transformation": {names[h]: round(float(got[which == h].mean()), 4) for h in range(len(names)) if (which == h).any()}}
    kinds = sorted({n.split(":")[0] for n in names})
    out["by kind"] = {kind: round(float(np.mean([got[which == h].mean() for h in range(len(names)) if names[h].startswith(kind) and (which == h).any()])), 4) for kind in kinds
                      if any(names[h].startswith(kind) and (which == h).any() for h in range(len(names)))}
    print(json.dumps(out))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(out))


if __name__ == "__main__":
    main()
