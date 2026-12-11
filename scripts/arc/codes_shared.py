#!/usr/bin/env python3
"""Which codebook codes do the transformation episodes and the re-ARC tasks share? For a codebook run trained on a mix of train files.

For each train file of the run, `--episodes` episodes are drawn; the programmer reads each one and every piece of its program is
given its nearest code. Reported per file: codes in use and the median number of different tasks per code; and the codes that
both files use, with the share of re-ARC episodes whose program holds at least one code that the transformations also use.

    python scripts/arc/codes_shared.py --run runs/arc16_codes_three_book_fine_prim_s0
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts" / "arc"))
from data.arc_tasks import ArcEpisodes  # noqa: E402
from core.registry import DATASETS, build  # noqa: E402
from evaluate import load_run  # noqa: E402


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=4096)
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, config, step = load_run(args.run, device)
    data = build(DATASETS, {**config["data"], "evals": {}})
    rng = np.random.default_rng(0)
    used, per_task, programs = {}, {}, {}
    for path in config["data"]["train"]:
        source = ArcEpisodes(path, data.pairs, data.tables, data.symmetries, 0)
        codes_of = defaultdict(set)
        rows_codes = []
        for _ in range(0, args.episodes, 256):
            batch = source.rows(rng.integers(0, len(source), size=256), rng)
            x, y = torch.from_numpy(batch["inputs"]).long().to(device), torch.from_numpy(batch["outputs"]).long().to(device)
            b, n = x.shape[:2]
            mask = torch.from_numpy(batch["mask"]).to(device).float()[..., None]
            code = (model.pair_codes(x.flatten(0, 1), y.flatten(0, 1)).view(b, n, -1) * mask).sum(dim=1) / mask.sum(dim=1)
            index = model.nearest(code.view(b, model.steps, -1)).cpu()
            for row in range(b):
                ks = set(index[row].tolist()); rows_codes.append(ks)
                for k in ks:
                    codes_of[k].add(int(source.task[batch["index"][row]]) if "index" in batch else int(batch["task"][row]))
        name = Path(path).stem
        used[name] = set(codes_of)
        per_task[name] = float(np.median([len(v) for v in codes_of.values()]))
        programs[name] = rows_codes
    names = list(used)
    report = {"run": args.run.name, "step": step, "files": {k: {"codes_in_use": len(used[k]), "median_tasks_per_code": per_task[k]} for k in names}}
    if len(names) == 2:
        a, b = names
        both = used[a] & used[b]
        report["codes_used_by_both"] = len(both)
        report[f"share_of_{a}_episodes_with_a_code_of_{b}"] = float(np.mean([bool(r & used[b]) for r in programs[a]]))
        report[f"share_of_{a}_program_pieces_that_{b}_also_uses"] = float(np.mean([len(r & used[b]) / max(len(r), 1) for r in programs[a]]))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
