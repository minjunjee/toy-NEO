#!/usr/bin/env python3
"""A pretraining set for scripts/arc/mdl_scale.py that adds BARC synthetic tasks to the 907 answer-bearing tasks.

BARC tasks (/data/minjun_dev/toy-NEO/arc/barc/data_100k.jsonl) are grids produced by generator programs that language models wrote
from seeds for ARC-AGI-1 training tasks; a row has 30 input-output pairs. A task is kept when its first --pairs pairs are rectangular
grids of colours 0 to 9 no larger than 30 by 30. The first --n kept tasks in a seeded order go in, each with --pairs pairs, all of
them as solved pairs (the model's format has every solved pair take a turn as the target). The evaluation tasks and their
solutions are copied unchanged; no evaluation task enters the pretraining set.

    python scripts/arc/mdl_barc_assets.py --n 2721 --out /data/minjun_dev/toy-NEO/arc/external/mdl_work/assets_barc2721
"""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np


def good(grid) -> bool:
    return (isinstance(grid, list) and 1 <= len(grid) <= 30 and all(isinstance(r, list) and len(r) == len(grid[0]) and 1 <= len(r) <= 30 for r in grid)
            and all(isinstance(v, int) and 0 <= v <= 9 for r in grid for v in r))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--barc", type=Path, default=Path("/data/minjun_dev/toy-NEO/arc/barc/data_100k.jsonl"))
    parser.add_argument("--base", type=Path, default=Path("/data/minjun_dev/toy-NEO/arc/external/mdl_work/twostage_base/assets"))
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--pairs", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    known = json.loads((args.base / "challenges.json").read_text())
    evaluation = json.loads((args.base / "priv_challenges.json").read_text())
    kept, broken = [], 0
    with args.barc.open() as f:
        for line in f:
            try:
                pairs = json.loads(line)["examples"][: args.pairs]
            except (json.JSONDecodeError, KeyError):                    # a cut-off line of the download
                broken += 1
                continue
            if len(pairs) == args.pairs and all(len(p) == 2 and good(p[0]) and good(p[1]) for p in pairs):
                kept.append([{"input": p[0], "output": p[1]} for p in pairs])
    order = np.random.default_rng(args.seed).permutation(len(kept))
    if args.n > len(kept):
        raise SystemExit(f"only {len(kept)} usable BARC tasks")
    out = dict(known)
    for j in order[: args.n]:
        name = f"barc{int(j):05d}"
        assert name not in out and name not in evaluation
        out[name] = {"train": kept[int(j)]}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "challenges.json").write_text(json.dumps(out))
    for name in ("priv_challenges.json", "solutions.json"):
        shutil.copy(args.base / name, args.out / name)
    rearc = args.base / "rearc_challenges.json"                         # the generated examples of the ARC-AGI-1 training tasks, when the base set uses them
    if rearc.exists() and not (args.out / rearc.name).exists():
        (args.out / rearc.name).symlink_to(rearc)
    print(json.dumps({"lines that do not parse": broken, "usable BARC tasks": len(kept), "added": args.n, "pairs a task": args.pairs, "pretraining tasks": len(out),
                      "solved pairs in the set": sum(len(t.get("train", [])) + len([p for p in t.get("test", []) if "output" in p]) for t in out.values())}))


if __name__ == "__main__":
    main()
