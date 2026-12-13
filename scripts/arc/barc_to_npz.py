#!/usr/bin/env python3
"""Generated tasks of BARC (a jsonl with one task per line: `source` the generator's code, `examples` a list of [input, output]
grids, `seeds` the ARC training tasks its generator was written from) as a train file of this repo.

A task is kept when every grid of its examples fits the canvas, it has at least `--min-pairs` examples, grids hold only the ten
colours, and not every output equals its input. Up to `--max-pairs` examples per task are kept. Lines that do not parse (the
download was cut) are skipped. Written: inputs, outputs (N, S, S) with the grid in the top left corner and PAD elsewhere, shapes
(N, 4), task (N,), names (T,) the line numbers.

    python scripts/arc/barc_to_npz.py --source /data/minjun_dev/toy-NEO/arc/barc/data_100k.jsonl --size 16 --out data/arc/barc_16.npz
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from data.arc_tasks import PAD  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--size", type=int, required=True)
    parser.add_argument("--min-pairs", type=int, default=4)
    parser.add_argument("--max-pairs", type=int, default=30)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    inputs, outputs, shapes, task, names = [], [], [], [], []
    read = broken = 0
    with open(args.source) as f:
        for number, line in enumerate(f):
            try:
                examples = json.loads(line).get("examples") or []
            except json.JSONDecodeError:
                broken += 1
                continue
            read += 1
            pairs = []
            for pair in examples[: args.max_pairs]:
                try:
                    x, y = (np.asarray(g, dtype=np.int64) for g in pair[:2])
                except (ValueError, TypeError):
                    pairs = []
                    break
                if x.ndim != 2 or y.ndim != 2 or max(*x.shape, *y.shape) > args.size or min(*x.shape, *y.shape) < 1 or x.min() < 0 or y.min() < 0 or x.max() > 9 or y.max() > 9:
                    pairs = []
                    break
                pairs.append((x, y))
            if len(pairs) < args.min_pairs or all(x.shape == y.shape and (x == y).all() for x, y in pairs):
                continue
            for x, y in pairs:
                a, b = (np.full((args.size, args.size), PAD, dtype=np.uint8) for _ in range(2))
                a[: x.shape[0], : x.shape[1]] = x
                b[: y.shape[0], : y.shape[1]] = y
                inputs.append(a); outputs.append(b); shapes.append([*x.shape, *y.shape]); task.append(len(names))
            names.append(f"barc{number}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, inputs=np.stack(inputs), outputs=np.stack(outputs), shapes=np.asarray(shapes, dtype=np.int64),
                        task=np.asarray(task, dtype=np.int64), names=np.asarray(names))
    print(f"{args.out}: {len(names)} tasks, {len(inputs)} pairs from {read} lines read ({broken} broken)")


if __name__ == "__main__":
    main()
