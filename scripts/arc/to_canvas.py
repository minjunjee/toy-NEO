#!/usr/bin/env python3
"""A task file of this repo on a larger canvas: every grid stays in the top left corner and the rest is padding. Train files
(inputs, outputs, ...) and task files (demo_inputs, demo_outputs, test_inputs, test_outputs, ...) both work; everything else
in the file is copied. With the larger canvas the usual tools enlarge and move grids that filled the old canvas.

    python scripts/arc/to_canvas.py --size 64 data/arc/rearc_train_30.npz data/arc/arc_evaluation_30.npz
writes data/arc/rearc_train_64.npz and data/arc/arc_evaluation_64.npz (the old size in the name is replaced).
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from data.arc_tasks import PAD  # noqa: E402

GRIDS = ("inputs", "outputs", "contexts", "demo_inputs", "demo_outputs", "test_inputs", "test_outputs")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", type=Path, nargs="+")
    parser.add_argument("--size", type=int, required=True)
    args = parser.parse_args()
    for path in args.files:
        with np.load(path, allow_pickle=True) as f:
            out = {}
            for key in f.files:
                a = f[key]
                if key in GRIDS:
                    old = a.shape[-1]
                    big = np.full((*a.shape[:-2], args.size, args.size), PAD, dtype=a.dtype)
                    big[..., :old, :old] = a
                    a = big
                out[key] = a
        target = path.with_name(re.sub(r"_\d+(?=(_[a-z0-9]+)*\.npz$)", f"_{args.size}", path.name, count=1))
        if target == path:
            target = path.with_name(path.stem + f"_{args.size}.npz")
        np.savez_compressed(target, **out)
        print(target, {k: out[k].shape for k in out if k in GRIDS})


if __name__ == "__main__":
    main()
