#!/usr/bin/env python3
"""COGITAO's compositional-generalization study (Taoudi-Benchekroun et al., arXiv 2509.05249; Hugging Face yassinetb/COGITAO)
as npz files. Needs pyarrow (not in the project's environment: run with an interpreter that has it).

Every row of a split is an input grid, an output grid and the names of the transformations applied in order. Written per
setting and experiment and split: inputs, outputs (N,15,15), program (N,3) as indices into `names` (-1 past the end), names (the
same list for every file).

    python scripts/cogitao/prepare_cogitao.py --root /data/minjun_dev/toy-NEO/arc/cogitao/CompGen --out data/cogitao
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    files = sorted(args.root.glob("exp_setting_*/experiment_*/*.parquet"))
    names = sorted({name for f in files for suite in pq.read_table(f, columns=["transformation_suite"]).column(0).to_pylist() for name in suite})
    print(len(names), "transformations:", names)
    for f in files:
        table = pq.read_table(f).to_pydict()
        inputs, outputs = np.array(table["input"], dtype=np.uint8), np.array(table["output"], dtype=np.uint8)
        program = np.full((len(inputs), 3), -1, dtype=np.int8)
        for i, suite in enumerate(table["transformation_suite"]):
            program[i, : len(suite)] = [names.index(n) for n in suite]
        setting, experiment = f.parts[-3].split("_")[-1], f.parts[-2].split("_")[-1]
        np.savez(args.out / f"s{setting}e{experiment}_{f.stem}.npz", inputs=inputs, outputs=outputs, program=program, names=np.array(names))
        print(f"s{setting}e{experiment}_{f.stem}: {len(inputs)} rows, grids {inputs.shape[1:]} and {outputs.shape[1:]}, programs of {sorted(set((program >= 0).sum(1).tolist()))} steps", flush=True)


if __name__ == "__main__":
    main()
