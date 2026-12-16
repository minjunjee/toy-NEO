#!/usr/bin/env python3
"""The ARC-AGI-2 public training tasks that are not ARC-AGI-1 tasks, as an ARC task file.

ARC-AGI-2's training set holds 1000 tasks: 376 are the ARC-AGI-1 evaluation tasks and 391 the ARC-AGI-1 training tasks,
matched by name. The other 233 are new. They are written in the same layout as arc_evaluation_<size>.npz
(scripts/arc/prepare_arc.py), so they can be slept on (scripts/arc/sleep_data.py) without touching any ARC-AGI-1
evaluation task, and their own test pairs can be answered after the sleep.

    python scripts/arc/prepare_arc2_new.py --arc2 data/external/ARC-AGI-2/data --arc1 /data/minjun_dev/toy-NEO/arc/ARC-AGI/data --out data/arc/arc2new_30.npz
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare_arc import task_file  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--arc2", type=Path, required=True)
    parser.add_argument("--arc1", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--size", type=int, default=30)
    args = parser.parse_args()
    old = {p.stem for split in ("training", "evaluation") for p in (args.arc1 / split).glob("*.json")}
    tasks = {p.stem: json.loads(p.read_text()) for p in sorted((args.arc2 / "training").glob("*.json")) if p.stem not in old}
    out = task_file(tasks, args.size)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **out)
    print(f"{args.out}: {len(out['names'])} of {len(tasks)} new tasks, {len(out['demo_inputs'])} demonstration pairs, {len(out['test_inputs'])} tests")


if __name__ == "__main__":
    main()
