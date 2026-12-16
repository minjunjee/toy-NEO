#!/usr/bin/env python3
"""Partner tasks for paired episodes (data/arc_paired.py): for each of the first `--tasks` tasks, the one among them whose re-ARC
program families overlap most (Jaccard of scripts/arc/primitive_labels.py), kept when the overlap is at least `--min`; and the
control, a random other task for the same tasks.

    python scripts/arc/make_partners.py --labels data/arc/primitive_labels_16.npz --tasks 100 --out data/arc/partners
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--tasks", type=int, default=100)
    parser.add_argument("--min", type=float, default=0.5)
    parser.add_argument("--out", type=str, required=True, help="prefix: writes <out>_teacher_16.npz and <out>_random_16.npz")
    args = parser.parse_args()
    labels = np.load(args.labels)["labels"][: args.tasks].astype(float)
    inter = labels @ labels.T
    jaccard = inter / np.maximum(labels.sum(1)[:, None] + labels.sum(1)[None] - inter, 1)
    np.fill_diagonal(jaccard, -1)
    teacher = np.where(jaccard.max(1) >= args.min, jaccard.argmax(1), -1)
    rng = np.random.default_rng(0)
    random = np.array([rng.choice([t for t in range(args.tasks) if t != a]) for a in range(args.tasks)])
    random = np.where(teacher >= 0, random, -1)
    np.savez(f"{args.out}_teacher_16.npz", partner=teacher)
    np.savez(f"{args.out}_random_16.npz", partner=random)
    print(f"{int((teacher >= 0).sum())} tasks with a partner")


if __name__ == "__main__":
    main()
