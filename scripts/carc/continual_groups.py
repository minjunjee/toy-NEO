#!/usr/bin/env python3
"""Compositional-ARC met in phases by a model that cuts grids itself (DATASETS["carc_groups_phased"]): which groups of the
split's training episodes belong to each phase.

An episode has three groups of two pairs, each showing one transformation. A phase is a list of kinds; for phase k the script
writes `<name>_p<k>.npz` with `new`, the [episode, group] rows whose transformation is of the phase's kinds, and `replay`, the
first `--memory` groups of every transformation of the earlier phases (the same memory rule as scripts/carc/continual_files.py).
The true transformation is used only to order the stream, as a teacher orders a curriculum; the learner is never given it.

    python scripts/carc/continual_groups.py --episodes data/carc/carc1860_train_episodes.npz --name data/carc/contgroups1860 --phases translation,grow mirror rotation set_color
"""
from __future__ import annotations

import argparse

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--episodes", required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--phases", nargs="+", required=True, help="kinds of a phase joined by commas, or full transformation names joined by ';'; a phase of names each led by '~' holds every transformation but those")
    parser.add_argument("--memory", type=int, default=2000)
    parser.add_argument("--new-cap", type=int, default=0, help="keep at most this many groups of each new transformation of a phase, drawn at random (seed 0): how many examples a new kind is learned from")
    args = parser.parse_args()
    with np.load(args.episodes) as f:
        true, names = f["transformations"], [str(n) for n in f["names"]]
    kinds = np.array([n.split(":")[0] for n in names])
    rows = np.stack(np.meshgrid(np.arange(len(true)), np.arange(3), indexing="ij"), axis=-1).reshape(-1, 2)   # [episode, group], episode-major
    which = true.reshape(-1)                                                                                    # the transformation of each row
    seen: list[int] = []
    for k, phase in enumerate(args.phases, start=1):
        now = phase.split(";") if ";" in phase or ":" in phase else phase.split(",")    # full names hold commas: separate them with ';' 
        if any(n.startswith("~") for n in now):                     # every transformation except the named ones (each led by "~")
            out = {n[1:] for n in now}
            these = [h for h in range(len(names)) if names[h] not in out and kinds[h] not in out]
        else:                                                        # kinds, or full transformation names
            these = [h for h in range(len(names)) if kinds[h] in now or names[h] in now]
        new = rows[np.isin(which, these)]
        if args.new_cap:
            rng = np.random.default_rng(0)
            new = np.concatenate([r[rng.permutation(len(r))[: args.new_cap]] for h in these for r in [rows[which == h]] if len(r)])
        old = [rows[which == h][: args.memory] for h in range(len(names)) if h in seen]
        replay = np.concatenate(old) if old else np.zeros((0, 2), dtype=np.int64)
        np.savez(f"{args.name}_p{k}.npz", new=new.astype(np.int64), replay=replay.astype(np.int64))
        print(f"{args.name}_p{k}.npz: {len(new)} groups of {len(these)} transformations ({now}), memory {len(replay)} groups")
        seen += these


if __name__ == "__main__":
    main()
