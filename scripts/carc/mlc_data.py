#!/usr/bin/env python3
"""Data for the published Compositional-ARC baseline (the MLC transformer of Mondorf et al., github.com/mainlp/C-ARC) trained on
the same kind of data as our model's single-rule and phased runs: pairs that show one transformation only.

Episodes come from the authors' generator (scripts/gen_data.py, --num_primitives 6): every episode has three rules, six pairs
each. Only grammars whose three kinds of transformation make a training combination of split 1860 are kept, so the baseline
never sees a test combination even as a grammar. An MLC episode is 4 pairs per rule as study examples and the other 2 as queries.

Written under --out, each in the authors' file layout (train_/val_/test_<name>.jsonl, the test file is split 1860's
systematicity test as released):
  joint       all three rules of an episode: 12 study examples, 6 queries.
  p1 .. p4    the rules whose kind belongs to phase k (translation and grow; mirror; rotation; colour change).
  r2 .. r4    phase k's episodes and as many drawn from the earlier phases' episodes: a memory, one to one.

    python scripts/carc/mlc_data.py --gen /data/minjun_dev/ext/mlc_data/gen --test /data/minjun_dev/toy-NEO/arc/carc/split_seed_1860/test_systematicity.jsonl.gz --out /data/minjun_dev/ext/mlc_data
"""
from __future__ import annotations

import argparse
import gzip
import json
import random
from pathlib import Path

TRAIN_KINDS = {tuple(sorted(t)) for t in (("grow", "mirror", "rotation"), ("grow", "mirror", "set_color"), ("grow", "rotation", "set_color"), ("grow", "set_color", "translation"),
                                         ("mirror", "rotation", "set_color"), ("mirror", "rotation", "translation"), ("mirror", "set_color", "translation"), ("rotation", "set_color", "translation"))}
PHASES = [("translation", "grow"), ("mirror",), ("rotation",), ("set_color",)]
SLOTS = ("shape_transformation", "color_transformation", "indicator_transformation")


def episode(e: dict, kinds) -> dict | None:
    study, queries = [], []
    for slot in SLOTS:
        if kinds is None or e["meta_data"][slot]["type"] in kinds:
            pairs = e["primitive_functions"][slot]
            study += pairs[:4]
            queries += pairs[4:6]
    return {"study_examples": study, "queries": queries} if study else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gen", type=Path, required=True)
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--val", type=int, default=2000)
    parser.add_argument("--test-episodes", type=int, default=3000)
    args = parser.parse_args()
    rng = random.Random(0)
    raw = []
    for path in sorted(args.gen.glob("p*/all_episodes.jsonl")):
        with open(path) as f:
            raw += [json.loads(line) for line in f]
    kept = [e for e in raw if tuple(sorted(e["meta_data"][s]["type"] for s in SLOTS)) in TRAIN_KINDS]
    rng.shuffle(kept)
    print(f"{len(raw)} generated episodes, {len(kept)} with a training combination of kinds")
    val, train = kept[: args.val], kept[args.val:]
    with gzip.open(args.test, "rt") as f:
        test = [json.loads(line) for line, _ in zip(f, range(args.test_episodes))]
    test = [{"study_examples": e["study_examples"], "queries": e["queries"]} for e in test]

    def write(name: str, rows_train: list, rows_val: list) -> None:
        d = args.out / name
        d.mkdir(parents=True, exist_ok=True)
        for mode, rows in (("train", rows_train), ("val", rows_val), ("test", test)):
            with open(d / f"{mode}_{name}.jsonl", "w") as f:
                for r in rows:
                    f.write(json.dumps(r) + "\n")
        print(f"{name}: train {len(rows_train)}, val {len(rows_val)}, test {len(test)} episodes")

    write("joint", [episode(e, None) for e in train], [episode(e, None) for e in val])
    phases = []
    for k, kinds in enumerate(PHASES, 1):
        rows = [r for r in (episode(e, kinds) for e in train) if r]
        rows_val = [r for r in (episode(e, kinds) for e in val) if r]
        phases.append((rows, rows_val))
        write(f"p{k}", rows, rows_val)
        if k > 1:
            earlier = [r for p in phases[:-1] for r in p[0]]
            earlier_val = [r for p in phases[:-1] for r in p[1]]
            memory = [earlier[rng.randrange(len(earlier))] for _ in range(len(rows))]
            write(f"r{k}", rows + memory, rows_val + earlier_val[: len(rows_val)])


if __name__ == "__main__":
    main()
