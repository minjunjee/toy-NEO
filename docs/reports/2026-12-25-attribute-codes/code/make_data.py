"""Training pairs and test pairs of one split and seed. All arms of that split and seed read the same files.

    python code/make_data.py --split acts --seed 0

data/<split>_s<seed>/  train_x.npy train_y.npy (512, 2048, 100)   fresh_x.npy fresh_y.npy (512, 11, 100): new pairs of the known rules
                       tests.npz: x, y (T, 148, 100): 20 pairs to draw examples from, as the world draws them, then 128 queries.
                       A query is kept only when no other of the 71 WHAT parts gives the same output on it, so a wrong value or a wrong act
                       cannot be right by luck. tests.json: the rules, their group and how the value is known, and the share of the
                       examples' queries that an answerer who knows all parts gets right from 3 pairs.
"""
from __future__ import annotations

import argparse
import json
import random
from multiprocessing import Pool

import numpy as np

import parts
from parts import world

POOL, QUERIES, DRAWS, SHOWN = 20, 128, 3, 3
WORKERS = 8


def told_apart(job):
    """One test rule -> x, y, objects of POOL plain pairs and QUERIES that every other WHAT part answers differently."""
    (where, what), seed, strict = job
    rnd = random.Random(f"{where}/{what}/{seed}")
    x, y, objs = [], [], np.full((POOL + QUERIES, world.MAX_OBJECTS, 2), -1, np.int16)
    tries = 0
    while len(x) < POOL + QUERIES:
        got = world.pair(where, what, rnd)
        tries += 1
        if got is None or tries > 40000:
            raise RuntimeError(f"rule {world.WHERE[where]} + {world.WHAT[what]} ran out of tries")
        gx, gy, objects, picked = got
        if strict and len(x) >= POOL and any(world.outcome(b, objects, picked) == gy for b in range(len(world.WHAT)) if b != what):
            continue
        objs[len(x), : len(objects)] = objects
        x.append(np.frombuffer(gx, np.uint8)); y.append(np.frombuffer(gy, np.uint8))
    return np.stack(x), np.stack(y), objs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", choices=("acts", "selections", "thin"), required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    out = parts.DATA / f"{args.split}_s{args.seed}"
    out.mkdir(parents=True, exist_ok=True)
    rules = parts.known(args.split, args.seed)
    for name, n in (("train", 2048), ("fresh", 11)):
        x, y = world.pairs(rules, n, f"{name}/{args.split}/{args.seed}", workers=WORKERS)
        np.save(out / f"{name}_x.npy", x); np.save(out / f"{name}_y.npy", y)
    tests = parts.test_rules(args.split, args.seed)
    with Pool(WORKERS) as pool:
        got = pool.map(told_apart, [(t["rule"], f"tests/{args.split}/{args.seed}", t["group"] != "select") for t in tests], chunksize=1)
    x, y, objs = (np.stack([g[i] for g in got]) for i in range(3))
    rng = np.random.default_rng(args.seed)
    support = np.stack([[rng.permutation(POOL)[:SHOWN] for _ in range(DRAWS)] for _ in tests])
    best = world.best_possible([t["rule"] for t in tests], objs, y, {SHOWN: support}, list(range(POOL, POOL + QUERIES)), workers=WORKERS)
    for t, b in zip(tests, best):
        t["where"], t["what"], t["best possible %"] = world.WHERE[t["rule"][0]], world.WHAT[t["rule"][1]], round(100 * b[SHOWN], 1)
    np.savez_compressed(out / "tests.npz", x=x, y=y, objects=objs, support=support)
    (out / "tests.json").write_text(json.dumps({"rules": rules, "held": parts.held(args.split, args.seed), "tests": tests}))
    groups = {g: round(float(np.mean([t["best possible %"] for t in tests if t["group"] == g])), 1) for g in ("held", "known", "select")}
    print(json.dumps({"split": args.split, "seed": args.seed, "rules": len(rules), "tests": len(tests), "best possible from 3 pairs %": groups}))


if __name__ == "__main__":
    main()
