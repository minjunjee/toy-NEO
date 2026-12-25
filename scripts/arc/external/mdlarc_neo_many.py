"""The files of one training of mdlarc_neo_many_run.sh. python mdlarc_neo_many.py <run folder> <folder of the finished run> <epochs> <seed> <views> <changes of the defaults as JSON, for a test, or ''>       standard library only

Task file and solutions are copied from the finished run, its specification and switches are read there and never typed again. What has to be different is changed here and printed; anything else that differs stops the
start. The solutions are only copied: the evaluation program reads them when it counts the score."""
import copy
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

read = lambda f: json.loads(Path(f).read_text())  # noqa: E731
lines = lambda f: [t for t in Path(f).read_text().split("\n") if t]  # noqa: E731


OUT = ("held_old.txt", "held_seeds.txt", "near_held_old.txt", "near_held_seeds.txt", "names_held_seed.txt")      # lists of the pool that never enter a training (its README.md); held_old.txt and held_seeds.txt must be there


POOL = {"cells.npy": "3e1d47acb9fb4919", "grid_start.npy": "0983bd7325da6d8f", "grid_shape.npy": "8758f8a05316a6e6", "pair_start.npy": "6b9bc4ac691cd1cc", "ids.npy": "e7baff67956863c0", "many.txt": "02ecdd310cbce286",
        "few.txt": "a66c82b62ae655b4", "held_old.txt": "bde70947846517f8", "held_seeds.txt": "da0739f29f0a12e4"}      # sha256, the first 16 places: the pool written on 26 December at 01:28 KST, on which every check was made. An earlier version stood there for five minutes


def others(pool):
    """the files of a pool that are not those of 26 December, 01:28"""
    def of(f):
        h = hashlib.sha256()
        with open(f, "rb") as s:
            while b := s.read(1 << 24): h.update(b)
        return h.hexdigest()[:16]
    return [n for n, h in POOL.items() if not (pool / n).exists() or of(pool / n) != h]


def differences(here, there):
    flat = lambda d, p="": {k: v for a, b in d.items() for k, v in (flat(b, f"{p}{a}.") if isinstance(b, dict) and b else {p + a: b}).items()}  # noqa: E731
    a, b = flat(here), flat(there)
    return {k: (b.get(k), a.get(k)) for k in sorted({*a, *b}) if a.get(k) != b.get(k)}


def main():
    work, like, epochs, seed, views, over = Path(sys.argv[1]), Path(sys.argv[2]), *map(int, sys.argv[3:6]), json.loads(sys.argv[6] or "{}")
    name, test = work.name, bool(os.environ.get("MDL_WORK"))
    given = {k: v for k, v in sorted(os.environ.items()) if k.startswith("MDLARC_NEO_")}
    new = {k: given[k] for k in given if k.startswith("MDLARC_NEO_MORE")}
    if {k: v for k, v in given.items() if k not in new} != read(like / f"specs/neo/{like.name}.environment.json"):
        sys.exit(f"the switches are not those of {like.name}")
    pool, asked = Path(given["MDLARC_NEO_MORE_FROM"]), lines(given["MDLARC_NEO_MORE_IDS"])
    many, few, held = set(lines(pool / "many.txt")), set(lines(pool / "few.txt")), {t for f in OUT if (pool / f).exists() for t in lines(pool / f)}
    if len(asked) != len(set(asked)) or not few < many or held & many or not all((pool / f).exists() for f in OUT[:2]):
        sys.exit(f"the lists of {pool} are wrong: {len(few - many)} of few.txt are not in many.txt, {len(held & many)} of the {len(held)} tasks kept out are in many.txt")
    if not test and (len(many) < 100000 or len(few) != 1000):
        sys.exit(f"{len(many)} tasks in many.txt and {len(few)} in few.txt; 100,000 or more and 1,000 are planned")
    if wrong := others(pool):
        if not test and "_x" not in name: sys.exit(f"the pool is not the one that was checked: {', '.join(wrong)} differ. A new pool needs _x<word> in the name and new checks")
        print(f"ANOTHER POOL than the one that was checked: {', '.join(wrong)} differ")
    else: print("pool: the one of 26 December, 01:28 KST, by its sha256")
    (work / "assets").mkdir(parents=True); (work / "specs/neo").mkdir(parents=True, exist_ok=True)
    for f in ("challenges.json", "solutions.json"):
        shutil.copy(like / "assets" / f, work / "assets" / f)
    known = read(work / "assets/challenges.json")
    if set(known) & many:
        sys.exit("a task of the pool has the name of an ordinary task")
    theirs = read(like / f"specs/neo/{like.name}.json"); spec = copy.deepcopy(theirs)
    spec.update(run_name=name.replace("_", "-") + f"-d384-e{epochs}", skip_data_build=True)      # the files are there already, copied from the finished run
    spec["defaults"].update(epochs=epochs, seed=seed, **over)
    spec["pretrain"]["epochs"] = epochs
    if views != 80:
        spec["eval_defaults"].update(max_augments=views, batch_size=32)
    allowed = {"run_name", "skip_data_build"} | ({"defaults.epochs", "pretrain.epochs"} if epochs != 330 else set()) | ({"defaults.seed"} if seed != 42 else set())
    changed = differences(spec, theirs)
    if not test and set(changed) - allowed:
        sys.exit(f"the specification differs from the finished run in more than it may: {sorted(set(changed) - allowed)}")
    (work / f"specs/neo/{name}.json").write_text(json.dumps(spec, indent=2))
    (work / f"specs/neo/{name}.environment.json").write_text(json.dumps(given, indent=1) + "\n")
    print("specification, theirs -> ours: " + "; ".join(f"{k} {a!r} -> {b!r}" for k, (a, b) in changed.items()))
    print("switches: those of the finished run, and " + " ".join(f"{k}={v}" for k, v in new.items()))
    pairs, step = sum(len(t["train"]) for t in known.values()), spec["defaults"]["gradient_accumulation_steps"]
    updates = pairs // spec["defaults"]["batch_size"] // step; more, times = int(given["MDLARC_NEO_MORE"]), int(given["MDLARC_NEO_MORE"]) * epochs / len(asked)
    print(f"an epoch: {updates * step} ordinary batches in {updates} updates, as in the finished run, and {more} further questions, {more / updates:.1f} an update, about {len(asked)} tasks ({len(many)} in many.txt, {len(few)} in few.txt, "
          f"{len(held)} tasks kept out of both); a task comes {times:.1f} times in {epochs} epochs")


if __name__ == "__main__":
    main()
