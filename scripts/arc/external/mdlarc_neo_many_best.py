"""The files of one training of mdlarc_neo_many_best_run.sh. python mdlarc_neo_many_best.py <run folder> <folder of the finished run> <epochs> <seed> <views> <changes of the defaults as JSON, for a test, or ''>       standard library only

As mdlarc_neo_many.py, whose checks of the pool it uses, for the best setting: the RE-ARC pairs are linked as in the finished run. Task files are those of the finished run, its specification and switches are read there and
never typed again. What has to be different is changed here and printed; anything else that differs stops the start. The solutions are only copied: the evaluation program reads them when it counts the score."""
import copy
import json
import os
import shutil
import sys
from pathlib import Path

sys.path.append("/home/minjun_dev/toy-NEO/scripts/arc/external")                 # where mdlarc_neo_many.py is when it does not stand beside this file
from mdlarc_neo_many import OUT, differences, lines, others, read  # noqa: E402


def main():
    work, like, epochs, seed, views, over = Path(sys.argv[1]), Path(sys.argv[2]), *map(int, sys.argv[3:6]), json.loads(sys.argv[6] or "{}")
    name, test = work.name, bool(os.environ.get("MDL_WORK"))
    given = {k: v for k, v in sorted(os.environ.items()) if k.startswith("MDLARC_NEO_")}
    new = {k: v for k, v in given.items() if k.startswith("MDLARC_NEO_MORE")}
    if {k: v for k, v in given.items() if k not in new} != read(like / f"specs/neo/{like.name}.environment.json"):
        sys.exit(f"the switches are not those of {like.name}")
    pool, asked = Path(given["MDLARC_NEO_MORE_FROM"]), lines(given["MDLARC_NEO_MORE_IDS"])
    held = {t for f in OUT if (pool / f).exists() for t in lines(pool / f)}
    if len(asked) != len(set(asked)) or held & set(asked) or not all((pool / f).exists() for f in OUT[:2]):
        sys.exit(f"the list of {pool} is wrong: {len(asked) - len(set(asked))} ids stand in it twice, {len(held & set(asked))} of the {len(held)} tasks kept out are in it")
    if wrong := others(pool):
        if not test and "_x" not in name: sys.exit(f"the pool is not the one that was checked: {', '.join(wrong)} differ. A new pool needs _x<word> in the name and new checks")
        print(f"ANOTHER POOL than the one that was checked: {', '.join(wrong)} differ")
    else: print("pool: the one of 26 December, 01:28 KST, by its sha256")
    (work / "assets").mkdir(parents=True); (work / "specs/neo").mkdir(parents=True, exist_ok=True)
    for f in ("challenges.json", "solutions.json"):
        shutil.copy(like / "assets" / f, work / "assets" / f)
    (work / "assets/rearc_challenges.json").symlink_to((like / "assets/rearc_challenges.json").resolve(strict=True))
    if set(read(work / "assets/challenges.json")) & set(asked):
        sys.exit("a task of the pool has the name of an ordinary task")
    theirs = read(like / f"specs/neo/{like.name}.json"); spec = copy.deepcopy(theirs)
    spec.update(run_name=name.replace("_", "-") + f"-d384-e{epochs}")
    spec["defaults"].update(epochs=epochs, seed=seed, **over)
    spec["pretrain"]["epochs"] = epochs
    if views != 80:
        spec["eval_defaults"].update(max_augments=views, batch_size=32)
    allowed = {"run_name"} | ({"defaults.epochs", "pretrain.epochs"} if epochs != 330 else set()) | ({"defaults.seed"} if seed != 42 else set())
    changed = differences(spec, theirs)
    if not test and set(changed) - allowed:
        sys.exit(f"the specification differs from the finished run in more than it may: {sorted(set(changed) - allowed)}")
    (work / f"specs/neo/{name}.json").write_text(json.dumps(spec, indent=2))
    (work / f"specs/neo/{name}.environment.json").write_text(json.dumps(given, indent=1) + "\n")
    print("specification, theirs -> ours: " + "; ".join(f"{k} {a!r} -> {b!r}" for k, (a, b) in changed.items()))
    print("switches: those of the finished run, and " + " ".join(f"{k}={v}" for k, v in new.items()))
    more = int(given["MDLARC_NEO_MORE"])
    print(f"an epoch: the batches, practised questions and updates of the finished run, and {more} further questions about {len(asked)} tasks ({len(held)} tasks kept out); a task comes {more * epochs / len(asked):.1f} times in {epochs} epochs")


if __name__ == "__main__":
    main()
