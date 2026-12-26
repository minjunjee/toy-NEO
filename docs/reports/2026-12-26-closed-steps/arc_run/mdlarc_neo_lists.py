"""The files of one training of mdlarc_neo_lists_run.sh. python mdlarc_neo_lists.py <run folder> <folder of the finished run MANY> <epochs> <views> <most cells of a pool picture> <changes of the defaults as JSON, for a test, or ''>

Task file and solutions are copied from the finished run, its specification and switches are read there and never typed again. What has to be different is changed here and printed; anything else that differs stops the
start. The solutions are only copied: the evaluation program reads them when it counts the score. The pool is checked by mdlarc_neo_many.py, the tasks chosen from it for the two steps by the sums below."""
import copy
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
from mdlarc_neo_many import differences, lines, others, read

INDEX = {196: "fe37bdf112ef4983"}                          # the tasks of the two steps, by the largest picture of a pool task (list_tasks.Index.fingerprint), as they were in the tests
OURS = ("MDLARC_NEO_LISTS", "MDLARC_NEO_LISTS_START", "MDLARC_NEO_LISTS_PASTE", "MDLARC_NEO_LISTS_HALF", "MDLARC_NEO_LISTS_WEIGHT", "MDLARC_NEO_LISTS_CUT")
KEPT = [220]                                        # checkpoints to look at, beside every fiftieth epoch and the last


def fingerprint(file):
    with np.load(file) as f:
        h = hashlib.sha256("\n".join(f["ids"].tolist()).encode())
        for k in ("pair_start", "shape", "x", "y", "marks"):
            h.update(np.ascontiguousarray(f[k]).tobytes())
        return h.hexdigest()[:16], f["ids"].tolist(), f["arc"]


def main():
    work, like, epochs, views, cells, over = Path(sys.argv[1]), Path(sys.argv[2]), *map(int, sys.argv[3:6]), json.loads(sys.argv[6] or "{}")
    name, test = work.name, bool(os.environ.get("MDL_WORK"))
    given, theirs = {k: v for k, v in sorted(os.environ.items()) if k.startswith("MDLARC_NEO_")}, read(like / f"specs/neo/{like.name}.environment.json")
    moved = {"MDLARC_NEO_MORE_FROM": str(work / "pool"), "MDLARC_NEO_MORE_IDS": str(work / "pool/many.txt")}
    if set(given) - set(theirs) != set(OURS) or {k: v for k, v in given.items() if k not in OURS} != {**theirs, **moved}:
        sys.exit(f"the switches are not those of {like.name} and the six of the two steps")
    pool = work / "pool"
    if wrong := others(pool):
        if not test and "_x" not in name: sys.exit(f"the pool is not the one that was checked: {', '.join(wrong)} differ. A new pool needs _x<word> in the name and new checks")
        print(f"ANOTHER POOL than the one that was checked: {', '.join(wrong)} differ")
    else: print("pool: the one of 26 December, 01:28 KST, by its sha256")
    index, ids, arc = fingerprint(pool / "lists.npz")
    if INDEX.get(cells) != index:
        if not test and "_x" not in name: sys.exit(f"the tasks chosen for the two steps are not the ones of the tests: {index}, not {INDEX.get(cells)}")
        print(f"OTHER TASKS for the two steps than those of the tests: {index}, not {INDEX.get(cells)}")
    else: print(f"tasks for the two steps: those of the tests, {index}")
    shutil.copytree(like / "assets", work / "assets", ignore=lambda d, names: [n for n in names if n not in ("challenges.json", "solutions.json")])
    known, many = read(work / "assets/challenges.json"), set(lines(pool / "many.txt"))
    if [t for t, a in zip(ids, arc) if (t not in many if a == 0 else "test" in known.get(t, {"test": 1}))]:
        sys.exit("a task of the two steps is neither in many.txt nor an ordinary task without an open question")
    before = read(like / f"specs/neo/{like.name}.json"); spec = copy.deepcopy(before)
    spec["run_name"] = name.replace("_", "-") + f"-d384-e{epochs}"
    spec["defaults"].update(epochs=epochs, **over)
    spec["pretrain"].update(epochs=epochs, checkpoint_epochs=[e for e in KEPT if e < epochs])
    if views != 80:
        spec["eval_defaults"].update(max_augments=views, batch_size=32)
    changed = differences(spec, before)
    if not test and set(changed) - {"run_name", "pretrain.checkpoint_epochs"}:
        sys.exit(f"the specification differs from the finished run in more than it may: {sorted(changed)}")
    (work / "specs/neo").mkdir(parents=True, exist_ok=True)
    (work / f"specs/neo/{name}.json").write_text(json.dumps(spec, indent=2))
    (work / f"specs/neo/{name}.environment.json").write_text(json.dumps(given, indent=1) + "\n")
    print("specification, theirs -> ours: " + "; ".join(f"{k} {a!r} -> {b!r}" for k, (a, b) in changed.items()))
    print(f"switches: those of {like.name} with its pool copied, and " + " ".join(f"{k}={given[k]}" for k in OURS))


if __name__ == "__main__":
    main()
