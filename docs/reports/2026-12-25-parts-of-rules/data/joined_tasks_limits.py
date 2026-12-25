#!/usr/bin/env python3
"""What the joined tasks of scripts/arc/joined_tasks.py allow, counted without a model.

  partners   how many pairings of the library give a usable task, with how many others a part joins, and how often a pairing and a part come in the stream. Estimated from so many drawn
             pairings a kind
  reader     the most that the test of pairings never met can give. A reader that knows every part of the library answers the asked task, once from four pairs of its own and once from one
             pair of each of the four other tasks. It tries every front with every back, it is told which two pairs share the front and which two the back, and it answers what most of
             the programs that fit give
  names      the most that `same front` and `same back` of scripts/arc/mdl_joined.py can give. Such a reader names a part from ONE pair of each of two tasks that share it, each time the
             part that most of the programs of the stream that give the pair have. How often are the two names the same? Often one pair fits several fronts and backs

    python scripts/arc/joined_tasks_limits.py partners --data <dir of joined_tasks.py> --procs 32 --drawn 100
    python scripts/arc/joined_tasks_limits.py reader   --data <dir of joined_tasks.py> --procs 32 --drawn 60
    python scripts/arc/joined_tasks_limits.py names    --data <dir of joined_tasks.py> --procs 32 --drawn 400
"""
from __future__ import annotations

import argparse
import collections
import json
import multiprocessing
import random
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import joined_tasks as j  # noqa: E402

SECONDS = 0.1                                                                  # for one part on one grid
FAMILIES: list = []                                                            # (notes, tasks) of the test; the processes are forked and read it


def usable(job: tuple) -> tuple:
    """Does a drawn pairing of this kind give a usable task? None when both parts are of one program."""
    kind, number = job
    rng, library = random.Random(f"{kind} {number}"), j.MAKER.library
    b, a = (rng.choice(library[side][kind][rng.choice(sorted(library[side][kind]))]) for side in j.SIDES)
    return kind, None if a["task"] == b["task"] else j.MAKER.new_task(b, a, rng) is not None


def partners(pool, drawn: int) -> dict:
    got, many = collections.defaultdict(list), {kind: [len(j.MAKER.library[side][kind]) for side in j.SIDES] for kind in j.KINDS}
    for kind, ok in pool.imap_unordered(usable, [(kind, n) for kind in j.KINDS for n in range(drawn)]):
        got[kind] += [] if ok is None else [ok]
    pairings = {kind: fronts * backs * 0.9 * statistics.mean(got[kind]) for kind, (fronts, backs) in many.items()}          # one pairing in ten is kept back for the test
    parts, whole, tasks = sum(map(sum, many.values())), sum(pairings.values()), j.EPOCHS * j.FAMILIES * len(j.ROLES)
    with_back = tasks - j.EPOCHS * j.FAMILIES * j.DRAWN                         # the other tasks show the value of their front, drawn
    return {"usable pairings by kind": {k: round(v) for k, v in pairings.items()}, "usable pairings": round(whole), "partners of a part": round(2 * whole / parts, 1),
            "tasks of a pairing": round(with_back / whole, 1), "tasks of a part": round((tasks + with_back) / parts)}


def fitting(pair: tuple, parts: dict, drawn: bool, among=None) -> set:
    """The programs (front, back) of the library that give this pair, a back that draws the value among them; `among` are the only ones tried."""
    (x, y), out, known = pair, set(), {}
    for front, (kind, f) in parts["front"].items():
        if among is not None and all(front != one for one, _ in among):
            continue
        value = j.run(f, x, seconds=SECONDS)
        if value is None:
            continue
        if (kind, value) not in known:
            known[kind, value] = [back for back, (k, g) in parts["back"].items() if k == kind and j.run(g, x, value, seconds=SECONDS) == y]
            if drawn and j.run(j.picture, kind, x, value, seconds=SECONDS) == y:
                known[kind, value].append("drawn")
        out |= {(front, back) for back in known[kind, value]}
    return out if among is None else out & among


def answer(x: tuple, programs: set, parts: dict):
    given: collections.Counter = collections.Counter()
    for front, back in programs:
        value = j.run(parts["front"][front][1], x, seconds=SECONDS)
        given[None if value is None else j.run(parts["back"][back][1], x, value, seconds=SECONDS)] += 1
    given.pop(None, None)
    return given.most_common(1)[0][0] if given else None


def everything() -> dict:
    """Every part of the library: side -> name -> (kind of the value handed over, the part)."""
    maker = j.MAKER
    given = {"front": lambda c: maker.language.part(c["task"], c["value"]), "back": lambda c: maker.language.part(c["task"], "RETURN", (c["value"],))}
    return {side: {name: (kind, given[side](own[0])) for kind, by in maker.library[side].items() for name, own in by.items()} for side in j.SIDES}


def read(job: tuple) -> tuple:
    """Is the question right from four own pairs, and from one pair of each of the four other tasks?"""
    number, question = job
    rng, (_, tasks), parts = random.Random(f"{number} {question}"), FAMILIES[number], everything()
    (x, y), *own = rng.sample(tasks[0], 5)
    left = None
    for pair in own:
        left = fitting(pair, parts, False, left)
    one, two, three, four = (fitting(rng.choice(task), parts, True) for task in tasks[1:5])
    fronts, backs = {f for f, _ in one} & {f for f, _ in two}, {b for _, b in three} & {b for _, b in four} - {"drawn"}
    joined = {(f, b) for f in fronts for b in backs if parts["front"][f][0] == parts["back"][b][0]}
    return answer(x, left, parts) == y, answer(x, set(rng.sample(sorted(joined), min(400, len(joined)))), parts) == y


def likeliest(programs: set, side: str, parts: dict):
    """The part on this side that most of these programs have, each weighted by how often the stream draws it: a back, then a front of its kind, and one task in ten shows the value."""
    many = {s: collections.Counter(kind for kind, _ in parts[s].values()) for s in j.SIDES}
    weight: collections.Counter = collections.Counter()
    for front, back in programs:
        kind = parts["front"][front][0]
        weight[front if side == "front" else back] += (0.1 * many["back"][kind] if back == "drawn" else 0.9) / many["front"][kind]
    return max(sorted(weight), key=weight.get)


def named(job: tuple) -> tuple:
    """Do two tasks that share the part on this side give it the same name, each read from one pair? None when there are no two whose inputs come from different programs."""
    number, side = job
    rng, (notes, tasks) = random.Random(f"{number} {side}"), FAMILIES[number]
    those = (0, 1, 2) if side == "front" else (0, 3, 4)
    two = [(a, b) for a in those for b in those if a < b and notes[a]["inputs of"] != notes[b]["inputs of"]]
    if not two:
        return side, None
    parts = everything()
    return side, len({likeliest(fitting(rng.choice(tasks[t]), parts, True), side, parts) for t in rng.choice(two)}) == 1


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=("partners", "reader", "names"))
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--re-arc", type=Path, default=j.RE_ARC)
    parser.add_argument("--procs", type=int, default=16)
    parser.add_argument("--drawn", type=int, default=100, help="pairings a kind, or questions, or comparisons")
    args = parser.parse_args()
    j.start(args.data, args.re_arc, None)
    for group in {"partners": (), "reader": ("pairing_never_met",), "names": ("pairing_never_met", "as_trained")}[args.step]:
        FAMILIES.extend(j.families_of(sorted((args.data / "test").glob(f"{group}_*[0-9].npz"))))
    with multiprocessing.Pool(args.procs, j.start, (args.data, args.re_arc, None)) as pool:
        if args.step == "partners":
            told = partners(pool, args.drawn)
        elif args.step == "names":
            jobs = [(n, side) for n in range(len(FAMILIES)) for side in j.SIDES]
            got = [(side, same) for side, same in pool.imap_unordered(named, random.Random(0).sample(jobs, min(args.drawn, len(jobs)))) if same is not None]
            told = {"comparisons": len(got), "one name, %": {k: round(100 * statistics.mean(same for side, same in got if k in (side, "both")), 1) for k in (*j.SIDES, "both")}}
        else:
            right = list(pool.imap_unordered(read, [(n % len(FAMILIES), n // len(FAMILIES)) for n in range(args.drawn)]))
            own, both = sum(o for o, _ in right), sum(o and s for o, s in right)
            told = {"questions": len(right), "families": min(len(FAMILIES), args.drawn), "right from own pairs, %": round(100 * own / len(right), 1),
                    "right from one pair of each of four other tasks, %": round(100 * sum(s for _, s in right) / len(right), 1), "of those right from own pairs, %": round(100 * both / max(1, own), 1)}
    print(json.dumps(told, indent=1))


if __name__ == "__main__":
    main()
