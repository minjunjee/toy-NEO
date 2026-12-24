#!/usr/bin/env python3
"""The criteria of docs/reports/2026-12-24-composable-codes-plan.md, read off the results. Written before any of the runs was started.

Of the run `beside`:
  question learned   families drawn as the stream is: right with pairs of the four other tasks at least half as often as with own pairs. If not, nothing below says anything about codes
  parts join         pairings never met: of the questions right with own pairs, the share that stays right with pairs of the four other tasks. At least 2/3 it works, at least 1/3 it works
                     in part. At least 80 questions right with own pairs. At most 10% stay right with the pairs of wrong tasks for one of the parts, on inputs that come from the program
                     of the other part: an input looks like its program, so it can name one of the two parts, and that part needs no code
      both parts     of the same questions, those that go wrong as soon as the pairs for either part are of wrong tasks. Below 1/3 the codes carried one part, the input told the other
      in training    the same share as `parts join` on families drawn as the stream is. As low there, what lacks is telling a part from two pairs, not joining
  codes name parts   tasks that share a part have the same code at one place at least a third of the time, tasks that share only the kind of value at most 10%. One pair often fits several
                     parts: a reader that knows them all names the part of two such tasks alike in about six cases of ten (joined_tasks_limits.py names), so half would ask for too much
  fixed codes        one program written of the most common codes of its two parts keeps at least 1/3 of the questions right with own pairs, and at most 10% when the codes of one part are
                     those of another, on inputs that come from the program of the other part
  codes are primitives   the last two together
  order matters      the codes turned round, and the codes after the first turned round, both cost at least a fifth of the questions right with own pairs. A program by the decision of
                     2026-12-23 only when the run without an order on the same data is worse as well
Between runs, from two seeds on:
  asking so matters  the share of `parts join` in the run `beside` less that in the run `own`: at least 20 points it does, at most 10 it does not. The run `own` never had pairs of
                     different tasks beside each other, so this may be practice with the question; whether the codes differ is told by the two measures that need no such question
  many tasks matter  the same less that in the run `again`, which has 760 rules with about three partners a part, on the families whose two parts are in its stream too
Score: ARC evaluation tasks answered by reading only, and after the sleep, from mdl_paired.py. A gain of less than 5 points by reading only is none, and one of 5 or more needs a second seed;
after the sleep `beside` must not be more than 4 points below `rearc`.

    python scripts/arc/mdl_joined_verdict.py --reports docs/reports/neo-on-arc --runs beside=joined_beside_s42 own=joined_own_s42 again=joined_again_s42 --out x.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

DRAWS = 10000
INPUTS_OF = 5                                                                  # in a row of "families": whose program's inputs the asked task has, "front" or "back"
NEVER, SIDES = "pairing never met", ("front", "back")


def answers(result: dict, group: str, *forms: str) -> tuple:
    """The family of every question, and for each form whether it is right."""
    got = [np.array(result["right"][group][form]) for form in forms]
    assert all((g[:, 0] == got[0][:, 0]).all() for g in got)
    return got[0][:, 0], *(g[:, 1].astype(bool) for g in got)


def by_family(family: np.ndarray, hit: np.ndarray, own: np.ndarray, use=None) -> tuple:
    """(questions right with own pairs that count as hits, questions right with own pairs) of every family; the families not in `use` are left out."""
    many = family.max() + 1
    use = np.ones(many, bool) if use is None else use
    return np.bincount(family, own & hit, many) * use, np.bincount(family, own, many) * use


def kept(result: dict, group: str, form: str, use=None) -> tuple:
    family, own, other = answers(result, group, "own", form)
    return by_family(family, other, own, use)


def share(counts: tuple, rng) -> list:
    """Percent, 95% interval over families, number of questions."""
    both, alone = counts
    if not alone.sum():
        return [None, None, None, 0]
    drawn = rng.integers(len(both), size=(DRAWS, len(both)))
    top, bottom = both[drawn].sum(1), alone[drawn].sum(1)
    low, high = np.percentile(top[bottom > 0] / bottom[bottom > 0], [2.5, 97.5])
    return [*(round(100 * float(v), 1) for v in (both.sum() / alone.sum(), low, high)), int(alone.sum())]


def apart(one: tuple, other: tuple, rng) -> list:
    """The first share less the second in points and its 95% interval, the same families drawn for both."""
    drawn = rng.integers(len(one[0]), size=(DRAWS, len(one[0])))
    part = lambda c, at: c[0][at].sum(-1) / np.maximum(c[1][at].sum(-1), 1)  # noqa: E731
    every = np.arange(len(one[0]))
    low, high = np.percentile(part(one, drawn) - part(other, drawn), [2.5, 97.5])
    return [round(100 * float(v), 1) for v in (part(one, every) - part(other, every), low, high)]


def with_wrong(result: dict, group: str, form: str, rng) -> dict:
    """What stays right with one part from elsewhere: on inputs of the other part's program, which cannot tell the missing part, and on inputs that can."""
    inputs_of = np.array([row[INPUTS_OF] for row in result["families"][group]])
    return {f"{side}, {told}": share(kept(result, group, f"{form}, wrong {side}", inputs_of == whose), rng)
            for side, other in zip(SIDES, SIDES[::-1]) for told, whose in (("not told by the input", other), ("the input may tell it", side))}


def clean(wrong: dict) -> bool:
    return all(v[0] is not None and v[0] <= 10 for k, v in wrong.items() if k.endswith("not told by the input"))


def of_codes(result: dict, rng) -> dict:
    """The two measures that need no pairs of other tasks beside each other."""
    names = {side: result["parts and places"][f"same {side}"] for side in SIDES}
    fixed, wrong = share(kept(result, "many sources", "fixed"), rng), with_wrong(result, "many sources", "fixed", rng)
    named = all(v is not None and v["same part"][0] is not None and v["same part"][0] >= 100 / 3 and v["nothing"][0] <= 10 for v in names.values())
    stands = bool(fixed[3] and fixed[0] >= 100 / 3 and clean(wrong))
    return {"codes name parts": {**names, "holds": named}, "fixed codes": {"stays right": fixed, "with wrong codes": wrong, "holds": stands}, "codes are primitives": {"holds": named and stands}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reports", type=Path, required=True)
    parser.add_argument("--runs", nargs="+", required=True, help="beside=<run> own=<run> again=<run>; the first alone is enough for what is said of it")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    runs = {pair.split("=")[0]: json.loads((args.reports / f"{pair.split('=')[1]}_last-joined.json").read_text()) for pair in args.runs}
    rng, main_run, out = np.random.default_rng(0), runs["beside"], {}
    asked = main_run["groups"]["as trained"]
    out["question learned"] = {"with four other tasks": asked["beside"], "own pairs": asked["own"], "holds": bool(asked["own"][0] and asked["beside"][0] >= asked["own"][0] / 2)}

    stays, wrong = share(kept(main_run, NEVER, "beside"), rng), with_wrong(main_run, NEVER, "beside", rng)
    family, own, beside, front, back = answers(main_run, NEVER, "own", "beside", "beside, wrong front", "beside, wrong back")
    both = share(by_family(family, beside & ~front & ~back, own), rng)
    out["parts join"] = {"stays right": stays, "both parts": both, "in training": share(kept(main_run, "as trained", "beside"), rng), "with wrong tasks": wrong,
                         "holds": "not to be judged" if stays[3] < 80 or not clean(wrong) else "yes" if stays[0] >= 200 / 3 else "in part" if stays[0] >= 100 / 3 else "no",
                         "carried by codes": None if both[0] is None else "both parts" if both[0] >= 100 / 3 else "one part"}
    out.update(of_codes(main_run, rng))
    lost = {form: None if not (s := share(kept(main_run, NEVER, form), rng))[3] else round(100 - s[0], 1) for form in ("own, other order", "own, first kept")}
    out["order matters"] = {"lost, %": lost, "holds": all(v is not None and v >= 20 for v in lost.values())}
    for other, name in (("own", "asking so matters"), ("again", "many tasks matter")):
        if other in runs:
            use = np.array([other != "again" or row[-2] > 0 and row[-1] > 0 for row in runs[other]["families"][NEVER]])
            two = [kept(runs[r], NEVER, "beside", use) for r in ("beside", other)]
            gap = apart(*two, rng)
            enough = two[0][1].sum() >= 80 and two[1][1].sum() >= 80
            out[name] = {"families": int(use.sum()), "beside": share(two[0], rng), other: share(two[1], rng), "points apart": gap,
                         "holds": "not to be judged" if not enough else "yes" if gap[0] >= 20 else "no" if gap[0] <= 10 else "undecided", f"codes of {other}": of_codes(runs[other], rng)}
    for name, told in out.items():
        print(name, json.dumps(told))
    if args.out:
        args.out.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
