#!/usr/bin/env python3
"""The criteria of docs/reports/2026-12-24-composable-codes-plan.md, read off the results. Written before any of the runs was started.

  question learned   the run `beside`, families drawn as the stream is: right with pairs of the four other tasks at least half as often as with own pairs. If not, nothing below says
                     anything about codes
  parts join         the run `beside`, pairings never met: of the questions right with own pairs, the share that stays right with pairs of the four other tasks. At least 2/3 it works,
                     at least 1/3 it works in part. At least 80 questions right with own pairs. At most 10% stay right with the pairs of wrong tasks for one of the parts, on inputs
                     that come from the program of the other part: an input looks like its program, so it can name one of the two parts, and that part needs no code
  codes name parts   tasks that share a part have the same code at one place at least half of the time, tasks that share only the kind of value at most 10%
  fixed codes        one program written of the most common codes of its two parts keeps at least 1/3 of the questions right with own pairs
  order matters      the codes read from the last to the first cost at least 10 points
  asking so matters  the share of `parts join` in the run `beside` less that in the run `own`: at least 20 points it does, at most 10 it does not
  new tasks matter   the same less that in the run `again`, on the families whose two parts are in the stream of `again` too
  score              ARC evaluation tasks answered by reading only, and after the sleep, from mdl_paired.py. A gain of less than 5 points by reading only is none, and one of 5 or more
                     needs a second seed; after the sleep `beside` must not be more than 4 points below `rearc`

    python scripts/arc/mdl_joined_verdict.py --reports docs/reports/neo-on-arc --runs beside=joined_beside_s42 own=joined_own_s42 again=joined_again_s42 --out x.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

DRAWS = 10000
INPUTS_OF = 5                                                                  # in a row of "families": whose program's inputs the asked task has, "front" or "back"


def kept(result: dict, group: str, form: str, families=None) -> tuple:
    """(questions right in both, questions right with own pairs) by family: how many of the latter stay right in this form."""
    own, other = (np.array(result["right"][group][f]) for f in ("own", form))
    assert (own[:, 0] == other[:, 0]).all()
    many = own[:, 0].max() + 1
    use = np.ones(many, bool) if families is None else families
    both, alone = np.bincount(own[:, 0], own[:, 1] * other[:, 1], many), np.bincount(own[:, 0], own[:, 1], many)
    return both * use, alone * use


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


def needed(points: float) -> str:
    return "needed" if points >= 20 else "not needed" if points <= 10 else "undecided"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reports", type=Path, required=True)
    parser.add_argument("--runs", nargs="+", required=True, help="beside=<run> own=<run> again=<run>; the first alone is enough for the first five")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    runs = {pair.split("=")[0]: json.loads((args.reports / f"{pair.split('=')[1]}_last-joined.json").read_text()) for pair in args.runs}
    rng, main_run, never = np.random.default_rng(0), runs["beside"], "pairing never met"
    groups, codes, out = main_run["groups"], main_run["parts and places"], {}
    asked = groups["as trained"]
    out["question learned"] = {"with four other tasks": asked["beside"], "own pairs": asked["own"], "holds": bool(asked["own"][0] and asked["beside"][0] >= asked["own"][0] / 2)}
    stays = share(kept(main_run, never, "beside"), rng)
    inputs_of = np.array([row[INPUTS_OF] for row in main_run["families"][never]])
    wrong = {side: share(kept(main_run, never, f"beside, wrong {side}", inputs_of == other), rng) for side, other in (("front", "back"), ("back", "front"))}
    clean = stays[3] >= 80 and all(v[0] is not None and v[0] <= 10 for v in wrong.values())
    out["parts join"] = {"stays right": stays, "with wrong tasks": wrong, "holds": "not to be judged" if not clean else "yes" if stays[0] >= 200 / 3 else "in part" if stays[0] >= 100 / 3 else "no"}
    out["codes name parts"] = {side: codes[f"same {side}"] for side in ("front", "back")}
    out["codes name parts"]["holds"] = all(v is not None and v["same part"][0] is not None and v["same part"][0] >= 50 and v["nothing"][0] <= 10 for v in out["codes name parts"].values())
    fixed = share(kept(main_run, "many sources", "fixed"), rng)
    out["fixed codes"] = {"stays right": fixed, "holds": bool(fixed[3] and fixed[0] >= 100 / 3)}
    turned = groups[never]["own"][0] - groups[never]["own, other order"][0]
    out["order matters"] = {"points lost": round(turned, 1), "holds": turned >= 10}
    for other, name in (("own", "asking so matters"), ("again", "new tasks matter")):
        if other in runs:
            rows = runs[other]["families"][never]
            use = np.array([row[-2] > 0 and row[-1] > 0 for row in rows]) if other == "again" else np.ones(len(rows), bool)
            two = [kept(runs[r], never, "beside", use) for r in ("beside", other)]
            gap = apart(*two, rng)
            out[name] = {"families": int(use.sum()), "beside": share(two[0], rng), other: share(two[1], rng), "points apart": gap, "holds": needed(gap[0]) if two[1][1].sum() >= 80 else "not to be judged"}
    for name, told in out.items():
        print(name, json.dumps(told))
    if args.out:
        args.out.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
