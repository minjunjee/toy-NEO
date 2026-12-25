"""The analyst's names: which act and which value each part of the world stands for, and what is held out.

Nothing here reaches a model, except in the arms that say so: C and E are given `partners`, that is WHICH known rules share a value or an
act, never a name. The names serve to choose the held out pairs, to tell the partners and to score.

A value that only one act takes has no name (None): the knight moves, the flips, erase and fill are acts without an attribute.
A turn is named by where the top of the object ends: right, down, left for 90, 180, 270. That is a convention of the analyst, so
"turn" is reported apart.
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "rules"))
import world  # noqa: E402

DATA = HERE.parent / "data"
DIRS = {(-1, 0): "up", (1, 0): "down", (0, -1): "left", (0, 1): "right", (-1, -1): "up left", (-1, 1): "up right", (1, -1): "down left", (1, 1): "down right"}
SIDES = {"top": "up", "bottom": "down"}
ACTS_WITH_COLOUR = ("paint", "border")


def what_parts(name: str) -> tuple[str, str | None]:
    """(act, value) of a WHAT part."""
    kind, *rest = name.split("_")
    if kind == "recolour":
        return "paint", f"colour {rest[0]}"
    if kind == "outline":
        return "border", f"colour {rest[0]}"
    if kind == "move":
        dr, dc = int(rest[0]), int(rest[1])
        n = max(abs(dr), abs(dc))
        if dr == 0 or dc == 0 or abs(dr) == abs(dc):
            return f"move {n}", DIRS[((dr > 0) - (dr < 0), (dc > 0) - (dc < 0))]
        return name, None
    if kind in ("slide", "extend", "copy", "keep"):
        return kind, SIDES.get(rest[0], rest[0])
    if kind in ("rot90", "rot180", "rot270"):
        return "turn", {"rot90": "right", "rot180": "down", "rot270": "left"}[kind]
    return name, None


def where_parts(name: str) -> tuple[str, str | None]:
    """(selecting act, value) of a WHERE part."""
    if name.startswith("colour_"):
        return "of colour", f"colour {name[7:]}"
    if name in ("topmost", "bottommost", "leftmost", "rightmost"):
        return "outermost", {"topmost": "up", "bottommost": "down", "leftmost": "left", "rightmost": "right"}[name]
    return name, None


WHAT_PARTS = [what_parts(n) for n in world.WHAT]
WHERE_PARTS = [where_parts(n) for n in world.WHERE]
OLD_WHAT, OLD_WHERE = list(world.NEW_WHAT), list(world.NEW_WHERE)
FREE_COLOURS = (1, 2, 3, 6, 8, 9)                                        # 4, 5 and 7 have a role in the old holdout
# Known rules that show a held out part under another name: a 2-cell object is a line, and a line turned by 90 or transposed is a line turned
# by 270. All pairs of the first two and three quarters of the pairs of the last two are that (measured on 96 pairs of all 1,260 rules).
SAME_THING = {("cells_2", "rot90"), ("cells_2", "transpose"), ("smallest", "rot90"), ("smallest", "transpose")}
THIN = {0: ("move_0_-1", "slide_down"), 1: ("extend_left", "move_3_0"), 2: ("copy_left", "keep_bottom")}   # the only act that knows left, and down
DOWN = {0: ["move_1_0", "slide_down", "keep_bottom"], 1: ["move_2_0", "slide_down", "copy_down"], 2: ["move_3_0", "copy_down", "keep_bottom"]}


def held(kind: str, seed: int) -> dict:
    """{"what": [...], "where": [...]}: the parts no training rule has. The old holdout (11 and 4 parts) is always in it."""
    c, s = FREE_COLOURS, seed % 3
    if kind == "acts":                                                   # values known from another act and never from a selection
        a, b = c[2 * s], c[2 * s + 1]
        return {"what": OLD_WHAT + [f"recolour_{a}", f"outline_{b}"] + DOWN[s], "where": OLD_WHERE + [f"colour_{a}", f"colour_{b}"]}
    if kind == "selections":                                             # values known from a selection and never from an act
        a, b = c[(2 * s + 2) % 6], c[(2 * s + 3) % 6]
        up = ["move_-1_0", "move_-2_0", "move_-3_0", "slide_up", "extend_up", "keep_top"]
        return {"what": OLD_WHAT + [f"{k}_{x}" for x in (a, b) for k in ("recolour", "outline")] + up, "where": OLD_WHERE}
    if kind == "thin":                                                   # as "acts", but left and down are known from one act each
        a, b = c[2 * s], c[2 * s + 1]
        sides = ["move_0_-1", "move_0_-2", "move_0_-3", "slide_left", "extend_left", "copy_left", "keep_left", "rot180", "rot270"]
        sides += ["move_1_0", "move_2_0", "move_3_0", "slide_down", "extend_down", "copy_down", "keep_bottom"]
        more = [n for n in sides if n not in THIN[s] and n not in OLD_WHAT]
        return {"what": OLD_WHAT + [f"recolour_{a}", f"outline_{b}"] + more, "where": OLD_WHERE + [f"colour_{a}", f"colour_{b}"]}
    raise ValueError(kind)


def info() -> dict:
    return json.loads((DATA / "rules.json").read_text())


def known(kind: str, seed: int, count: int = 512) -> list[tuple[int, int]]:
    """The first `count` rules of the old report's own order for this seed, the held out parts skipped."""
    out, i = held(kind, seed), info()
    what, where = {world.WHAT.index(n) for n in out["what"]}, {world.WHERE.index(n) for n in out["where"]}
    order = [r for r in world.known(i, len(i["pool"]), seed) if r[0] not in where and r[1] not in what and (world.WHERE[r[0]], world.WHAT[r[1]]) not in SAME_THING]
    if len(order) < count:
        raise ValueError(f"only {len(order)} rules")
    return order[:count]


def status(act: str, value: str, rules) -> str:
    """How the training rules know a value that this act never met there."""
    acts = {WHAT_PARTS[b][0] for _, b in rules if WHAT_PARTS[b][1] == value}
    selected = any(WHERE_PARTS[a][1] == value for a, _ in rules)
    if act in acts:
        return "met"
    return {(True, True): "acts and selection", (True, False): "acts only", (False, True): "selection only", (False, False): "nowhere"}[(bool(acts), selected)]


def valid() -> set[tuple[int, int]]:
    dropped = set(info()["dropped"])
    return {(a, b) for a in range(len(world.WHERE)) for b in range(len(world.WHAT)) if f"{world.WHERE[a]} + {world.WHAT[b]}" not in dropped}


def test_rules(kind: str, seed: int, each: int = 4) -> list[dict]:
    """Test rules, none of them a training rule.
      held    each held out part that has an act and a value, with `each` known WHERE parts
      known   known pairs of act and value with a known WHERE part they never met in training: what the codes give when nothing is new
      select  for arm E, the other way round: held out selections by colour or side, with `each` known WHAT parts"""
    rules, out, rnd = known(kind, seed), held(kind, seed), random.Random(f"attribute tests/{kind}/{seed}")
    have, ok, wheres, whats = set(rules), valid(), sorted({a for a, _ in rules}), sorted({b for _, b in rules})
    tests = []
    for name in out["what"]:
        b = world.WHAT.index(name)
        act, value = WHAT_PARTS[b]
        if value is None:
            continue
        for a in rnd.sample([a for a in wheres if (a, b) in ok], each):
            tests.append({"group": "held", "rule": (a, b), "old": name in OLD_WHAT, "status": status(act, value, rules)})
    for b in whats:
        free = [a for a in wheres if (a, b) in ok and (a, b) not in have]
        if WHAT_PARTS[b][1] is not None and free:
            tests.append({"group": "known", "rule": (rnd.choice(free), b), "old": False, "status": "met"})
    for name in out["where"]:
        a = world.WHERE.index(name)
        if WHERE_PARTS[a][1] is not None:
            for b in rnd.sample([b for b in whats if (a, b) in ok], each):
                tests.append({"group": "select", "rule": (a, b), "old": name in OLD_WHERE, "status": "selection held out"})
    return tests


def partners(rules, where_too: bool) -> tuple[list[list[int]], list[list[int]], list[list[int]]]:
    """What arms C and E are told. Uses 0..R-1 are the WHAT halves of the rules, uses R..2R-1 their WHERE halves (E only).
      same value   for every use, the uses with the same value and another act
      same act     for every WHAT half, the WHAT halves with the same act and another value
      same select  for every WHERE half, the WHERE halves with the same selecting act and another value (E only)"""
    n = len(rules)
    what = [WHAT_PARTS[b] for _, b in rules]
    where = [WHERE_PARTS[a] for a, _ in rules]
    uses = what + (where if where_too else [])
    value = [[j for j, v in enumerate(uses) if u[1] is not None and v[1] == u[1] and v[0] != u[0]] for u in uses]
    act = [[j for j, v in enumerate(what) if u[1] is not None and v[0] == u[0] and v[1] != u[1]] for u in what]
    select = [[j for j, v in enumerate(where) if u[1] is not None and v[0] == u[0] and v[1] != u[1]] for u in where] if where_too else [[] for _ in range(n)]
    return value, act, select


def groups(rules) -> dict[tuple[str, str], list[int]]:
    """(act, value) -> the rules that have it. Follows from the partner lists alone: rules with the same two lists are one group."""
    out = {}
    for i, (_, b) in enumerate(rules):
        if WHAT_PARTS[b][1] is not None:
            out.setdefault(WHAT_PARTS[b], []).append(i)
    return out


def sums(rules) -> dict[tuple[str, str], list[tuple]]:
    """What arm A_told is told, the same as C, for whole codes. (act a, value v) -> all ((a, u), (b, v), (b, u)) that known rules have, so that
    code(a, u) + code(b, v) - code(b, u) stands for code(a, v). Also for an (a, v) that no known rule has."""
    have = groups(rules)
    acts, values = sorted({a for a, _ in have}), sorted({v for _, v in have})
    out = {}
    for a in acts:
        for v in values:
            got = [((a, u), (b, v), (b, u)) for b in acts for u in values if b != a and u != v and (a, u) in have and (b, v) in have and (b, u) in have]
            if got:
                out[a, v] = got
    return out
