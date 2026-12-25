#!/usr/bin/env python3
"""Which pieces of known solutions are worth practising one by one, and which pairs of them did no known solution join? The pieces are the practice, the pairs are the exam.

shared_pieces.py --list writes the pieces that stand in the published solutions of two or more of the 400 ARC-AGI-1 TRAINING tasks. As a count that list is right, but much of it is no material for practice: many pieces
draw the same, some are practised already, some give an answer that no example can tell. This script starts from that list and keeps CHOICES, picture -> cells, and ACTS, picture and chosen cells -> grid.

    small pictures   one a training task, picked at random among the inputs and outputs of its demonstrations that have 9 to 150 cells and two colours or more
    drawn            every choice is run on every small picture, every act on the picture and up to three different sets of cells that listed choices give there. An act gets what the server's questions show: the cells in
                     the colours of the picture, read back by shared_pieces.read_back. The colours that a piece names are renamed to common ones, so that pieces that differ in a colour alone draw the same. A choice from
                     an earlier grid that does not look at the picture itself is run as a choice from the picture
    settled          the answer stays the same when every set is walked in WALKS other orders. "The largest" is not settled where two things are equally large, nor "their colour" where they have several: no example could
                     tell which one is meant
    joined           pieces of either book that draw the same on 95% of the pictures where one of them says something are one piece. It stands in the tasks of all of them, twins counted once
    left out         by the first of these that holds: works in the server's form in fewer than four tasks; practised already, one of the 27 kinds of operation of bank_practice.py paints the same cells (choices alone, an
                     operation is not told what is chosen); settled on under 30% of the pictures; told by the size of the picture alone; an act that gives the same whatever is chosen; the same as a piece that is kept;
                     dropped by eye (BY_EYE). The same: on 95% of the pictures where both are settled
    exam             pairs, a choice and then an act, that never stand one after the other in a solution of either book (the act takes what the choice gives, or what is drawn the same on the pictures of that task), nor in
                     other words (SEEN), are not the whole rule of a training task (whole_rules), are a rule (NO_RULE), show both halves on 40 small pictures or more, are not done by one operation of the whole bank on 90%
                     of their pictures, and do not give the same as a pair that a training task has or as another pair of the exam: on 90% of the pictures where one of them is settled, or on 95% of those where both are
    both halves show on a picture where the answer is settled and would be another one with everything chosen, all but the commonest colour or the commonest colour, or with another of the acts, a colour that these name being
                     COLOURS[0]. Told the right colour, painting gives on one picture what general 14 and general 5 give, so the demonstrations of such a question have to differ in it

Only training tasks are read. --bank: the folder src of the practice code, with bank.py, bank_practice.py, kinds.py and ops.py (scripts/arc/external/mdlarc_neo_bank.patch). About five minutes on one processor.

    python scripts/arc/shared_pieces_practice.py --re-arc <dir> --arc-dsl <dir> --data <ARC-AGI/data/training> --bank <src> --out docs/reports/neo-on-arc/shared-pieces-practice.json
"""
from __future__ import annotations

import argparse
import ast
import collections
import copy
import functools
import itertools
import json
import random
import re
import signal
import sys
import types
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import joined_tasks as J                                                       # noqa: E402
import shared_pieces as S                                                      # noqa: E402

LIST = Path(__file__).resolve().parents[2] / "docs/reports/neo-on-arc/shared-pieces-list.json"
COLOURS = (5, 6, 7, 8, 9, 4, 3)                                                # what the colours that a piece names become, in the order in which it names them
DIRECTIONS = ("UP", "DOWN", "LEFT", "RIGHT", "UNITY", "NEG_UNITY", "UP_RIGHT", "DOWN_LEFT")    # one step, as both books write it
WALKS = 4                                                                      # other orders in which a set is walked, to tell whether an answer is settled
NEAR = {"e179c5f4": "a3df8b1e", "e76a88a6": "321b1fc6", "88a10436": "321b1fc6", "ff805c23": "9ecd008a", "dc0a314f": "9ecd008a", "b8825c91": "9ecd008a"}    # twins too, told by eye: one rule, written otherwise
BY_EYE = {"short 14": "paints on an empty sheet of a fixed size, a number that no example shows", "short 21": "two acts in one, painting the chosen cells and recolouring others",
          "general 7": "what these choices choose is nearly always all of the commonest colour or none of it, and then it is general 2 or nothing"}
NO_RULE = {("general 87", act): "of things of one cell none is the largest and all are of one cell, but an act takes those that touch at a corner for one thing" for act in ("general 35", "general 49")}
SEEN = {tuple(pair.split(", ")): tasks.split() for pair, tasks in {             # what stand_together does not see: a solution of these training tasks does in other words what the pair does. Found once with plain versions of the
    # pieces, written apart from this script: a grid that the solution holds is what the pair gives, colours and direction free, on the task's own pictures and on 36 of 40 generated ones; and there the act gives something else
    # when everything or all but the commonest colour is chosen, or the pair is the whole rule
    "general 53, short 15": "834ec97d", "general 54, general 2": "4093f84a 7e0986d6 aabf363d", "general 54, general 35": "1cf80156", "general 54, short 15": "25ff71a9", "general 64, general 2": "2bee17df",
    "general 64, general 18": "2bee17df", "general 74, general 2": "aabf363d", "general 74, general 5": "3345333e 3618c87e aabf363d f8a8fe49", "general 74, general 35": "1cf80156 23b5c85d", "general 74, short 15": "25ff71a9",
    "general 76, general 2": "2bcee788 83302e8f", "general 76, general 4": "2bee17df e6721834", "general 76, general 12": "5582e5ca", "general 76, general 22": "e509e548", "general 76, short 15": "834ec97d b60334d2",
    "general 83, general 4": "1cf80156 5117e062 6ecd11f4 8e5a5113", "general 83, general 35": "1cf80156 48d8fb45", "general 83, short 15": "25ff71a9", "general 85, general 2": "a61f2674 ea32f347",
    "general 85, general 5": "5168d44c", "general 85, general 35": "1f85a75f 2bcee788 be94b721", "general 108, general 2": "ea32f347", "general 108, general 35": "1f85a75f 2bcee788 be94b721",
    "general 111, general 22": "b6afb2da ea32f347", "general 111, general 35": "8731374e", "general 111, short 15": "834ec97d b60334d2", "general 115, general 2": "a61f2674 ea32f347", "general 115, general 4": "23b5c85d", "general 115, general 35": "23b5c85d",
    "short 83, general 2": "ea32f347", "short 83, general 5": "5168d44c", "short 83, general 35": "1cf80156 1f85a75f be94b721", "short 83, short 15": "25ff71a9", "short 93, general 35": "1f85a75f be94b721"}.items()}
NAMES = {                                                                      # by hand; what a thing is stands in the file's "what"
    "general 54": "cells of the rarest colour", "general 53": "rows and columns of one colour", "general 87": "things of one cell", "general 64": "rows of one colour", "general 85": "the largest thing",
    "general 76": "cells of the commonest colour", "general 111": "the largest thing, those of the commonest colour too", "general 74": "all cells of the colour that fits in the smallest box",
    "general 83": "the thing of the most colours, corners touch too", "short 83": "the largest thing, corners touch too", "general 108": "the largest thing, of one colour or several",
    "general 115": "the smallest thing", "short 93": "things of more than one cell",
    "general 2": "paint them in a given colour", "general 4": "cut out their box", "general 5": "take them away", "general 7": "paint only those of the commonest colour", "general 14": "paint them in the rarest colour",
    "short 21": "paint them and recolour one colour", "general 12": "a whole sheet in their colour", "general 18": "paint those not of the rarest colour", "general 35": "cut out the largest of them",
    "general 49": "take away those of one cell", "general 22": "paint the rest of their box", "short 15": "move them one step", "short 38": "cut out their box without its rim"}


def small_pictures(folder: Path) -> dict:
    """{training task: (which of its grids it is, the picture)}"""
    rng, out = random.Random(7), {}
    for f in sorted(folder.glob("*.json")):
        grids = {tuple(map(tuple, pair[side])): f"{side} {n}" for n, pair in enumerate(json.loads(f.read_text())["train"]) for side in ("input", "output")}
        fit = [(which, x) for x, which in grids.items() if 9 <= len(x) * len(x[0]) <= 150 and len(set().union(*x)) > 1]
        if fit:
            out[f.stem] = rng.choice(fit)
    return out


def own_pictures(folder: Path) -> dict:
    """{training task: its demonstrations and tests, (input, output)}"""
    tasks = {f.stem: json.loads(f.read_text()) for f in sorted(folder.glob("*.json"))}
    return {t: [tuple(tuple(map(tuple, q[k])) for k in ("input", "output")) for q in d["train"] + d["test"]] for t, d in tasks.items()}


def recoloured(lang: J.Language, lines: list, colours: tuple = COLOURS) -> list:
    """The lines of a piece with its colours renamed to these."""
    new, out = {}, copy.deepcopy(lines)
    for call in (n for _, line in out for n in ast.walk(line) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)):
        name, bound = call.func.id, getattr(call.args[0], "id", "") if call.args else ""
        places = J.COLOUR_ARGUMENTS.get(name, ())
        if name == "lbind" and 0 in J.COLOUR_ARGUMENTS.get(bound, ()) or name == "rbind" and bound in ("ofcolor", "colorfilter", "colorcount") or name == "matcher" and bound in ("first", "color"):
            places = (1,)                                                       # a colour bound into a function
        for i in places:
            colour = lang.names.get(getattr(call.args[i], "id", ""))
            if type(colour) is int and 0 <= colour <= 9:
                call.args[i] = ast.Constant(new.setdefault(colour, colours[len(new) % len(colours)]))
    return out


def tellings(lang: J.Language, lines: list) -> list:
    """The lines of an act for every colour that it can be told, or for every direction; as they are when they name neither."""
    out, text = [recoloured(lang, lines, (c,)) for c in range(10)], lambda new: [ast.unparse(line) for _, line in new]
    if text(out[0]) != text(out[1]):
        return out
    out = [copy.deepcopy(lines) for _ in DIRECTIONS]
    for new, way in zip(out, DIRECTIONS):
        for n in (n for _, line in new for n in ast.walk(line) if isinstance(n, ast.Name) and n.id in DIRECTIONS):
            n.id = way
    return out if text(out[0]) != text(out[1]) else [lines]


def walked(lang: J.Language, n: int) -> J.Language:
    """The language with every set walked another way where an answer can hang on it: backwards for n = 0, else in a drawn order, since of three equals the first and the last can agree by accident. The colour of a thing of
    several colours is another one than usual. joined_tasks.Backwards also builds the sets the other way round and then misses 237 of 6512 such answers."""
    way = lambda v: random.Random(f"{n} {len(v)}").sample(list(v), len(v)) if n else list(v)[::-1]  # noqa: E731
    for name in ("mostcolor", "leastcolor", "mostcommon", "leastcommon"):       # they make the set themselves
        lang.names[name] = types.FunctionType(lang.names[name].__code__, {**lang.names, "set": lambda v: way(set(v))})
    for name in ("first", "last", "argmax", "argmin", "extract", "order", "totuple", "paint", "underpaint"):
        lang.names[name] = lambda *values, usual=lang.names[name]: usual(*(way(v) if isinstance(v, (set, frozenset)) else v for v in values))
    lang.names["color"] = lambda thing, usual=lang.names["color"]: min({colour for colour, _ in thing} - {usual(thing)}, default=usual(thing))
    return lang


def shown(x: tuple, value):
    """What a drawing on picture x shows of a value: a grid, or the chosen cells. None when it cannot be drawn, is empty or is the whole picture."""
    on = S.drawn(x, value)
    return (frozenset(on) if 0 < len(on) < len(x) * len(x[0]) else None) if isinstance(on, dict) else on if on != x else None


class Pieces:
    """The listed choices and acts as functions, as usual and with every set walked in WALKS other ways. Each is cut from the first task where it works in the server's form."""

    def __init__(self, listed: dict, re_arc: Path, arc_dsl: Path) -> None:
        self.books = {which: (S.language(which, re_arc, arc_dsl), *(walked(S.language(which, re_arc, arc_dsl), n) for n in range(WALKS))) for which in ("general", "short")}
        self.entries = {e["id"]: e for which in self.books for e in listed[which] if e["kind"] in ("choice", "act") and not (e["takes"] == "grid" and re.search(r"\bI\b", e["text"]))}
        self.made = {i: self.functions(i, lambda lang, lines: [recoloured(lang, lines)])[0] for i in self.entries}

    def functions(self, i: str, versions) -> list:
        """Piece i as functions, a list for every version of its lines: as usual, and with every set walked in the other ways."""
        e, ways = self.entries[i], self.books[i.split()[0]]
        task = next((t for t, at in e["tasks"].items() if at[2]), next(iter(e["tasks"])))
        value, takes, _ = e["tasks"][task]
        made = []
        for lang in ways:
            made.append([])
            for n, lines in enumerate(versions(lang, lang.needed(task, value, tuple(takes)))):
                lang.lines[f"{i}, {n}, {versions.__name__}"] = lines
                made[-1].append(lang.part(f"{i}, {n}, {versions.__name__}", value, tuple(takes)))
        return [list(version) for version in zip(*made)]

    def draws(self, i: str, functions: list, x: tuple, cells=()) -> list:
        """What these functions of piece i draw on picture x, an act with these cells chosen. An answer is a grid or a set of cells, None where the piece says nothing."""
        takes = self.entries[i]["takes"]
        given = () if not takes else (x,) if takes == "grid" else (S.read_back(takes, {(r, c): x[r][c] for r, c in cells}),)
        return [shown(x, J.run(f, x, *given, seconds=5)) for f in functions]

    def draw(self, i: str, x: tuple, cells=()) -> tuple:
        """(the answer of piece i, the answer if it is settled)"""
        one, *others = self.draws(i, self.made[i], x, cells)
        return one, one if all(y == one for y in others) else None


def agree(a: list, b: list, share: float, both: bool = False) -> bool:
    """Do two rows, an answer a picture, say the same on this share of the pictures where one of them says something? On 15 at least. both: of those where both do, which are half of those where the first does at least."""
    said = [(p, q) for p, q in zip(a, b) if (p is not None and q is not None if both else p is not None or q is not None)]
    return len(said) >= max(15, both * sum(p is not None for p in a) / 2) and sum(p == q for p, q in said) >= share * len(said)


def joined(rows: dict) -> dict:
    """{the first listed of them: pieces that draw the same}"""
    groups: dict = {}
    for i in rows:
        same = [g for g in groups if any(agree(rows[i], rows[j], 0.95) for j in groups[g])]
        groups.setdefault(same[0] if same else i, []).extend([j for g in same[1:] for j in groups.pop(g)] + [i])
    return groups


def alike(lists: list, least: int, share: float) -> bool:
    """Are the answers of a list all the same, in this share of the lists in which every answer says something? There have to be `least` such lists."""
    told = [len(set(answers)) == 1 for answers in lists if len(answers) > 1 and None not in answers]
    return len(told) >= least and sum(told) >= share * len(told)


def practised_cells(pictures: list) -> list:
    """For every practised operation that paints, but for its colour, the cells that it paints on every picture, told by a colour that the picture does not have."""
    import bank, bank_practice, kinds, ops                                      # noqa: E401

    def cells(o: tuple, view, free):
        y = None if free is None else bank.result(view, ("paint", *o, free))
        return None if y is None else frozenset(zip(*map(np.ndarray.tolist, np.nonzero(y == free)))) or None
    views = [(ops.View(np.array(x, np.int8)), min(set(range(10)) - set().union(*x), default=None)) for x in pictures]
    return [[cells(o, *v) for v in views] for o in {o[1:4]: 0 for o in bank._OPS if o[0] == "paint" and kinds.general(o) in bank_practice.DRAWN}]


def one_operation(row: list, marks) -> bool:
    """Does one operation of the whole bank give nine in ten of these answers? marks(k): what every operation gives on picture k, as bank.mark writes it."""
    from bank import mark
    asked = [k for k, y in enumerate(row) if y is not None]
    return all(missed.min() <= 0.1 * len(asked) for missed in itertools.accumulate((marks(k) != mark(np.array(row[k], np.int8))).astype(int) for k in asked))


def stand_together(P: Pieces, choices: dict, acts: dict, data: Path) -> dict:
    """{(choice, act): training tasks with a solution in which the act takes what the choice gives, or what is drawn the same on every picture of the task}. choices, acts: {piece: the listed ones that draw the same}"""
    pictures = functools.cache(lambda t: [tuple(map(tuple, q["input"])) for side in json.loads((data / f"{t}.json").read_text()).values() for q in side])
    held, met = functools.cache(lambda which, t: [S.values_on(P.books[which][0], t, x) for x in pictures(t)]), collections.defaultdict(set)
    for c, a in itertools.product(choices, acts):
        for i, j in itertools.product(choices[c], acts[a]):
            which, ways, backs = i.split()[0], P.entries[i]["tasks"], P.entries[j]["tasks"]
            for t in ways.keys() & backs.keys() if j.split()[0] == which else ():
                gives, takes = ways[t][0], backs[t][1][0]
                if gives == takes or all(shown(h["I"], h[gives]) == shown(h["I"], h[takes]) for h in held(which, t)):
                    met[c, a].add(t)
    return {pair: sorted(tasks) for pair, tasks in met.items()}


def whole_rules(P: Pieces, choices: list, acts: list, tasks: dict) -> dict:
    """{(choice, act): tasks whose answers the pair gives on all their own pictures, those of the test too, whatever the act has to be told and however ties fall}. tasks: {task: [(picture, answer)]}. Such a pair is learned with
    the task itself, also where the choice is easy there, since a picture holds one thing only."""
    told, out = {a: P.functions(a, tellings) for a in acts}, collections.defaultdict(list)
    for t, pairs in tasks.items():
        left = {(c, a, n) for c, a in itertools.product(choices, acts) for n in range(len(told[a]))}
        for x, y in pairs:
            chosen = {c: {z for z in P.draws(c, P.made[c], x) if isinstance(z, frozenset)} for c in {c for c, _, _ in left}}
            right = functools.cache(lambda a, n, z: y in P.draws(a, told[a][n], x, z))
            left = {(c, a, n) for c, a, n in left if any(right(a, n, z) for z in chosen[c])}
        for pair in sorted({(c, a) for c, a, _ in left}):
            out[pair].append(t)
    return dict(out)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("--re-arc", "--arc-dsl", "--data", "--bank", "--out"):
        p.add_argument(name, type=Path, required=True)
    p.add_argument("--list", type=Path, default=LIST)
    a = p.parse_args()
    signal.signal(signal.SIGPROF, J.ring)
    sys.path.insert(0, str(a.bank))
    import bank
    listed, small = json.loads(a.list.read_text()), small_pictures(a.data)
    P, pictures, twin = Pieces(listed, a.re_arc, a.arc_dsl), [x for _, x in small.values()], {t: group[0] for group in listed["twins"] for t in group}
    E, ids = P.entries, {k: [i for i, e in P.entries.items() if e["kind"] == k] for k in ("choice", "act")}
    rows, rng, given, noise = {i: [P.draw(i, x) for x in pictures] for i in ids["choice"]}, random.Random(3), [], []
    for k in range(len(pictures)):
        options = sorted({tuple(sorted(rows[i][k][1])) for i in ids["choice"] if not E[i]["takes"] and rows[i][k][1]})
        given += [(k, cells) for cells in rng.sample(options, min(3, len(options)))]
    for h, w in ((rng.randint(5, 12), rng.randint(5, 12)) for _ in range(14)):   # three random pictures of one size
        noise.append([tuple(tuple(rng.choice((0, 0, 0, 1, 2, 5)) for _ in range(w)) for _ in range(h)) for _ in range(3)])
    rows |= {i: [P.draw(i, pictures[k], cells) for k, cells in given] for i in ids["act"]}
    drawn, settled = ({i: [answer[side] for answer in row] for i, row in rows.items()} for side in (0, 1))
    paints, groups = practised_cells(pictures), {i: g for k in ids for i, g in joined({i: drawn[i] for i in ids[k]}).items()}
    tasks_of = lambda i, form: {NEAR.get(twin.get(t, t), twin.get(t, t)) for j in groups[i] for t, at in E[j]["tasks"].items() if at[2] or not form}  # noqa: E731
    share = lambda i: sum(y is not None for y in settled[i]) / len(settled[i])  # noqa: E731
    reasons = {"in the server's form in fewer than four tasks": lambda i, kept: len(tasks_of(i, True)) < 4,
               "practised already": lambda i, kept: E[i]["kind"] == "choice" and any(agree(settled[i], row, 0.95, both=True) for row in paints),
               "settled on under 30% of the pictures": lambda i, kept: share(i) < 0.3,
               "told by the size of the picture alone": lambda i, kept: E[i]["kind"] == "choice" and alike([[P.draw(i, x)[0] for x in three] for three in noise], 6, 0.9),
               "gives the same whatever is chosen": lambda i, kept: E[i]["kind"] == "act" and alike([[y for (n, _), y in zip(given, drawn[i]) if n == k] for k in range(len(pictures))], 20, 0.8),
               "the same as one that is kept, where both are settled": lambda i, kept: any(agree(settled[i], settled[j], 0.95, both=True) for j in kept)}
    kept, count = {k: [] for k in ids}, {k: collections.Counter({"listed": len(ids[k]), "draws the same as another": sum(len(g) - 1 for i, g in groups.items() if E[i]["kind"] == k)}) for k in ids}
    for i in sorted(groups, key=lambda i: -len(tasks_of(i, True))):
        k = E[i]["kind"]
        reason = next((name for name, holds in reasons.items() if holds(i, kept[k])), "left")
        count[k][reason] += 1
        kept[k] += [i] * (reason == "left")
    answers = {(c, b): [cells and P.draw(b, x, cells)[1] for x, cells in zip(pictures, settled[c])] for c in kept["choice"] for b in kept["act"]}
    trivial = []                                                               # choices that take no looking: everything, all but the commonest colour, the commonest colour
    for x in pictures:
        every, (one, *two) = {(r, c) for r in range(len(x)) for c in range(len(x[0]))}, collections.Counter(v for row in x for v in row).most_common(2)
        ground = {(r, c) for r, c in every if x[r][c] == one[0]} if one[1] > two[0][1] else set()
        trivial.append([frozenset(z) or None for z in (every, ground and every - ground, ground)])
    itself = {c: [n for n in range(3) if agree([z[n] for z in trivial], settled[c], 0.95, both=True)] for c in kept["choice"]}
    without = functools.cache(lambda b, k, n: trivial[k][n] and P.draw(b, pictures[k], trivial[k][n])[1])
    met, marks = stand_together(P, *({i: groups[i] for i in kept[k]} for k in ids), a.data), functools.cache(lambda k: bank.row(np.array(pictures[k], np.int8), bank._OPS))
    whole = whole_rules(P, kept["choice"], kept["act"], own_pictures(a.data))

    def exam(acts: list) -> tuple:
        """The pairs of the exam with these acts, and what became of all pairs."""
        left, why = {}, collections.Counter()
        same, stood = lambda a, b: agree(a, b, 0.9) or agree(a, b, 0.95, both=True), [*{**met, **SEEN, **whole}]
        for (c, b), row in ((pair, row) for pair, row in answers.items() if pair[1] in acts):
            pair, show = (c, b), [k for k, y in enumerate(row) if y is not None and all(without(b, k, n) != y for n in range(3) if n not in itself[c]) and all(answers[c, other][k] != y for other in acts if other != b)]
            reason = ("stands together in a solution" if pair in met else "stands in a solution in other words" if pair in SEEN else "is the whole rule of a training task" if pair in whole else "no rule" if pair in NO_RULE else "both halves show on fewer than 40 pictures" if len(show) < 40 else
                      "one operation of the bank does it" if one_operation(row, marks) else "gives the same as a pair that a training task has" if any(same(row, answers[q]) for q in stood) else
                      "gives the same as another pair of the exam" if any(same(row, answers[q]) for q in left) else "left")
            why.update(("pairs", reason))
            left |= {pair: show} if reason == "left" else {}
        return left, why

    def told(i: str) -> dict:
        where = {t: [j.split()[0], *at] for form in (False, True) for j in groups[i][::-1] for t, at in E[j]["tasks"].items() if at[2] == form}    # the last word: a place where it works in the server's form
        return {"id": i, "name": NAMES.get(i, "no name yet"), "text": E[i]["text"], "takes": E[i]["takes"], "gives": E[i]["gives"], "tasks, twins once": len(tasks_of(i, False)),
                "of these in the server's form": len(tasks_of(i, True)), "settled on": round(share(i), 2), "joined": groups[i], "tasks": dict(sorted(where.items()))}
    acts = [i for i in kept["act"] if i not in BY_EYE]
    (left, why), (_, why_all) = exam(acts), exam(kept["act"])
    count["act"].update({"dropped by eye": len(kept["act"]) - len(acts), "left": len(acts) - len(kept["act"])})
    out = {"what": "Small pieces of the published solutions of the 400 ARC-AGI-1 training tasks, to be practised one by one, and pairs of them that no solution joins, for the exam. Written by "
                   "scripts/arc/shared_pieces_practice.py, whose docstring says how they were picked. A choice is given a picture and gives cells of it; an act is given a picture and the chosen cells and gives a grid. "
                   "In the names of choices a thing is what has one colour and touches by a side, without the commonest colour of the picture, unless the name says otherwise. In those of acts 'them' are the chosen "
                   "cells, and one of them is what has one colour among these and touches by a side or a corner. A piece is settled on a picture when no tie leaves its answer open. "
                   "pictures: {task: the grid of its demonstrations, counted from 0, on which the pieces were tried}. choices, acts: the pieces. text: the lines as they stand in one task; v0 of an act is what it is "
                   "given, and in other tasks another colour, number or direction may stand there. settled on: share of the pictures. joined: the pieces of shared-pieces-list.json that draw the same. tasks: {task: "
                   "[book, the value of its solution that the piece gives, the values it takes, does it work there when the chosen cells are shown as a second grid]}; the general book is RE-ARC's verifiers.py, the "
                   "short one arc-dsl's solvers.py. exam: a choice and then an act that no solution joins, not in other words either, and that are not the whole rule of a training task; pictures, tasks: how many and whose, "
                   "where the answer would be another one with another act, with everything chosen, with all but the commonest colour or with the commonest colour; a colour that an act has to be told was 5 there. met: pairs "
                   "that a solution joins, and in which tasks; in other words: it does the same without the two pieces. whole rule: pairs that give the answers of a training task on all its own pictures, in the exam or not. "
                   "left out: how many pieces and pairs fell out, and why",
           "pictures": {t: which for t, (which, _) in small.items()}, "choices": [told(i) for i in kept["choice"]], "acts": [told(i) for i in acts],
           "exam": [{"choice": c, "act": b, "pictures": len(show), "tasks": " ".join(list(small)[k] for k in show)} for (c, b), show in left.items()],
           "met": [{"choice": c, "act": b, "tasks": tasks, "in other words": pairs is SEEN} for pairs in (met, SEEN) for (c, b), tasks in pairs.items() if b in acts],
           "whole rule": [{"choice": c, "act": b, "tasks": tasks} for (c, b), tasks in whole.items() if b in acts],
           "left out": {"choices": count["choice"], "acts": count["act"], "pairs": why, "pairs, had no act been dropped by eye": why_all, "dropped by eye": BY_EYE, "no rule": {", ".join(pair): why for pair, why in NO_RULE.items()}}}
    lines = lambda v: "[\n" + ",\n".join(map(json.dumps, v)) + "\n]" if isinstance(v, list) else json.dumps(v)  # noqa: E731
    a.out.write_text("{\n" + ",\n".join(f"{json.dumps(k)}: {lines(v)}" for k, v in out.items()) + "\n}\n")
    print(json.dumps(out["left out"], indent=1))


if __name__ == "__main__":
    main()
