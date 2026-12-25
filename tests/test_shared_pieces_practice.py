"""scripts/arc/shared_pieces_practice.py and the file it writes: the pieces to practise do on their own tasks what the solutions do there, every pair of the exam has an answer of its own on its pictures, and none stands in a solution or is the rule of a training task.

RE-ARC, arc-dsl and the training tasks are looked for in RE_ARC, ARC_DSL and ARC_TRAINING; without them only the comparison of drawings is tested."""
import collections
import functools
import json
import os
import signal
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/arc"))
import joined_tasks as J  # noqa: E402
import shared_pieces as S  # noqa: E402
import shared_pieces_practice as M  # noqa: E402

RE_ARC = Path(os.environ.get("RE_ARC", J.RE_ARC))
ARC_DSL = Path(os.environ.get("ARC_DSL", J.RE_ARC.parent / "arc-dsl"))
TRAINING = Path(os.environ.get("ARC_TRAINING", J.RE_ARC.parent / "ARC-AGI/data/training"))
needs_books = pytest.mark.skipif(not ((RE_ARC / "verifiers.py").exists() and (ARC_DSL / "solvers.py").exists() and TRAINING.exists()), reason="RE-ARC, arc-dsl or the training tasks are not on this machine")
FILE = json.loads((ROOT / "docs/reports/neo-on-arc/shared-pieces-practice.json").read_text())
CHOICES, ACTS = ({p["id"]: p for p in FILE[k]} for k in ("choices", "acts"))


@pytest.fixture(scope="module")
def pieces():
    usual = signal.signal(signal.SIGPROF, J.ring)
    yield M.Pieces(json.loads(M.LIST.read_text()), RE_ARC, ARC_DSL)
    signal.signal(signal.SIGPROF, usual)


@pytest.fixture(scope="module")
def answer(pieces):
    """What a choice and then an act give on the small picture of a task, None if one of them is not settled."""
    small = {t: x for t, (which, x) in M.small_pictures(TRAINING).items() if FILE["pictures"][t] == which}
    assert small.keys() == FILE["pictures"].keys()
    chosen = functools.cache(lambda c, t: pieces.draw(c, small[t])[1])
    return functools.cache(lambda c, a, t: chosen(c, t) and pieces.draw(a, small[t], chosen(c, t))[1])


def test_drawings_are_compared_where_a_piece_says_something():
    row = [frozenset({(0, i)}) for i in range(20)]
    other, silent = [frozenset({(1, 1)})], [None] * 20
    assert M.agree(row, row[:19] + other, 0.95) and not M.agree(row, row[:18] + 2 * other, 0.95)
    assert not M.agree(row + silent, silent + row, 0.95) and not M.agree(row[:14], row[:14], 0.95)             # never on the same picture; on too few
    assert M.agree(row, row[:15] + [None] * 5, 0.95, both=True) and not M.agree(row, row[:15] + [None] * 5, 0.95)
    assert M.joined({"a": row, "b": row[::-1], "c": row[:19] + other}) == {"a": ["a", "c"], "b": ["b"]}
    x = ((1, 0), (0, 0))
    assert M.shown(x, frozenset({(0, 0), (5, 5)})) == frozenset({(0, 0)}) and M.shown(x, x) is None and M.shown(x, frozenset()) is None
    assert M.alike([[1, 1], [2, 2], [1, None]], 2, 1.0) and not M.alike([[1, 1], [1, 2]], 2, 0.8) and not M.alike([[1, 1]], 2, 0.8)


def test_the_file_is_whole():
    left = FILE["left out"]
    assert len(CHOICES) == left["choices"]["left"] and len(ACTS) == left["acts"]["left"] and len(FILE["exam"]) == left["pairs"]["left"]
    for of, whole in (("choices", "listed"), ("acts", "listed"), ("pairs", "pairs")):
        assert left[of][whole] == sum(n for reason, n in left[of].items() if reason != whole)
    exam, met, whole = ({(q["choice"], q["act"]) for q in FILE[k]} for k in ("exam", "met", "whole rule"))
    assert len(met) == left["pairs"]["stands together in a solution"] + left["pairs"]["stands in a solution in other words"] and left["pairs"]["pairs"] == len(CHOICES) * len(ACTS)
    assert len(whole - met) == left["pairs"]["is the whole rule of a training task"] and not exam & (met | whole | M.SEEN.keys() | M.NO_RULE.keys()) and left["dropped by eye"].keys() == M.BY_EYE.keys() and not M.BY_EYE.keys() & ACTS.keys()
    for p in [*CHOICES.values(), *ACTS.values()]:
        assert p["name"] == M.NAMES[p["id"]] and 4 <= p["of these in the server's form"] <= p["tasks, twins once"] <= len(p["tasks"]) and p["settled on"] >= 0.3 and p["id"] in p["joined"]


@needs_books
def test_the_pieces_do_on_their_own_tasks_what_the_solutions_do(pieces):
    for p in [*CHOICES.values(), *ACTS.values()]:
        for t, (book, value, takes, form) in p["tasks"].items():
            lang, task = pieces.books[book][0], json.loads((TRAINING / f"{t}.json").read_text())
            part = lang.part(t, value, tuple(takes))
            for x in (tuple(map(tuple, q["input"])) for q in task["train"]):
                held = S.values_on(lang, t, x)
                given = [held[v] for v in takes]
                assert J.run(part, x, *given) == held[value] is not None, (p["id"], t)
                assert S.something(x, *(given or [None]), held[value]) or not form, (p["id"], t)


@needs_books
def test_an_answer_that_a_tie_leaves_open_is_not_settled(pieces):
    """Of three equal things none is the largest, though the first and the last in the order of a set may agree; and what has two colours has no one colour, however few cells are of the second."""
    assert pieces.draw("general 85", ((2, 2, 2), (8, 8, 8), (3, 3, 3)))[1] is None and pieces.draw("general 85", ((2, 2, 0), (0, 0, 0), (3, 0, 0)))[1] == {(0, 0), (0, 1)}
    x = ((1,) * 6, (1,) * 6, (0,) * 6, (0, 0, 0, 0, 0, 2))
    for cells, settled in (({(r, c) for r in (0, 1) for c in range(6)}, True), ({(r, c) for r in (0, 1) for c in range(6)} | {(3, 5)}, False)):
        one, sure = pieces.draw("general 12", x, cells)
        assert one is not None and (sure == ((1,) * 6,) * 4 if settled else sure is None)


@needs_books
def test_every_picture_of_the_exam_needs_both_halves(pieces, answer):
    """The answer is a grid and another one than the picture, and it would be another one with another of the acts, with everything chosen or with all but the commonest colour chosen. With its choice exchanged for another of the
    exam the answer of a pair is another on one of its pictures at least."""
    small, exam = {t: x for t, (_, x) in M.small_pictures(TRAINING).items()}, {(q["choice"], q["act"]): q["tasks"].split() for q in FILE["exam"]}
    for (c, a), tasks in exam.items():
        assert len(tasks) == len(set(tasks)) >= 40
        for t in tasks:
            x, y, count = small[t], answer(c, a, t), collections.Counter(v for row in small[t] for v in row).most_common(2)
            every = {(r, k) for r in range(len(x)) for k in range(len(x[0]))}
            choices = [every] + ([{(r, k) for r, k in every if x[r][k] != count[0][0]}] if count[0][1] > count[1][1] else [])
            assert J.legal(y) and y != x and all(pieces.draw(a, x, z)[1] != y for z in choices) and all(answer(c, b, t) != y for b in ACTS if b != a), (c, a, t)
        for d in {pair[0] for pair in exam} - {c}:
            assert any(answer(d, a, t) != answer(c, a, t) for t in tasks), (c, d, a)


@needs_books
def test_no_pair_of_the_exam_stands_in_a_solution(pieces):
    """Read off the solutions line by line, with other means than the script: no act of an exam pair takes a value that a piece of its choice makes, or one that holds the same on every picture of the task."""
    listed, exam = pieces.entries, collections.defaultdict(set)
    for q in FILE["exam"]:
        exam[q["choice"]].add(q["act"])
    makes = collections.defaultdict(set)                                       # (book, task): the choices made there and the values they give
    for c, p in CHOICES.items():
        for i in p["joined"]:
            for t, (value, _, _) in listed[i]["tasks"].items():
                makes[i.split()[0], t].add((c, value))
    held = functools.cache(lambda book, t: [S.values_on(pieces.books[book][0], t, tuple(map(tuple, q["input"]))) for q in json.loads((TRAINING / f"{t}.json").read_text())["train"]])
    found = collections.defaultdict(set)
    for a, p in ACTS.items():
        for j in p["joined"]:
            for t, (_, (taken,), _) in listed[j]["tasks"].items():
                for c, value in makes[j.split()[0], t]:
                    if all(S.drawn(h["I"], h[value]) == S.drawn(h["I"], h[taken]) for h in held(j.split()[0], t)):
                        found[c, a].add(t)
    assert not [pair for pair in found if pair[1] in exam[pair[0]]]
    assert {pair for pair in found} >= {(q["choice"], q["act"]) for q in FILE["met"] if not q["in other words"]}


@needs_books
def test_a_pair_that_is_the_rule_of_a_training_task_is_found(pieces):
    """One thing that moves a step down, a box that is filled up in red or in green and a box without its rim are rules of four training tasks. The pair is found whatever the colour or the direction, and also where the choice is
    easy because the picture holds one thing only."""
    listed = {(q["choice"], q["act"]): set(q["tasks"]) for q in FILE["whole rule"]}
    tasks = {t: pairs for t, pairs in M.own_pictures(TRAINING).items() if t in ("25ff71a9", "6d75e8bb", "32597951", "1c786137")}
    found = {pair: set(t) for pair, t in M.whole_rules(pieces, list(CHOICES), list(ACTS), tasks).items()}
    assert found == {pair: t & tasks.keys() for pair, t in listed.items() if t & tasks.keys()}
    assert found["general 85", "short 15"] == {"25ff71a9"} and found["general 54", "general 22"] == {"6d75e8bb", "32597951"} and found["general 85", "short 38"] == {"1c786137"}
    x = tasks["25ff71a9"][0][0]
    assert not M.whole_rules(pieces, list(CHOICES), list(ACTS), {"another answer on one picture": [*tasks["25ff71a9"][:-1], (x, x)]})
