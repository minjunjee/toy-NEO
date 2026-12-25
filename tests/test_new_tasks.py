"""Can new tasks be solved with codes a run already has? (scripts/arc/lists/new_tasks.py, mdlarc_neo_kept.patch) The search against a made-up network whose codes mean something by construction:
codes 1 to 4 name an act, code 6 a colour, code 5 nothing. A task that is a known one is found among the known programs, a known act with another colour only by putting two programs together, an
unknown act with known codes only by the search over all codes, and what the network cannot do by nobody."""
import json
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
SCRIPTS = Path(__file__).resolve().parents[1] / "scripts/arc"
sys.path[:0] = [str(SCRIPTS), str(SCRIPTS / "lists")]
import new_tasks as N  # noqa: E402

rng = np.random.default_rng(0)
ACTS = [tuple(map(int, rng.integers(0, 400, 4))) for _ in range(40)]              # 0 to 29 are done by known tasks, 30 to 39 by none; an act from 100 on is beyond the network
COLOUR = {c: (400 + 2 * c, 401 + 2 * c) for c in range(10)}                        # two codes for every colour
grid = lambda act, colour, n: ((act, colour, n),)  # noqa: E731                    it says what made it, so that the made-up network can judge without drawing


class Network:
    steps, book, at_once, slots, width, tag = 6, 512, 0, 1, 32, "made up"

    def __init__(self):
        v = np.random.default_rng(1).normal(size=(512, 32))
        self.torch, self.codes = torch, torch.tensor(v / np.linalg.norm(v, axis=1, keepdims=True), dtype=torch.float32)

    def reads(self, v):
        return v

    def question(self, pairs, x, y, program=None, **about):
        return dict(about, x=x, y=y, **({"program": self.codes[torch.as_tensor(np.asarray(program))][None]} if program is not None else {}))

    def answers(self, questions):
        out, given = [], [q for q in questions if "program" in q]
        if given:
            programs = (torch.stack([q["program"][0] for q in given]).flatten(0, 1) @ self.codes.T).argmax(-1).view(-1, 6).tolist()
            for q, p in zip(given, programs):
                act, colour, _ = q["y"][0]
                wrong = sum(u != v for u, v in zip(p[:4], ACTS[act])) if act < 100 else 9
                named = next((c for c, codes in COLOUR.items() if p[5] in codes), None)
                q["lp"] = -4. * wrong - (0 if named == colour else 6 if named is not None else 9)
                out.append((q, q["lp"] == 0, None))
        return out + [(q, q["y"][0][0] % 2 == 0 and q["y"][0][0] < 100, None) for q in questions if "program" not in q]     # it reads every second act

    def programs_of(self, pairs):
        out = []
        for p in pairs:
            act, colour, n = p["output"][0]
            r = random.Random(repr((act, colour, n)))
            out.append([*(ACTS[act] if act < 30 else [r.randrange(400) for _ in range(4)]), r.randrange(400), COLOUR[colour][r.randrange(2)]])
        return np.array(out)


def task(name, act, colour):
    return {"task": name, "shown": [(grid(act, colour, 50 + n), grid(act, colour, n)) for n in range(4)], "asked": [(grid(act, colour, 70 + n), grid(act, colour, 20 + n)) for n in range(8)]}


@pytest.fixture(scope="module")
def exam():
    size, N.size = N.size, lambda p: 100
    e = Network()
    known = N.known_programs(e, {f"t{a:02d}": [{"input": grid(a, a % 10, 50 + n), "output": grid(a, a % 10, n)} for n in range(4)] for a in range(30)})
    Q = [task(f"twin{a}", a, a % 10) for a in range(6)] + [task(f"join{a}", a, (a + 3) % 10) for a in range(6, 12)] + [task(f"part{a}", a, a % 7) for a in range(30, 34)] + [task(f"none{a}", a + 100, a % 5) for a in range(3)]
    x = N.Exam(e, known)
    yield N.ask(x, Q, 2, 0), known, x
    N.size = size


def test_every_way_finds_what_it_can_and_no_more(exam):
    Q, _, _ = exam
    found = {way: {q["task"][:4] for q in Q if all(q["right"][way])} for way in ("known", "joined", "any codes", "another's")}
    assert found == {"known": {"twin"}, "joined": {"twin", "join"}, "any codes": {"twin", "join", "part"}, "another's": set()}
    for q in Q:                                                                    # all of a kind or none
        for way, kinds in found.items():
            assert all(q["right"][way]) == (q["task"][:4] in kinds)


def test_only_tasks_that_no_known_program_solves_count_as_put_together(exam):
    Q, known, _ = exam
    out = N.report(Q, known, True)["solved by codes put together, by no known program"]
    assert out["tasks"] == 10 and {n["task"][:4] for n in out["which"]} == {"join", "part"}
    one = next(n for n in out["which"] if n["task"] == "join6")
    assert one["tasks with its codes 1 to 4"] == ["t06"] and one["way"] == "joined" and "t19" in one["tasks with its codes 5 and 6"]


def test_a_task_that_a_known_program_explains_is_not_searched_further():
    size, N.size = N.size, lambda p: 100
    e = Network()
    known = N.known_programs(e, {"t03": [{"input": grid(3, 3, 50 + n), "output": grid(3, 3, n)} for n in range(4)]})
    x, asked = N.Exam(e, known), []
    x.any_codes = lambda Q, sweeps: asked.extend(q["task"] for q in Q)
    N.ask(x, [task("twin3", 3, 3), task("part30", 30, 3)], 1, 0)
    N.size = size
    assert asked == ["part30"]


STEPS = [(0, 1), (0, 2), (1, 2)]                                                   # the made-up painter puts a cell this far from every coloured one


def painted(step, colour, x):
    y = [list(row) for row in x]
    for r, row in enumerate(x):
        for c, v in enumerate(row):
            r2, c2 = r + step[0], c + step[1]
            if v and r2 < len(x) and c2 < len(row) and not x[r2][c2]:
                y[r2][c2] = colour
    return tuple(map(tuple, y))


class Painter(Network):
    """really draws: codes 1 to 4 say how far from every cell, code 6 in which colour"""
    def answers(self, questions):
        out = []
        for q in questions:
            p = (q["program"][0] @ self.codes.T).argmax(-1).tolist()
            y = painted(STEPS[p[0]], p[5], q["x"]) if p[0] < len(STEPS) else q["x"]
            q["lp"] = -float(sum(a != b for u, v in zip(y, q["y"]) for a, b in zip(u, v)))
            out.append((q, q["lp"] == 0, None))
        return out


def test_a_known_rule_that_is_only_turned_or_recoloured_is_told_apart():
    r = np.random.default_rng(4)
    grids = [tuple(map(tuple, (r.integers(1, 4, (6, 7)) * (r.random((6, 7)) < 0.2)).tolist())) for _ in range(10)]
    does = lambda step, colour: [(x, painted(step, colour, x)) for x in grids]  # noqa: E731
    adds = {"right in green": N.added(does((0, 1), 5)), "two to the right in red": N.added(does((0, 2), 7))}
    assert adds == {"right in green": (5,), "two to the right in red": (7,)}
    x = N.Exam(Painter(), {(0, 9, 9, 9, 9, 5): {"right in green"}, (1, 9, 9, 9, 9, 7): {"two to the right in red"}})
    asked = lambda pairs: {"shown": pairs[:4], "asked": pairs[4:]}  # noqa: E731
    up = N.dress(does((0, 1), 5), 1, N.renamed((5,), (8,)))                         # the first rule turned by a quarter, and it adds 8
    assert x.in_other_dress(asked(up), adds, 6) == ["right in green"]
    clash = N.dress(does((0, 1), 5), 6, N.renamed((5,), (2,)))                      # the new colour is one that the grids had: it changes places with the old one
    assert {v for pair in clash for g in pair for row in g for v in row} == {0, 1, 2, 3, 5}
    assert x.in_other_dress(asked(clash), adds, 6) == ["right in green"]
    assert x.in_other_dress(asked(does((1, 2), 7)), adds, 6) == []                  # nobody knows this one, in no dress


def test_no_two_colours_get_one_name():
    for these, to in (((5,), (2,)), ((1, 2), (2, 1)), ((1, 2), (2, 3)), ((), ()), ((4, 5), (5, 6))):
        names = N.renamed(these, to)
        assert sorted(names.values()) == list(range(10)) and [names[c] for c in these] == list(to)


def test_a_pair_is_known_however_it_is_turned_and_coloured():
    a = ([[1, 2], [0, 0]], [[1, 1], [2, 0]])
    b = tuple(np.rot90(np.array(g)).tolist() for g in a)
    c = tuple([[{0: 5, 1: 0, 2: 7}[v] for v in row] for row in g] for g in b)
    assert N.looks(a) == N.looks(b) == N.looks(c)
    assert N.looks(a) != N.looks((a[0], np.rot90(np.array(a[1])).tolist()))         # both grids have to turn together


def test_twins_are_counted_apart(exam):
    Q, known, _ = exam
    marked = [dict(q, twin=["t00"]) if q["task"] == "twin0" else q for q in Q]
    whole, apart = N.report(Q, known, True), N.report(marked, known, True)
    assert apart["tasks"] == whole["tasks"] - 1 and apart["ways"]["known"]["solved"] == whole["ways"]["known"]["solved"] - 1
    assert apart["twins of a known task, counted here only"]["twin0"]["of"] == ["t00"]


def test_barc_tasks_with_a_known_pair_or_a_dull_answer_are_left_out(tmp_path):
    r = np.random.default_rng(2)
    good = [[[r.integers(0, 5, (3, 3)).tolist(), r.integers(0, 5, (3, 3)).tolist()] for _ in range(14)] for _ in range(3)]
    dull = [[[r.integers(0, 5, (3, 3)).tolist(), [[4, 4], [4, 4]]] for _ in range(14)]]
    f = tmp_path / "barc.jsonl"
    f.write_text("\n".join(json.dumps({"examples": x}) for x in good + dull) + '\n{"cut off')
    every = N.barc(10, (), f)
    assert len(every) == 3 and all(len(q["shown"]) == 4 and len(q["asked"]) == 8 and not set(q["shown"]) & set(q["asked"]) for q in every)
    assert len(N.barc(10, {N.looks(good[1][0])}, f)) == 2


def test_the_kept_codebook_check_says_no_to_a_copy_without_the_patch():
    copy = Path("/data/minjun_dev/toy-NEO/arc/external/mdlARC_neo_program")
    if not copy.exists():
        pytest.skip("the changed copy of mdlARC is not on this machine")
    done = subprocess.run([sys.executable, "-I", str(SCRIPTS / "external/mdlarc_neo_kept_check.py"), str(copy), str(copy)], capture_output=True, text=True)
    assert done.returncode and "the codebook moved" in done.stderr
