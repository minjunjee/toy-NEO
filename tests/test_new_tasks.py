"""Can new tasks be solved with codes a run already has? (scripts/arc/lists/new_tasks.py, joined_rules.py, mdlarc_neo_kept.patch) The search against a made-up network whose codes mean something by
construction: codes 1 to 4 name an act, code 6 a colour, code 5 nothing. A task that is a known one is found among the known programs, a known act with another colour only by putting two programs together, an
unknown act with known codes only by the search over all codes, and what the network cannot do by nobody."""
import argparse
import gzip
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
        given = {} if program is None else {"program": torch.tensor(program, dtype=torch.float32)[None] if (program := np.asarray(program)).dtype.kind == "f" else self.codes[torch.as_tensor(program)][None]}
        return dict(about, x=x, y=y, **given)

    def wrong(self, act, p):
        """how many things of this act the program does not say"""
        return sum(u != v for u, v in zip(p[:4], ACTS[act])) if act < 100 else 9

    def answers(self, questions):
        out, given = [], [q for q in questions if "program" in q]
        if given:
            programs = (torch.stack([q["program"][0] for q in given]).flatten(0, 1) @ self.codes.T).argmax(-1).view(-1, 6).tolist()
            for q, p in zip(given, programs):
                act, colour = sorted(q["y"][0][:2], reverse=True) if q["y"][0][0] < q["y"][0][1] and q["y"][0][0] < 0 else q["y"][0][:2]
                named = next((c for c, codes in COLOUR.items() if p[5] in codes), None)
                q["lp"] = -4. * self.wrong(act, p) - (0 if named == colour else 6 if named is not None else 9)
                out.append((q, q["lp"] == 0, None))
        return out + [(q, q["y"][0][0] % 2 == 0 and q["y"][0][0] < 100, None) for q in questions if "program" not in q]     # it reads every second act

    def programs_of(self, pairs):
        out = []
        for p in pairs:
            act, colour, n = p["output"][0]
            r = random.Random(repr((act, colour, n)))
            out.append([*(ACTS[act] if act < 30 else [r.randrange(400) for _ in range(4)]), r.randrange(400), COLOUR[colour][r.randrange(2)]])
        return np.array(out)


def task(name, act, colour, **about):
    return {"task": name, "shown": [(grid(act, colour, 50 + n), grid(act, colour, n)) for n in range(4)], "asked": [(grid(act, colour, 70 + n), grid(act, colour, 20 + n)) for n in range(8)], **about}


@pytest.fixture
def says(monkeypatch):
    """a made-up grid says what it is: turning and mirroring leave it alone, and all are equally large"""
    monkeypatch.setattr(N, "size", lambda p: 100)
    monkeypatch.setattr(N, "dress", lambda pairs, k, names: list(pairs))


def known_of(e, tasks):
    return N.known_programs(e, {f"t{a:02d}": [{"input": grid(a, a % 10, 50 + n), "output": grid(a, a % 10, n)} for n in range(4)] for a in tasks})


def asked():
    e = Network(); known = known_of(e, range(30)); x = N.Exam(e, known)
    Q = [task(f"twin{a}", a, a % 10) for a in range(6)] + [task(f"join{a}", a, (a + 3) % 10) for a in range(6, 12)] + [task(f"part{a}", a, a % 7) for a in range(30, 34)] + [task(f"none{a}", a + 100, a % 5) for a in range(3)]
    return N.ask(x, Q, 2, 0), known


def test_every_way_finds_what_it_can_and_no_more(says):
    Q, _ = asked()
    found = {way: {q["task"][:4] for q in Q if all(q["right"][way])} for way in ("known", "joined", "any codes", "another's")}
    assert found == {"known": {"twin"}, "joined": {"twin", "join"}, "any codes": {"twin", "join", "part"}, "another's": set()}
    for q in Q:                                                                    # all of a kind or none
        for way, kinds in found.items():
            assert all(q["right"][way]) == (q["task"][:4] in kinds)
    assert all(q["right"]["best codes"] == [a or b for a, b in zip(q["right"]["any codes"], q["right"]["read, one"])] for q in Q)


def test_only_tasks_that_no_known_program_solves_count_as_put_together(says):
    Q, known = asked()
    out = N.report(Q, known, True)["solved by codes put together, by no known program"]
    assert out["tasks"] == out["PUT TOGETHER"] == 10 and out["by way"] == {"joined": 6, "any codes": 10} and {n["task"][:4] for n in out["which"]} == {"join", "part"}
    one = next(n for n in out["which"] if n["task"] == "join6")
    assert one["ways"] == ["joined", "any codes"] and one["first codes"] == 4 and one["stand in"] == ["t06"] and "t19" in one["the others in"]
    Q = [dict(q, dress=["t01"]) if q["task"] == "join6" else q for q in Q]                             # a known rule in other colours is no joining
    Q = [dict(q, believed=dict(q["believed"], joined=False, **{"any codes": False})) if q["task"] == "join7" else q for q in Q]        # nor is a program that misses a demonstration
    out = N.report(Q, known, True)["solved by codes put together, by no known program"]
    assert out["tasks"] == 9 and out["PUT TOGETHER"] == 8 and out["by way"] == {"joined": 4, "any codes": 8}


def test_twins_are_counted_apart(says):
    Q, known = asked()
    marked = [dict(q, twin=["t00"]) if q["task"] == "twin0" else q for q in Q]
    whole, apart = N.report(Q, known, True), N.report(marked, known, True)
    assert apart["tasks"] == whole["tasks"] - 1 and apart["ways"]["known"]["solved"] == whole["ways"]["known"]["solved"] - 1
    assert apart["twins of a known task, counted here only"]["twin0"]["of"] == ["t00"]


def test_the_report_says_where_an_unsolved_task_fails(says):
    Q, known = asked()
    assert N.report(Q, known, True)["task by task"] == {"read": 14, "searched, not read": 2, "read, not searched": 0, "neither": 3}      # the network reads every second act, and the acts below 30 from one pair
    beyond = iter([(True, True), (False, True), (False, False)])                    # what free vectors do with the three tasks that no codes solve: right on the test, on the demonstrations
    Q = [dict(q, right=dict(q["right"], vectors=[right] * 8), believed=dict(q["believed"], vectors=shown)) for q in Q for right, shown in [next(beyond) if q["task"][:4] == "none" else (q["task"] != "twin1", True)]]
    out = N.report(Q, known, True)["task by task"]
    assert out["vectors, not the best codes"] == 1 and out["the best codes, not vectors"] == 1 and out["nothing, but vectors give every demonstration"] == 1 and out["nothing, and vectors do not even give the demonstrations"] == 1


def test_a_stopped_exam_goes_on_where_it_stood(says, tmp_path):
    e = Network(); known = known_of(e, range(30)); tasks = lambda: [task(f"part{a}", a, a % 7) for a in range(30, 34)] + [task(f"join{a}", a, (a + 3) % 10) for a in range(12)]  # noqa: E731
    whole, x = tasks(), N.Exam(e, known); N.ask(x, whole, 2, 0); kept = tmp_path / "x.unfinished"
    N.ask(N.Exam(e, known), tasks()[:8], 2, 0, kept=kept)                           # as far as a stopped one came: one group of eight tasks
    again, y = tasks(), N.Exam(e, known); N.ask(y, again, 2, 0, kept=kept)
    assert y.asked < x.asked / 2 and N.report(again, known, True) == N.report(whole, known, True)
    assert [(q["best"], q["right"]) for q in again] == [(q["best"], q["right"]) for q in whole]


def test_a_finished_exam_is_passed_by_unless_more_is_asked(tmp_path):
    asked = lambda tasks, sweeps, steps: argparse.Namespace(tasks=tasks, sweeps=sweeps, steps=steps)  # noqa: E731
    file = tmp_path / "new_tasks-joined-x.json"; assert not N.finished(file, asked(1, 0, 0))
    file.write_text(json.dumps({"tasks": 195, "asked for": 400, "sweeps": 0, "steps": 0}))              # the quick exam
    assert N.finished(file, asked(400, 0, 0)) and N.finished(file, asked(20, 0, 0)) and not N.finished(file, asked(400, 2, 150)) and not N.finished(file, asked(400, 0, 150))
    file.write_text(json.dumps({"tasks": 195, "sweeps": 2, "steps": 150})); assert not N.finished(file, asked(400, 2, 150))     # written before the number was


def test_a_task_that_a_known_program_explains_is_not_searched_further(says):
    e = Network(); x, went = N.Exam(e, known_of(e, [3])), []
    x.any_codes = lambda Q, sweeps: went.extend(q["task"] for q in Q)
    N.ask(x, [task("twin3", 3, 3), task("part30", 30, 3)], 1, 0)
    assert went == ["part30"]


class TwoParts(Network):
    """an act is two parts here, codes 1 and 2 and codes 3 and 4: act 1000 + 40 a + b is the first part of act a and the second of act b"""
    def wrong(self, act, p):
        return super().wrong(act, p) if act < 1000 else sum(u != v for u, v in zip(p[:4], ACTS[(act - 1000) // 40][:2] + ACTS[(act - 1000) % 40][2:]))


def test_two_parts_of_known_acts_are_joined_wherever_the_first_part_ends(says):
    e = TwoParts(); known = known_of(e, range(30)); x = N.Exam(e, known)
    Q = [task(f"new{a}", 1000 + 40 * a + b, b % 10, parents=(f"t{a:02d}", f"t{b:02d}")) for a, b in ((1, 2), (3, 14), (25, 6), (7, 8))] + [task("none", 100, 1, parents=("t01", "t02"))]
    N.ask(x, Q, 2, 0); out = N.report(Q, known, False)["solved by codes put together, by no known program"]
    assert out["by way"]["told"] == 4 == out["by way"]["any codes"] and out["by way"]["joined"] >= 3 and out["PUT TOGETHER"] == 4
    for q in Q: q["several"] = q["task"] in ("new1", "new3", "none")
    halves = N.report(Q, known, False); a, b = (halves[k] for k in ("rules of two parts that several tasks have", "rules with a part that only one task has"))
    assert (a["tasks"], b["tasks"], a["solved by a known program"]) == (3, 2, 0) and a["put together, told"]["right"] == 66.7 and b["put together, told"]["right"] == 100 and a["put together, any codes"]["tasks"] == 3
    one = next(n for n in out["which"] if n["ways"][0] == "joined")
    assert one["made of"][0] in one["stand in"] and one["made of"][1] in one["the others in"] and one["first codes"] == 2       # code 3 is the second task's
    assert not Q[-1]["believed"]["told"] and not any(Q[-1]["right"]["told"])
    blind = N.Exam(e, known); blind.told = lambda Q: blind.judge(Q, [[(0,) * 6] for _ in Q]); again = [task(q["task"], q["asked"][0][1][0][0], q["asked"][0][1][0][1], parents=q["parents"]) for q in Q]
    N.ask(blind, again, 2, 0)                                                       # what the search was told may not help the other ways
    assert [q["best"]["any codes"] for q in again] == [q["best"]["any codes"] for q in Q]


def test_tasks_the_run_learned_are_asked_without_their_own_programs(says):
    e = Network(); pair = lambda a, n: {"input": grid(a, a % 10, 50 + n), "output": grid(a, a % 10, n)}  # noqa: E731
    e.own = {f"t{a:02d}": [pair(a, n) for n in range(4)] for a in range(30)}; e.unseen = {t: [pair(int(t[1:]), 20 + n) for n in range(16)] for t in e.own}; e.tasks = sorted(e.own)
    Q = N.trained(e, 10); gone = {q["task"] for q in Q}; known = N.known_programs(e, {t: ps for t, ps in e.own.items() if t not in gone})
    assert len(Q) == 10 and all(len(q["shown"]) == 4 and len(q["asked"]) == 8 and q["learned"] for q in Q) and not gone & {t for ts in known.values() for t in ts}
    x, begun = N.Exam(e, known), []
    x.fit = lambda Q, starts, steps: [(begun.append(len(s)) or s, np.zeros(len(s))) for s in starts]
    N.ask(x, Q, 2, 1); out = N.report(Q, known, False)
    assert out["ways"]["known"]["solved"] == 0 and out["of the tasks that one program read off one pair solves, the search solves"] == [10, 10]
    assert begun == [1] * 10                                                        # the vectors start from what was searched, never from the task's own program


def test_joined_rules_need_two_tasks_that_the_run_does(says, tmp_path):
    e = Network(); known = known_of(e, range(30)); x = N.Exam(e, known); text = lambda a, n: [[f"{a % 10}{n % 10}"], [f"{n % 10}{a % 10}"]]  # noqa: E731
    e.unseen = {f"t{a:02d}": [{"input": grid(a if a != 5 else 105, a % 10, 50 + n), "output": grid(a if a != 5 else 105, a % 10, 20 + n)} for n in range(16)] for a in range(30)}        # the run does not do task 5
    rules = [{"task": f"joined{i:03d}", "front of": f"t{a:02d}", "back of": f"t{b:02d}", "shown": [text(a, n) for n in range(4)], "asked": [text(b, n) for n in range(8)]} for i, (a, b) in enumerate([(1, 2), (5, 3), (4, 5), (6, 7), (8, 9)])]
    (tmp_path / "r.json.gz").write_bytes(gzip.compress(json.dumps(rules).encode()))
    Q = N.joined_rules(x, 2, tmp_path / "r.json.gz"); assert not any("several" in q for q in Q)
    for r, n in zip(rules, (2, 3, 1, 1, 5)): r |= {"tasks with the front": 2, "tasks with the back": n}
    (tmp_path / "s.json.gz").write_bytes(gzip.compress(json.dumps(rules).encode())); assert [q["several"] for q in N.joined_rules(x, 9, tmp_path / "s.json.gz")] == [True, False, True]
    assert [q["task"] for q in Q] == ["joined000", "joined003"] and Q[1]["parents"] == ("t06", "t07") and Q[0]["shown"][1] == (((1, 1),), ((1, 1),)) and len(Q[0]["asked"]) == 8


def test_a_learned_rule_in_the_colour_of_another_is_solved_when_the_search_is_told_the_two_tasks(says):
    e = Network(); known = known_of(e, range(30)); x = N.Exam(e, known); e.tasks = [f"t{a:02d}" for a in range(30)]
    e.unseen = {f"t{a:02d}": [{"input": grid(a, 77, 50 + n), "output": grid(a if a != 5 else 105, 1000 + a % 10, 77)} for n in range(16)] for a in range(30)}       # each puts in one colour; the run does not do task 5
    e.unseen["t07"][3]["output"] = grid(7, 1008, 1009)                              # not one new colour in every pair
    named = {1000 + c: c for c in range(10)}; plain = N.Exam.put
    x.put = lambda questions: plain(x, [(g, tuple(tuple(named.get(v, v) for v in row) for row in y), p) for g, y, p in questions])
    Q = N.recoloured(x, {t: [] for t in e.tasks}, 12)
    assert len(Q) == 12 and not {"t05", "t07"} & {t for q in Q for t in q["parents"]}
    for q in Q:
        (own, other), new = q["parents"], {y[0][1] for _, y in q["shown"] + q["asked"]}
        assert new == {1000 + int(other[1:]) % 10} and int(own[1:]) % 10 != int(other[1:]) % 10 and {y[0][0] for _, y in q["shown"]} == {int(own[1:])}
    e.programs_of = lambda pairs: Network.programs_of(e, [{"output": tuple(tuple(named.get(v, v) for v in row) for row in p["output"])} for p in pairs])
    N.ask(x, Q, 0, 0); out = N.report(Q, known, False)
    assert set(out["ways"]) == {"read", "read, turned", "read, one", "known", "told", "best codes", "another's"} and out["ways"]["told"]["solved"] == 12
    assert out["solved by codes put together, by no known program"]["by way"] == {"told": sum(int(q["parents"][0][1:]) % 10 != int(q["parents"][1][1:]) % 10 for q in Q)}


class Haystack(Network):
    """gives no hint of how near a program is: only the right six codes make the answer likely"""
    def answers(self, questions):
        out = super().answers(questions)
        for q in questions:
            q["lp"] = 0. if q.get("lp") == 0 else -50.
        return out


def test_free_vectors_lead_the_search_to_codes_that_it_missed(says):
    e = Haystack(); known = known_of(e, [3])
    Q, x, right = [task("part30", 30, 3), task("none100", 100, 3)], N.Exam(e, known), [*ACTS[30], 7, COLOUR[3][0]]
    noise = np.random.default_rng(2).normal(size=(6, 32)) * 0.05
    x.fit = lambda Q, starts, steps: [(np.stack([e.codes[right].numpy() + noise] * 2).astype(np.float32), np.zeros(2)) for _ in Q]        # stands for the gradient steps: close to the right codes, not on them
    N.ask(x, Q, 1, 1)
    assert all(Q[0]["right"]["any codes"]) and all(Q[0]["right"]["best codes"]) and Q[0]["found from the vectors"]
    assert not any(Q[1]["right"]["any codes"]) and "found from the vectors" not in Q[1]
    assert N.report(Q, known, True)["task by task"]["codes found only from the vectors"] == 1


class ReadsAll(Network):
    """reads every rule rightly in codes of the book, and nothing that is searched is right"""
    def programs_of(self, pairs):
        return np.array([[*ACTS[p["output"][0][0]], 7, COLOUR[p["output"][0][1]][0]] for p in pairs])


def test_vectors_have_to_beat_the_best_program_of_codes_and_not_only_the_searched_one(says):
    e = ReadsAll(); x = N.Exam(e, {(0,) * 6: {"t00"}}); Q = [task(f"part{a}", a, 3) for a in range(30, 36)]
    x.whole = lambda Q: x.judge(Q, [[(0,) * 6] for _ in Q]); x.joined = lambda Q: None; x.any_codes = lambda Q, sweeps: None; x.fit = lambda Q, starts, steps: [(s, np.array([-9., 0.])) for s in starts]          # no search, no gradient step
    N.ask(x, Q, 1, 1); out = N.report(Q, x.known, True)
    assert out["ways"]["vectors"]["solved"] == 6 == out["ways"]["best codes"]["solved"] and out["ways"]["any codes"]["solved"] == 0 and out["task by task"]["vectors, not the best codes"] == 0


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


def told_apart(network, known, pairs):
    """the known rules that are the rule of these pairs in another dress. known: {program: (name, its pairs)}"""
    x = N.Exam(network, {p: {name} for p, (name, _) in known.items()})
    return x.in_other_dress({"shown": pairs[:4], "asked": pairs[4:]}, {name: N.parts(ps) for name, ps in known.values()}, 6)


def test_a_known_rule_that_is_only_turned_or_recoloured_is_told_apart():
    r = np.random.default_rng(4)
    grids = [tuple(map(tuple, (r.integers(1, 4, (6, 7)) * (r.random((6, 7)) < 0.2)).tolist())) for _ in range(10)]
    does = lambda step, colour: [(x, painted(step, colour, x)) for x in grids]  # noqa: E731
    known = {(0, 9, 9, 9, 9, 5): ("right in green", does((0, 1), 5)), (1, 9, 9, 9, 9, 7): ("two to the right in red", does((0, 2), 7))}
    assert N.parts(does((0, 1), 5)) == {"sizes": True, "ground": [0], "over": [], "on": [5], "both": [], "there": [3]}       # 1 and 2 are not in every grid
    up = N.dress(does((0, 1), 5), 1, N.renamed((5,), (8,)))                         # the first rule turned by a quarter, and it adds 8
    assert told_apart(Painter(), known, up) == ["right in green"]
    clash = N.dress(does((0, 1), 5), 6, N.renamed((5,), (2,)))                      # the new colour is one that the grids had: it changes places with the old one
    assert {v for pair in clash for g in pair for row in g for v in row} == {0, 1, 2, 3, 5}
    assert told_apart(Painter(), known, clash) == ["right in green"]
    assert told_apart(Painter(), known, does((1, 2), 7)) == []                      # nobody knows this one, in no dress


class Recolours(Network):
    """really recolours: code 1 names the colour that is changed, code 6 the colour it becomes"""
    def answers(self, questions):
        for q in questions:
            p = (q["program"][0] @ self.codes.T).argmax(-1).tolist()
            q["lp"] = -float(sum((p[5] if a == p[0] else a) != b for u, v in zip(q["x"], q["y"]) for a, b in zip(u, v)))
        return [(q, q["lp"] == 0, None) for q in questions]


def test_a_known_rule_about_another_colour_of_the_input_is_the_same_rule():
    r = np.random.default_rng(0)
    grids = [tuple(map(tuple, (r.integers(1, 5, (6, 7)) * (r.random((6, 7)) < 0.5)).tolist())) for _ in range(10)]
    does = lambda a, b: [(x, tuple(tuple(b if v == a else v for v in row) for row in x)) for x in grids]  # noqa: E731
    known = {(1, 9, 9, 9, 9, 7): ("one to seven", does(1, 7))}
    for a, b in ((1, 7), (1, 8), (2, 7), (2, 9), (3, 1)):
        assert told_apart(Recolours(), known, does(a, b)) == ["one to seven"], (a, b)
    ground = N.dress(does(2, 7), 3, N.renamed((0,), (6,)))                          # training puts other colours in the place of black too
    assert told_apart(Recolours(), known, ground) == ["one to seven"]
    bigger = [(x, tuple(row + row for row in y)) for x, y in does(1, 7)]
    assert N.namings(N.parts(bigger), N.parts(does(1, 7))) == []                    # a rule that changes the size is no dress of one that does not


class Mirrors(Network):
    """reads a task only when it is mirrored"""
    def answers(self, questions):
        given = [q for q in questions if "program" in q]; return (super().answers(given) if given else []) + [(q, q["x"][0][0] == 9, None) for q in questions if "program" not in q]


def test_reading_is_tried_in_all_eight_directions():
    x = N.Exam(Mirrors(), {(0,) * 6: {"t00"}}); turned = [(((1, 2, 9),), ((1, 2, n),)) for n in range(6)]; never = [(((1, 9, 2),), ((1, 2, n),)) for n in range(6)]
    Q = [{"task": name, "shown": ps[:4], "asked": ps[4:]} for name, ps in (("turned", turned), ("never", never))]
    N.ask(x, Q, 1, 0)
    assert [(q["right"]["read"], q["right"]["read, turned"]) for q in Q] == [([False] * 2, [True] * 2), ([False] * 2, [False] * 2)]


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


def test_the_joined_rules_are_new_and_fit(tmp_path):
    rules = json.loads(gzip.decompress((SCRIPTS / "lists/joined_rules.json.gz").read_bytes()))
    assert len(rules) >= 280 and len({r["task"] for r in rules}) == len(rules)
    assert sum(min(r["tasks with the front"], r["tasks with the back"]) > 1 for r in rules) == 250
    size = lambda p: sum((len(g[0]) + 1) * len(g) + 1 for g in p)  # noqa: E731
    for r in rules:
        assert r["front of"] != r["back of"] and len(r["shown"]) == N.SHOWN and len(r["asked"]) == N.ASKED
        assert sum(map(size, r["shown"])) + max(map(size, r["asked"])) <= N.LONGEST
        assert len({json.dumps(x) for x, _ in r["shown"] + r["asked"]}) == N.SHOWN + N.ASKED                        # twelve different inputs
        assert all(len(set(map(len, g))) == 1 and max(len(g), len(g[0])) <= 30 for p in r["shown"] + r["asked"] for g in p)
