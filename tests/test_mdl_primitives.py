"""Is a code one primitive? (scripts/arc/mdl_primitives.py and mdl_edit_list.py) A made-up network whose codes are operations passes both tests, one whose codes
are names fails them; intervals draw tasks; "never met, strictly" leaves out what training has shown; the hand-written programs end where they should."""
import json
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/arc"))
import mdl_edit_list as lists  # noqa: E402
import mdl_primitives as m  # noqa: E402

SPLICED = Path("/data/minjun_dev/toy-NEO/arc/external/mdlARC_neo_spliced/src")
needs_copy = pytest.mark.skipif(not SPLICED.exists(), reason="the changed copy of mdlARC is not on this machine")
needs_re_arc = pytest.mark.skipif(not (lists.RE_ARC / "verifiers.py").exists() or not lists.ARC.exists(), reason="RE-ARC is not on this machine")


@pytest.fixture(scope="module")
def modules():
    pytest.importorskip("numba")
    sys.path.append(str(SPLICED))                                                                             # behind everything else
    import output_rules
    import spliced_programs
    yield output_rules, spliced_programs
    sys.path.remove(str(SPLICED))


# --- counting ---------------------------------------------------------------------------------------------------------------------------------

def test_the_interval_draws_tasks_and_not_questions():
    got = m.share_right({(task, i): task == "a" for task in "ab" for i in range(50)})
    assert got == {"right %": 50.0, "95% over tasks": [0.0, 100.0], "questions": 100, "tasks": 2}
    assert m.share_right({("a", 0): True, ("a", 1): True, ("b", 0): False})["right %"] == 66.7
    assert m.share_right({}) == {"right %": None, "95% over tasks": None, "questions": 0, "tasks": 0}


def test_the_place_is_chosen_on_other_tasks_than_it_is_counted_on():
    tasks = [f"t{i}" for i in range(40)]
    assert {m.half(t) for t in tasks} == {False, True}
    of = lambda right: m.chosen_on_the_other_half({(t, place): right(t, place) for t in tasks for place in (1, 2)}, form=lambda key: key[1])  # noqa: E731
    assert of(lambda t, place: place == 2)["right %"] == 100 and of(lambda t, place: place == 2)["questions"] == 40
    assert of(lambda t, place: (place == 2) == m.half(t))["right %"] == 0                                     # what is best for the one half is of no use to the other


# --- what training has shown --------------------------------------------------------------------------------------------------------------------

def test_the_operations_are_those_of_the_copies():
    pytest.importorskip("numba")
    if not SPLICED.exists():
        pytest.skip("no copy")
    sys.path.append(str(SPLICED))
    import output_rules
    grid = [[1, 2, 0], [0, 3, 1]]
    assert len(lists.OPERATIONS) == 52
    for o in [("turn", 0), *lists.OPERATIONS]:
        assert lists.carried_out(o, grid) == output_rules.carried_out(o, grid) == lists.carried_out(o, tuple(map(tuple, grid)))
    # A task shown in another orientation meets the turn between what is seen then; it never leads out of the kinds that are kept back.
    seen = lambda t, view: next(n for n in range(8) if lists.carried_out(("turn", n), lists.TURNS[view](grid)) == lists.TURNS[view](lists.TURNS[t](grid)))  # noqa: E731
    assert all({seen(t, view) for t in kind} == set(kind) for kind in output_rules.KINDS for view in range(8))


def test_views_of_a_task():
    do, crooked, even = lists.carried_out, [[1, 2, 0], [0, 0, 3]], [[1, 2, 1], [3, 0, 3]]
    y = [[5, 6, 5, 4]]
    assert m.a_view([crooked], y, do(("exchange", 5, 6), y), do)                                              # no input has a 5 or a 6: the task in other colours
    assert not m.a_view([[[5, 0, 0]]], y, do(("exchange", 5, 6), y), do) and not m.a_view([crooked], y, [[5, 5, 5, 4]], do)
    assert m.a_view([even], y, do(("turn", 4), y), do) and not m.a_view([even, crooked], y, do(("turn", 4), y), do)      # every input is its own mirror image


@needs_copy
def test_met_all_the_same(modules):
    rules, spliced = modules
    task = next(f"{i:08x}" for i in range(400) if rules.kept_back(f"{i:08x}") == (2,) and spliced.without_exchanges(f"{i:08x}"))
    x, even, crooked = [[1, 0, 0], [2, 0, 3]], [[1, 2, 1], [3, 0, 3]], [[1, 2, 0], [3, 0, 3]]
    why = lambda y, o: m.met_all_the_same(task, [x], y, rules.carried_out(o, y), rules, spliced)  # noqa: E731
    assert why(even, ("turn", 2)) == "by another operation" and why(crooked, ("turn", 2)) == ""                # upside down is the half turn of a mirror image
    assert why([[1, 2]], ("exchange", 1, 2)) == "by another operation" and why(crooked, ("exchange", 1, 3)) == ""
    assert why([[8, 9, 1]], ("exchange", 8, 9)) == "as another view of the task"
    assert rules.kept_back("3c9b0459") != rules.kept_back("6150a2bd") and lists.same_rule("3c9b0459") == ["6150a2bd"]  # both turn the grid by half
    turn = rules.kept_back("3c9b0459")[0]
    assert m.met_all_the_same("3c9b0459", [x], crooked, rules.carried_out(("turn", turn), crooked), rules, spliced) == "by a task with the same rule"


# --- programs put together by hand --------------------------------------------------------------------------------------------------------------

def test_the_operation_stands_where_training_puts_it():
    own, operation = torch.randn(3, 7, 5), torch.randn(1, 7, 5)
    operation[:, 0] = own[:, 0] = own[0, 0]                                                                   # the blank is the same for every pair
    places = torch.tensor([[0, 0, 1, 2, 3, 4, 5]] * 3 + [[0, 1, 0, 0, 0, 0, 0]])                              # spliced_programs.spliced
    trained = torch.cat([own, operation]).gather(1, places[:, :, None].expand(-1, -1, 5))
    assert torch.equal(m.first(own, operation[0, 1]), trained)
    assert torch.equal(m.first(own, None)[:3], trained[:3]) and torch.equal(m.first(own, None)[3], own[0, :1].expand(7, 5))
    assert torch.equal(m.beside(own, operation[0]), torch.cat([own, operation]))
    values = torch.randn(2, 6, 4)
    got = m.replaced(values, [4, 5], torch.ones(2, 4))
    assert torch.equal(got[:, :4], values[:, :4]) and bool((got[:, 4:] == 1).all()) and not bool((values[:, 4:] == 1).any())


@needs_copy
@pytest.mark.parametrize("entries,at_once", [(16, 0), (0, 0), (16, 6), (16, 3)])
def test_what_the_executor_reads_is_what_the_program_module_hands_over(modules, entries, at_once):
    from neo_program import Program
    torch.manual_seed(0)
    program = Program(12, 1 if at_once == 3 else 6, entries, 4, at_once=at_once)
    net = m.Network(SimpleNamespace(), SimpleNamespace(program=program, _programmer_codes=None, _compute_training_metric_counts=None), 100, False)
    read, _, chosen, raw = program(torch.randn(5, 12))
    values = net.codes[chosen] if entries else torch.nn.functional.normalize(raw - net.centre, dim=-1)
    assert torch.allclose(net.reads(values), read, atol=1e-5) and read.shape[1] == 1 + (at_once or 6)


def test_runs_without_a_program_of_their_own_are_refused():
    network = lambda tail, program: m.Network(SimpleNamespace(CROSS_TAIL=tail), SimpleNamespace(program=program), 100, False)  # noqa: E731
    with pytest.raises(SystemExit, match="passes no program"):
        network(1, None)
    with pytest.raises(SystemExit, match="hands over 16 programs"):
        network(16, SimpleNamespace())


# --- a made-up network with known codes ----------------------------------------------------------------------------------------------------------

class MadeUp:
    """Codes 0 to 51 are the operations, 52 does nothing, the others stand for tasks. A task that ends in an operation has its code in place 5, and place 6 is free. The executor works out
    the task whose code it reads and carries out the operations it reads in their order, one read in iteration 1 at the end, as spliced programs train it.
    With `names` it was never taught to: it knows the task by its code and gives the task's plain answer whatever else it reads."""

    def __init__(self, answers: dict, before: dict, last: dict, names: bool):
        self.answers_of, self.before, self.last, self.names, self.tasks = answers, before, last, names, sorted({t for t, _ in answers.values()})
        self.book, self.steps, self.at_once = 53 + len(self.tasks), 6, 0
        self.codes = torch.eye(self.book)

    def question(self, pairs, x, y, **about):
        return dict(about, tokens=[0] * sum(m.tokens(p["input"]) for p in pairs), pairs=len(pairs), shown_pairs=pairs, x=x, y=y)

    def reads(self, values):
        return torch.cat([torch.zeros(len(values), 1, self.book), values], 1)

    def written(self, pairs):
        shows = lambda g, after: next((i for i, o in enumerate(lists.OPERATIONS) if g != after == lists.carried_out(o, g)), 52)  # noqa: E731
        out = []
        for p in pairs:
            if shows(p["input"], p["output"]) < 52:                                                           # an operation alone
                out.append([shows(p["input"], p["output"])] + [52] * 5)
            else:
                task, y = self.answers_of[json.dumps(p["input"])]
                out.append([53 + self.tasks.index(task), 52, 52, 52, lists.OPERATIONS.index(self.last[task]) if task in self.last else 52, shows(y, p["output"])])
        return np.array(out)

    def answer(self, x, reads):
        read = [sorted({int(row.argmax()) for row in reads[:, t] if row.any()}) for t in (2, 3, 4, 5, 6, 1)]
        task, plain = self.answers_of.get(json.dumps(x), (None, x))
        named = any(self.tasks[c - 53] == task for codes in read for c in codes if c >= 53)
        if named and self.names:
            return plain
        grid = self.before.get(json.dumps(x), plain) if named else x
        for c in (c for codes in read for c in codes if c < 52):
            grid = lists.carried_out(lists.OPERATIONS[c], grid)
        return grid

    def answers(self, questions):
        out = []
        for q in sorted(questions, key=lambda q: len(q["tokens"])):
            if "program" in q:
                out.append((q, self.answer(q["x"], q["program"]) == q["y"], None))
            else:
                chosen = self.written(q["shown_pairs"])
                values = self.codes[torch.from_numpy(chosen)]
                out.append((q, self.answer(q["x"], self.reads(values)) == q["y"], {"reads": self.reads(values), "values": values, "chosen": chosen}))
        return out


def made_up(names: bool):
    """24 tasks with an answer for every input; every third one ends in an operation. (own pairs, unseen pairs, list for the edit, network)"""
    rng = random.Random(3)
    grid = lambda: [[rng.randrange(5) for _ in range(5)] for _ in range(4)]  # noqa: E731
    own, unseen, edits, answers, before, last = {}, {}, {}, {}, {}, {}
    for i in range(24):
        task, pairs, middle = f"{i:08x}", [], []
        if i % 3 == 0:
            last[task] = lists.OPERATIONS[rng.randrange(7)]
        for _ in range(6):
            x, y = grid(), grid()
            middle.append(y)
            if task in last:
                before[json.dumps(x)], y = y, lists.carried_out(last[task], y)
            pairs.append({"input": x, "output": y})
            answers[json.dumps(x)] = task, y
        own[task], unseen[task] = pairs[:4], pairs[4:]
        if task in last:
            edits[task] = {"op": list(last[task]), "from_input": False, "own": [[p["input"], b, p["output"]] for p, b in zip(pairs[:4], middle)], "new": []}
    return own, unseen, edits, MadeUp(answers, before, last, names)


@needs_copy
@pytest.mark.parametrize("names", [False, True])
def test_operations_pass_and_names_fail(modules, names):
    rules, spliced = modules
    own, unseen, edits, net = made_up(names)
    alone = m.Alone(net, own, unseen, spliced, {"turn": 2, "exchange": 2})
    told = alone.report()
    for kind in m.KINDS:
        assert told[kind]["asked on an unseen grid, right %"] == 100 and told[kind]["an operation's share on its commonest code 1 %"] == 100
    assert told["turn"]["different commonest codes 1"] == 7
    assert told["exchange"]["different commonest codes 1"] == told["exchange"]["operations"] == 35            # not the 10 of colours that no grid has
    got, rows = m.put_in(net, alone, own, unseen, sorted(own), rules, spliced)
    assert got["the plain answer"]["right %"] == 100 and got["left out, without a code or too long"] == 0
    for group in ("never met", "never met, strictly", "met"):
        for kind in m.KINDS:
            arms = got[group][kind]
            assert arms["its code first"]["questions"] > 0
            for name in ("no code", "another operation's code first", "another operation's code first, where it is another code"):
                assert arms[name]["right %"] == 0
            for name in ("its code first", "its code first, by a pair that shows it", "code 1 of one pair that shows it, first", "its codes beside"):
                assert arms[name]["right %"] == (0 if names else 100)
    for task, _, o, group, *_ in rows:                                                                        # an operation counts as never met only when it was kept back
        kind, *how = o.split(" ")
        assert (group == "never met") == (int(how[0]) in rules.kept_back(task) if kind == "turn" else spliced.without_exchanges(task))
    got, rows = m.edit(net, alone, own, edits, 4, 1000, rules, spliced)
    arms = got["the tasks' own pairs, the asked one taken out"]["ends in it"]
    assert arms["its last step changed"]["right %"] == (0 if names else 100)
    assert arms["wrong code, last step changed, never right by two steps"]["right %"] == 0
    assert names or 0 < arms["wrong code, last step changed"]["right %"] < 30                                 # a wrong turn behind the task's own turn can be the right one
    assert names or {row[-2] for row in rows if row[-1] and row[5] == "its last step changed"} == {5}          # only where the operation stood


@needs_copy
def test_a_wrong_code_that_is_the_right_one_is_counted_apart(modules):
    own, unseen, _, net = made_up(False)
    alone = m.Alone(net, own, unseen, modules[1], {"turn": 2, "exchange": 1})
    alone.table = {(o, side): alone.table[("turn", 1), side] if o[0] == "turn" else code for (o, side), code in alone.table.items()}        # one code for the 7 turns
    got, _ = m.put_in(net, alone, own, unseen, sorted(own), *modules)
    assert got["the other operation has the very same code 1, % of the questions"] == {"turn": 100.0, "exchange": 0.0}
    turn, exchange = (got["never met"][kind] for kind in m.KINDS)
    assert 0 < turn["another operation's code first"]["right %"] == turn["its code first"]["right %"] < 100 and "another operation's code first, where it is another code" not in turn
    assert exchange["another operation's code first, where it is another code"] == exchange["another operation's code first"]


@needs_copy
def test_a_task_is_given_codes_read_on_the_other_half(modules):
    own, unseen, _, net = made_up(False)
    alone = m.Alone(net, own, unseen, modules[1], {"turn": 2, "exchange": 1})
    where = {json.dumps(g): m.half(task) for task, pairs in own.items() for p in pairs for g in (p["input"], p["output"])}
    for side in (False, True):
        shown = [p["input"] for o in lists.OPERATIONS for v in alone.of(o, side) for p in v["shown"]]
        assert shown and all(where[json.dumps(g)] != side for g in shown)
    o = ("turn", 1)
    for v in alone.of(o, True):
        v["chosen"][:, 0] = 7
    assert int(alone.fixed(o, True)[0].argmax()) == 7 and int(alone.fixed(o, False)[0].argmax()) == 0


# --- the list ---------------------------------------------------------------------------------------------------------------------------------

def flip(g):
    return tuple(tuple(r[::-1]) for r in g)


def recolour(g):
    return tuple(tuple(9 if c in (1, 2) else c for c in r) for r in g)                                       # no exchange: two colours become one


def test_where_a_program_ends():
    source = "".join(f"def verify_{name}(I):\n{lines}    return O\n" for name, lines in {
        "ends": "    x0 = recolour(I)\n    x1 = len(x0)\n    O = flip(x0)\n", "whole": "    O = flip(I)\n", "other": "    x0 = flip(I)\n    O = recolour(x0)\n",
        "wrong": "    O = flip(I)\n", "fails": "    O = missing(I)\n"}.items())
    x = [[[1, 2, 3], [0, 0, 4]], [[1, 1, 5]], [[2, 1, 2]]]

    def pair(g, *functions):
        after = tuple(map(tuple, g))
        for f in functions:
            after = f(after)
        return {"input": g, "output": [list(r) for r in after]}
    does = {"ends": (recolour, flip), "whole": (flip,), "other": (flip, recolour), "wrong": (recolour,), "fails": (flip,)}
    own, big = {name: [pair(g, *steps) for g in x] for name, steps in does.items()}, [[1, 2] * 15] * 10
    new = {"ends": [pair([[4, 1]], recolour, flip), pair(big, recolour, flip), pair([[3, 4]], flip, flip), pair([[5, 6]], flip)]}
    got = lists.edits(lists.written_programs(source), {"flip": flip, "recolour": recolour}, own, new, many=16, most=100)
    assert sorted(got) == ["ends", "whole"]                                                                   # a program that ends otherwise, or is wrong on its own task, is left out
    assert got["ends"]["op"] == [*("turn", 4)] and not got["ends"]["from_input"] and got["whole"]["from_input"]
    assert got["ends"]["own"] == [[g, pair(g, recolour)["output"], pair(g, recolour, flip)["output"]] for g in x[:2]]            # the third is its own mirror image: the step changes nothing
    assert [q[0] for q in got["ends"]["new"]] == [[[4, 1]], [[5, 6]]]                                         # not the big one, nor the one the program does not solve


@needs_re_arc
def test_the_real_list():
    own = {p.stem: json.loads(p.read_text()) for p in sorted(lists.ARC.glob("*.json"))}
    own = {task: v["train"] + v["test"] for task, v in own.items()}
    dsl, = lists.imported("dsl")
    functions = {name: getattr(dsl, name) for name in dir(dsl)}
    programs = lists.written_programs((lists.RE_ARC / "verifiers.py").read_text())
    got = lists.edits(programs, functions, own, {})
    kinds = [v["op"][0] for v in got.values()]
    assert (len(got), kinds.count("turn"), kinds.count("exchange"), sum(v["from_input"] for v in got.values())) == (35, 23, 12, 10)
    assert got["3c9b0459"]["op"] == ["turn", 2] and got["b1948b0a"]["op"] == ["exchange", 2, 6]
    for task, v in got.items():
        assert v["own"] and all(lists.carried_out(tuple(v["op"]), before) == y != before for _, before, y in v["own"])
    assert lists.solves(programs["3c9b0459"], functions, own["6150a2bd"]) and not lists.solves(programs["3c9b0459"], functions, own["67a3c6ac"])


def test_unseen_pairs_are_unseen():
    pairs = [{"input": [[i]], "output": [[0, i]]} for i in range(6)]
    assert lists.without(pairs, pairs[:4] + [{"input": [[9]], "output": [[4]]}]) == pairs[4:]
    generate = lambda low, high: {"input": tuple(tuple(random.randrange(4) for _ in range(3)) for _ in range(random.choice((2, 9)))), "output": ((1, 2),)}  # noqa: E731
    trained = [{"input": [list(r) for r in p["input"]]} for p in lists.generated("x", generate, lambda g: ((1, 2),), 5, 100, [])[:2]]
    got = lists.generated("x", generate, lambda g: ((1, 2),), 20, 20, trained)
    assert len(got) == 20 == len({json.dumps(p["input"]) for p in got}) and got == lists.generated("x", generate, lambda g: ((1, 2),), 20, 20, trained)
    assert all(len(p["input"]) == 2 for p in got) and not {json.dumps(p["input"]) for p in got} & {json.dumps(p["input"]) for p in trained}
    assert lists.generated("x", generate, lambda g: ((3, 3),), 5, 100, [], tries=50) == []                    # the program does not confirm them
    order = lists.drawn("x", pairs)
    assert order == lists.drawn("x", pairs) != pairs and sorted(p["input"] for p in order) == [p["input"] for p in pairs] and lists.drawn("x", pairs, 4) == []


def test_what_never_met_holds_for():
    assert m.never_met_holds_for({"spliced": {"share": 0.33}}) == "turns and exchanges"
    assert m.never_met_holds_for({"output_rules": {"share": 0.25}}).startswith("turns only") and "without operations" in m.never_met_holds_for({})
