"""Tasks joined of the parts of known ones (scripts/arc/joined_tasks.py) and what is measured on them (scripts/arc/mdl_joined.py), on a language of five functions and sixty
programs written here: every pair is what the two parts give, a family shares what it says and nothing else, and what is kept for the test is never in the stream."""
import collections
import itertools
import json
import random
import signal
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/arc"))
import joined_tasks as j  # noqa: E402

pytest.importorskip("torch")
import mdl_joined as m  # noqa: E402
import mdl_joined_verdict as verdict  # noqa: E402

LANGUAGE = '''
def ofcolor(grid, value):
    return frozenset((i, k) for i, row in enumerate(grid) for k, v in enumerate(row) if v == value)

def shifted(cells, down, right):
    return frozenset((i + down, k + right) for i, k in cells)

def fill(grid, value, cells):
    return tuple(tuple(value if (i, k) in cells else v for k, v in enumerate(row)) for i, row in enumerate(grid))

def flipped(grid):
    return tuple(row[::-1] for row in grid)

def difference(a, b):
    return a - b
'''
FRONTS = [f"    x0 = ofcolor(I, {c})\n" for c in range(1, 6)] + [f"    z = ofcolor(I, {c})\n    x0 = shifted(z, {d}, 0)\n" for c, d in ((1, 1), (2, 1), (3, -1))]
BACKS = [f"    x1 = fill(I, {c}, x0)\n    O = {o}\n" for c in range(6, 10) for o in ("flipped(x1)", "flipped(flipped(x1))")] + \
        [f"    y = shifted(x0, 0, 1)\n    x1 = difference(y, x0)\n    O = fill(I, {c}, x1)\n" for c in (6, 9)]
GROUPS = {"as trained": 3, "pairing never met": 6, "three parts": 3, "many sources": 1, "met again": 2, "whole new task": 2}


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    """The whole chain once: programs, their pairs, parts, a stream of two epochs of three families, the one that comes again, test families, arrays."""
    top = tmp_path_factory.mktemp("joined")
    source, pairs, evaluation, out = (top / n for n in ("language", "pairs", "evaluation", "out"))
    for folder in (source, pairs, evaluation):
        folder.mkdir()
    whole = random.Random(0).sample(list(itertools.product(FRONTS, BACKS)), 60)
    (source / "dsl.py").write_text(LANGUAGE)
    (source / "verifiers.py").write_text("".join(f"def verify_t{n:02d}(I):\n{b}{a}    return O\n\n" for n, (b, a) in enumerate(whole)))
    language, rng = j.Language(LANGUAGE, (source / "verifiers.py").read_text()), np.random.default_rng(1)
    for n in range(60):
        grids = [tuple(map(tuple, rng.integers(0, 6, (int(rng.integers(4, 7)), 5)).tolist())) for _ in range(30)]
        (pairs / f"t{n:02d}.json").write_text(json.dumps([{"input": x, "output": language.part(f"t{n:02d}", "RETURN")(x)} for x in grids]))
    # one evaluation task that joining two of the programs would give
    known = {f"{b}{a}" for b, a in whole}
    b, a = next((b, a) for b, a in itertools.product(FRONTS, BACKS) if f"{b}{a}" not in known)
    rule = j.Language(LANGUAGE, f"def verify_e(I):\n{b}{a}    return O\n").part("e", "RETURN")
    grids = [tuple(map(tuple, rng.integers(0, 6, (5, 5)).tolist())) for _ in range(4)]
    (evaluation / "e.json").write_text(json.dumps({"train": [{"input": x, "output": rule(x)} for x in grids], "test": []}))
    common = ["--out", str(out), "--re-arc", str(source), "--pairs", str(pairs), "--evaluation", str(evaluation), "--procs", "2"]
    before, j.KEPT_OUT = (sys.argv, j.KEPT_OUT), {"t00", "t01", "t02", "t03"}
    for step in (["parts"], ["make", "--epochs", "2", "--families", "3"], ["again", "--epochs", "2"]):
        sys.argv = ["joined_tasks.py", *step, *common]
        j.main()
    table = (out / "parts.json").read_text()                                                           # with its table the parts are the same whatever the pairs: here in another order
    other = top / "other"
    other.mkdir()
    for path in pairs.glob("*.json"):
        (other / path.name).write_text(json.dumps(json.loads(path.read_text())[:1:-1]))
    (top / "table.json").write_text(table)
    sys.argv = ["joined_tasks.py", "parts", "--table", str(top / "table.json"), *common, "--out", str(top / "again"), "--pairs", str(other)]
    j.main()
    assert json.loads((top / "again/parts.json").read_text()) == json.loads(table)
    j.start(out, source, evaluation)
    for group in GROUPS:
        more = [[out / "stream/0000.npz"]] if group == "met again" else []
        assert j.shard((out / "test" / f"{group.replace(' ', '_')}_00.npz", group, GROUPS[group], group, *more))["families"] == GROUPS[group]
    sys.argv = ["joined_tasks.py", "pack", *common]
    j.main()
    sys.argv, j.KEPT_OUT = before
    return {"out": out, "maker": j.MAKER, "evaluation": rule, "source": source}


def tasks_of(folder: Path) -> list:
    """[(note, its pairs)] of a packed folder."""
    cells, pairs, tasks = (np.load(folder / f"{n}.npy") for n in ("cells", "pairs", "tasks"))
    grid = lambda at, rows, columns: tuple(map(tuple, cells[at: at + rows * columns].reshape(rows, columns).tolist()))  # noqa: E731
    return [(note, [(grid(*p[:3]), grid(*p[3:])) for p in pairs[t[0]: t[0] + t[1]].tolist()]) for t, note in zip(tasks.tolist(), json.loads((folder / "notes.json").read_text()))]


def test_a_cut_program_gives_what_the_whole_gives(made):
    maker = made["maker"]
    assert {c["kind"] for c in maker.cuts} == {"cells", "grid"} and len({c["task"] for c in maker.cuts}) == 60
    for cut in maker.cuts:
        for i in range(3):
            x, y = maker.inputs.grid(cut["task"], i), maker.inputs.grid(cut["task"], i, 1)
            assert maker.joined(cut, cut)(x) == y == maker.whole(cut["task"])(x)


def test_equal_parts_of_different_programs_have_one_name(made):
    maker = made["maker"]
    by = {}
    for cut in maker.cuts:
        if cut["value"] == "x0":
            by.setdefault(maker.language.text(cut["task"], "x0"), set()).add(cut["front"])
            by.setdefault(maker.language.text(cut["task"], "RETURN", ("x0",)), set()).add(cut["back"])
    assert all(len(names) == 1 for names in by.values()) and len(by) == len(set().union(*by.values())) > 10


def rule_of(maker, note):
    cut = {(c["task"], c["value"]): c for c in maker.cuts}
    b = cut[tuple(note["front"])]
    return maker.joined(b, j.drawing(note["kind"]) if note["back"][0] == "drawn" else cut[tuple(note["back"])])


def test_the_library_holds_short_parts_of_known_programs(made):
    maker = made["maker"]
    for side in j.SIDES:
        cuts = [c for parts in maker.library[side].values() for own in parts.values() for c in own]
        assert cuts and all(maker.split[c["task"]] == "known" and c[f"{side} steps"] <= j.SHORT for c in cuts)
    assert sorted(t for t, s in maker.split.items() if s == "kept out") == ["t00", "t01", "t02", "t03"]


@pytest.mark.parametrize("folder", ["stream", "stream_again"])
def test_a_stream_holds_whole_epochs_of_families_that_share_what_they_say(made, folder):
    maker, tasks = made["maker"], tasks_of(made["out"] / f"{folder}_packed")
    cut = {(c["task"], c["value"]): c for c in maker.cuts}
    about = json.loads((made["out"] / f"{folder}_packed/about.json").read_text())
    assert (about["families"], about["families an epoch"], len(tasks)) == (6, 3, 30) and [n["role"] for n, _ in tasks] == list(j.ROLES) * 6
    names = {side: {name for parts in maker.library[side].values() for name in parts} for side in j.SIDES}
    practice = json.loads((made["out"] / f"{folder}_packed/practice.json").read_text())
    assert sum(practice.values()) == 60 and all(practice[p] == sum(p in n["parts"] for n, _ in tasks) for p in practice)
    for note, pairs in tasks:
        b, drawn = cut[tuple(note["front"])], note["back"][0] == "drawn"
        assert note["parts"][0] == b["front"] in names["front"] and b["kind"] == note["kind"] and (not drawn or note["role"] == "front source")
        if not drawn:
            a = cut[tuple(note["back"])]
            assert note["parts"][1] == a["back"] in names["back"] and a["kind"] == note["kind"] and not j.reserved(b, a) and a["task"] != b["task"]
        rule = rule_of(maker, note)
        assert len(pairs) == j.PAIRS == len({x for x, _ in pairs}) and all(rule(x) == y for x, y in pairs)
        assert sum(made["evaluation"](x) == y for x, y in pairs) < j.PAIRS                                # the evaluation task is not in the stream
    for f in range(0, 30, 5):
        parts = [n["parts"] for n, _ in tasks[f: f + 5]]
        assert parts[0][0] == parts[1][0] == parts[2][0] and parts[0][1] == parts[3][1] == parts[4][1]
        assert len({p[1] for p in parts[:3]}) == 3 and len({p[0] for p in (parts[0], *parts[3:])}) == 3
        assert all(sum(rule_of(maker, n)(x) == y for x, y in tasks[f][1]) <= j.PAIRS // 5 for n, _ in tasks[f + 1: f + 5])           # no source gives the asked answers


def test_the_control_stream_has_the_first_epoch_in_every_epoch_with_new_pairs(made):
    first, again = tasks_of(made["out"] / "stream_packed"), tasks_of(made["out"] / "stream_again_packed")
    assert [p for _, p in again[:15]] == [p for _, p in first[:15]] and [n["parts"] for n, _ in again[15:]] == [n["parts"] for n, _ in first[:15]] != [n["parts"] for n, _ in first[15:]]
    assert sum({x for x, _ in p} == {x for x, _ in q} for (_, p), (_, q) in zip(again[:15], again[15:])) == 0


def test_every_pair_tells_its_parts(made):
    """Among the parts tried, which are drawn; so few pairs fail against all, and far more do without the rule."""
    maker, rng = made["maker"], random.Random(0)
    a = next(iter(maker.library["back"]["cells"].values()))[0]
    b = next(own[0] for own in maker.library["front"]["cells"].values() if own[0]["task"] != a["task"])
    tells = maker.telling(b, a, rng)
    empty = ((0,) * 5,) * 5                                                     # no cell of any colour: every front gives the same
    assert not tells(empty, maker.joined(b, a)(empty))
    got = maker.new_task(b, a, rng)
    assert got and all(tells(x, y) for x, y in got["pairs"]) or got is None


def test_an_answer_that_hangs_on_the_order_of_a_set_is_told():
    """The most common colour painted at one of the cells of colour 1: settled with one such cell and one most common colour alone."""
    functions = LANGUAGE + """
def first(container):
    return next(iter(container))

def mostcolor(grid):
    values = [v for row in grid for v in row]
    return max(set(values), key=values.count)
"""
    program = "def verify_t(I):\n    a = ofcolor(I, 1)\n    b = ofcolor(I, 2)\n    c = difference(a, b)\n    d = first(c)\n    e = mostcolor(I)\n    O = fill(I, e, (d,))\n    return O\n"
    usual, other = (j.Language(functions, program, backwards=way).part("t", "RETURN") for way in (False, True))
    one, two, equal = ((0, 0, 1), (0, 2, 0)), ((0, 0, 1), (1, 0, 0)), ((3, 3, 1), (5, 5, 2))
    assert usual(one) == other(one) == ((0, 0, 0), (0, 2, 0)) and usual(two) != other(two) and usual(equal) != other(equal)
    joined = j.Backwards({1, 2, 3}) | {4}
    assert type(joined) is type(joined - {1}) is j.Backwards and joined == frozenset({1, 2, 3, 4}) and list(joined) == list(frozenset.__iter__(joined))[::-1]


def test_the_test_families_are_what_their_group_says(made):
    maker, seen = made["maker"], {}
    cut = {(c["task"], c["value"]): c for c in maker.cuts}
    for note, pairs in tasks_of(made["out"] / "test_packed"):
        seen.setdefault(note["group"], []).append(note)
        if note["group"] == "three parts":
            middle = cut[tuple(note["middle"][:2])]
            rule = maker.joined(cut[tuple(note["front"])], cut[tuple(note["back"])], dict(middle, to=note["middle"][2]))
            assert all(rule(x) == y for x, y in pairs)
        elif note["role"] == "asked" and note["group"] != "whole new task":
            b, a = cut[tuple(note["front"])], cut[tuple(note["back"])]
            assert j.reserved(b, a) == (note["group"] in ("pairing never met", "many sources"))
            if j.reserved(b, a):                                                # and no pairing that the stream may hold gives its answers
                others = [two for kind in j.KINDS for two in itertools.product(*([own[0] for own in maker.library[side][kind].values()] for side in j.SIDES))]
                assert not any(all(maker.joined(*two)(x) == y for x, y in pairs) for two in others if not j.reserved(*two))
        elif note["role"] == "asked":
            assert note["front"] == note["back"] and maker.split[note["front"][0]] == "kept out"
        else:
            assert note["back"][0] == "drawn" or not j.reserved(cut[tuple(note["front"])], cut[tuple(note["back"])])
    many = 1 + 2 * j.MANY
    assert {k: len(v) for k, v in seen.items()} == {k: n * (1 if k == "three parts" else many if k == "many sources" else 5) for k, n in GROUPS.items()}
    assert [n["role"] for n in seen["many sources"]] == ["asked"] + ["front source"] * j.MANY + ["back source"] * j.MANY


def test_what_is_no_usable_task():
    x = [((0, 1, n % 10), (2, 3, 4), (5, n // 10, 6)) for n in range(10)]
    turned = [tuple(row[::-1] for row in g) for g in x]
    assert j.why_not(list(zip(x, turned)), []) == ""
    assert j.why_not(list(zip(x, x)), []) == "the input comes back"
    assert j.why_not([(g, turned[0]) for g in x], []) == "few different answers"
    assert j.why_not([(g, ((n % 10,) * 3,) * 3) for n, g in enumerate(x)], []) == "one colour"
    assert j.why_not(list(zip(x, turned)), [lambda n: turned[n]]) == "a parent does the same"
    assert j.why_not(list(zip(x, turned)), [lambda n: turned[n] if n < 2 else None]) == ""


def test_an_evaluation_task_is_recognised_and_a_slow_program_dropped(made):
    maker = made["maker"]
    assert j.reproduces(made["evaluation"], [], maker.evaluation) == "e" and j.reproduces(lambda g: tuple(row[::-1] for row in g), [], maker.evaluation) == ""
    signal.signal(signal.SIGPROF, j.ring)

    def slow(_):
        while True:
            pass
    assert j.reproduces(slow, [], maker.evaluation, most=0.05) == "not told" and j.run(slow, 1, seconds=0.05) is None


def test_the_forms_of_asking(made):
    groups = m.Families(made["out"] / "test_packed").groups
    assert {g: len(f) for g, f in groups.items()} == GROUPS
    families = groups["pairing never met"]
    owner = lambda pair: [(f, r) for f, family in enumerate(families) for r, task in enumerate(family["tasks"]) if pair in task]  # noqa: E731
    asked = m.asked_of(families, 0, np.random.default_rng(0))
    assert collections.Counter(form for form, _, _ in asked) == dict.fromkeys(("own", "own, other order", "own, first kept", "beside", "halves", "beside, wrong front", "beside, wrong back"), m.ASKED)
    own = [t for form, _, t in asked if form == "own"]
    assert all([t for f, _, t in asked if f == form] == own for form, _, _ in asked)                    # the same questions in the same order in every form
    for form, shown, target in asked:
        assert (0, 0) in owner(target) and target not in shown and len(shown) == 4
        of = [owner(p) for p in shown]
        if form.startswith("own"):
            assert all((0, 0) in o for o in of)
        else:
            assert all(any(r in want for _, r in o) for o, want in zip(of, ((1, 2), (1, 2), (3, 4), (3, 4))))
            wrong = [not any(f == 0 for f, _ in o) for o in of]
            assert wrong == [form.endswith("wrong front")] * 2 + [form.endswith("wrong back")] * 2
    assert {f for f, _, _ in m.asked_of(groups["three parts"], 0, np.random.default_rng(0))} == {"own", "own, other order", "own, first kept"}
    many = groups["many sources"]
    for others in (0, 1):                                                       # with another family to take wrong codes from, and without one
        forms = {f for f, _, _ in m.asked_of(many * (1 + others), 0, np.random.default_rng(0)) if f.startswith("fixed")}
        assert forms == ({"fixed", "fixed, wrong front", "fixed, wrong back"} if others else {"fixed"})
    assert m.rows("beside", 6, 4) == m.rows("own", 6, 4) == m.rows("fixed", 6, 4) == [[0, 1, 2, 3, 4, 5, 6]] * 4 and m.rows("own, other order", 6, 2) == [[0, 6, 5, 4, 3, 2, 1]] * 2
    assert m.rows("own, first kept", 6, 2) == [[0, 1, 6, 5, 4, 3, 2]] * 2 and m.rows("fixed, wrong back", 6, 1) == [[0, 1, 2, 3, 4, 5, 6]]
    assert m.rows("halves", 6, 4) == [[0, 1, 2, 3, 0, 0, 0]] * 2 + [[0, 0, 0, 0, 4, 5, 6]] * 2


def test_shares_and_shared_codes():
    rng = np.random.default_rng(0)
    share, low, high, many = m.interval(np.array([1, 0, 1, 1]), np.array([0, 1, 2, 3]), rng)
    assert share == 75.0 and low < 75 < high and many == 4
    assert m.interval(np.array([1, 0, 1, 1]), np.array([0, 1, 2, 3]), rng, np.array([1, 0, 0, 1]))[0] == 100.0 and m.interval(np.array([1]), np.array([0]), rng, np.array([0]))[0] is None
    # codes that name the parts, the front at places 2 and 3 and the back at 5; place 1 names the kind of value alone, places 4 and 6 are noise
    # the tasks 0 and 1 of a family have inputs of one program, and share every code, which must not count
    notes = lambda f: [{"kind": f // 2 % 2, "classes": [f"f{f}", f"b{f}"], "inputs of": f"{f} {max(t, 1)}"} for t in range(5)]  # noqa: E731
    groups, codes = {"g": [{"tasks": [None] * 5, "notes": notes(f)} for f in range(40)]}, {}
    for f in range(40):
        for t, (front, back) in enumerate(((0, 0), (0, 1), (0, 2), (1, 0), (2, 0))):
            codes["g", f, t] = np.array([[f // 2 % 2, 100 * f + front, 100 * f + front, rng.integers(10 ** 6), 5000 + 100 * f + back, rng.integers(10 ** 6)] for _ in range(2)])
        codes["g", f, 1] = codes["g", f, 0] = np.repeat(codes["g", f, 0][:1], 2, axis=0)
    got = m.places_of(codes, groups, 6, rng)
    assert {2, 3} <= set(got["front"]) and 5 in got["back"] and got["same front"]["place"] == 2 and got["same front"]["same part"] == [100.0, 100.0, 100.0, 20]
    assert got["same front"]["nothing"] == [0.0, 0.0, 0.0, 20] and got["same back"]["place"] == 5 and got["same back"]["same part"][0] == 100.0
    assert got["places"]["nothing"][0] == 100.0 and got["places"]["back"][1] < 60 and got["places"]["front"][3] == got["places"]["back"][5] == 0.0
    assert m.most_common([3, 4, 4, 9]) == 4


def result(stays: float, wrong: float, fixed: float, agree: float, known=lambda f: True, look: float = 0.0, kept: float = 0.5) -> dict:
    """What mdl_joined.py writes, made up: 200 families of three questions, half of them right with own pairs; of these the given shares stay right. With wrong pairs for a part `look` more
    stay right where the input comes from the program of that part."""
    side = [("front", "back")[f // 2 % 2] for f in range(200)]

    def rows(share, own=None, told=None):
        rng = np.random.default_rng(1)                                          # the same draws for every form: what stays right in a form stays right in one with a larger share
        return [[f, int((f % 2 == 0) if own is None else own[3 * f + q][1] and rng.random() < share + look * (side[f] == told))] for f in range(200) for q in range(3)]
    own = rows(None)
    forms = {"own": own, "own, other order": rows(0.5, own), "own, first kept": rows(kept, own), "beside": rows(stays, own), "fixed": rows(fixed, own),
             **{f"{form}, wrong {part}": rows(wrong, own, part) for form in ("beside", "fixed") for part in ("front", "back")}}
    part = {"place": 1, "same part": [agree, agree, agree, 99], "nothing": [1.0, 1.0, 1.0, 99], "mean of its places": agree}
    groups = {g: {form: [round(100 * sum(ok for _, ok in got) / len(got), 1), 0, 0, len(got)] for form, got in forms.items()} for g in ("as trained", "pairing never met", "many sources")}
    return {"groups": groups, "right": {g: forms for g in groups}, "parts and places": {"same front": part, "same back": part},
            "families": {g: [["cells", "f", "b", 1, 1, side[f], 0, 5 * known(f), 5] for f in range(200)] for g in groups}}


def judged(folder, monkeypatch, **runs) -> dict:
    for name, got in runs.items():
        (folder / f"{name}_last-joined.json").write_text(json.dumps(got))
    monkeypatch.setattr(sys, "argv", ["x", "--reports", str(folder), "--runs", *(f"{name}={name}" for name in runs), "--out", str(folder / "out.json")])
    verdict.main()
    return json.loads((folder / "out.json").read_text())


@pytest.mark.parametrize("stays, wrong, says", [(0.9, 0.0, "yes"), (0.5, 0.0, "in part"), (0.1, 0.0, "no"), (0.9, 0.4, "not to be judged")])
def test_the_criteria_are_read_as_they_are_written(tmp_path, monkeypatch, stays, wrong, says):
    told = judged(tmp_path, monkeypatch, beside=result(stays, wrong, 0.8, 70.0), own=result(0.05, 0.0, 0.0, 0.0), again=result(0.05, 0.0, 0.0, 0.0, known=lambda f: f < 100))
    join = told["parts join"]
    assert join["holds"] == says and told["codes name parts"]["holds"] and told["fixed codes"]["holds"] == told["codes are primitives"]["holds"] == (wrong < 0.1) and told["order matters"]["holds"]
    assert told["question learned"]["holds"] == (stays >= 0.5 or told["question learned"]["with four other tasks"][0] >= told["question learned"]["own pairs"][0] / 2)
    assert abs(join["stays right"][0] - 100 * stays) < 6 and join["stays right"][3] == 300 and join["in training"][0] == join["stays right"][0]
    assert abs(join["both parts"][0] - 100 * (stays - wrong)) < 6 and join["carried by codes"] == ("both parts" if stays - wrong > 0.4 else "one part")
    assert told["many tasks matter"]["families"] == 100 and told["asking so matters"]["holds"] == ("yes" if stays >= 0.5 else "no")
    assert not told["asking so matters"]["codes of own"]["codes are primitives"]["holds"]


@pytest.mark.parametrize("agree, nothing, holds", [(40.0, 1.0, True), (30.0, 1.0, False), (40.0, 20.0, False)])
def test_codes_name_parts_when_a_third_of_the_tasks_agree(tmp_path, monkeypatch, agree, nothing, holds):
    run = result(0.9, 0.0, 0.8, agree)
    for side in ("same front", "same back"):
        run["parts and places"][side]["nothing"][0] = nothing
    told = judged(tmp_path, monkeypatch, beside=run)
    assert told["codes name parts"]["holds"] == told["codes are primitives"]["holds"] == holds


def test_a_part_that_the_input_tells_is_not_one_that_the_codes_carried(tmp_path, monkeypatch):
    """A model that takes one part from the look of the input: every input tells one of the two, so the pairs of wrong tasks for that part do no harm."""
    told = judged(tmp_path, monkeypatch, beside=result(0.8, 0.0, 0.8, 70.0, look=0.8, kept=0.95))
    join = told["parts join"]
    assert join["holds"] == "yes" and join["both parts"][0] == 0 and join["carried by codes"] == "one part"
    assert join["with wrong tasks"]["front, not told by the input"][0] == 0 and join["with wrong tasks"]["front, the input may tell it"][0] > 70
    assert not told["order matters"]["holds"]                                   # only the place of the first code counts
