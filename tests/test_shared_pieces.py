"""scripts/arc/shared_pieces.py on four made-up solutions: which of them can be written with the pieces of the others, and which pieces can be practised one by one?"""
import importlib.util
import sys
from pathlib import Path

ARC = Path(__file__).resolve().parents[1] / "scripts" / "arc"
sys.path.insert(0, str(ARC))
SPEC = importlib.util.spec_from_file_location("shared_pieces", ARC / "shared_pieces.py")
S = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(S)

FUNCTIONS = """
ONE, TWO, THREE, FOUR, FIVE, SIX = range(1, 7)
def cells(g, c): return frozenset((i, j) for i, row in enumerate(g) for j, v in enumerate(row) if v == c)
def grown(s): return frozenset((i + a, j + b) for i, j in s for a in (0, 1) for b in (0, 1))
def fill(g, c, s): return tuple(tuple(c if (i, j) in s else v for j, v in enumerate(row)) for i, row in enumerate(g))
def turned(g): return tuple(zip(*g[::-1]))
def below(n): return lambda x: x[0] < n
def keep(s, f): return frozenset(x for x in s if f(x))
def colour(g): return max(v for row in g for v in row)
"""
PROGRAMS = """
def verify_a(I):
    x0 = cells(I, ONE)
    x1 = grown(x0)
    x2 = fill(I, TWO, x1)
    return x2

def verify_b(I):
    x0 = turned(I)
    x1 = cells(I, THREE)
    x2 = below(TWO)
    x3 = keep(x1, x2)
    x4 = fill(I, FOUR, x3)
    return x4

def verify_c(I):
    x0 = cells(I, FIVE)
    x1 = below(TWO)
    x2 = keep(x0, x1)
    x3 = grown(x2)
    x4 = fill(I, SIX, x3)
    return x4

def verify_d(I):
    x0 = cells(I, FIVE)
    x1 = colour(I)
    x2 = grown(x0)
    x3 = fill(I, x1, x2)
    return x3
"""
GRID = [[1, 3, 5, 0], [0, 1, 3, 5], [5, 0, 1, 3], [3, 5, 0, 1]]


def made(most=5):
    lang = S.J.Language(FUNCTIONS, PROGRAMS)
    out = {}
    for t in lang.lines:
        kind, _ = S.kinds_of(lang, t, [{"input": GRID, "output": GRID}])
        out[t] = S.pieces_of(lang, t, kind, most, S.DRAWN), S.halves_of(lang, t, kind, S.DRAWN), kind
    return out


def known(made_, tasks, which):
    return {n for t in tasks for n in made_[t][which][0].values()}


def test_a_solution_joined_from_two_others():
    m = made()
    others = known(m, "abd", 0)
    small, last = m["c"][0]
    assert S.writable(small, last, others, None) and S.writable(small, last, others, 1)      # cells below a row, from b; grown, from a; fill, from either
    assert not S.writable(small, last, known(m, "ad", 0), None)                              # without b nothing keeps the cells below a row
    halves, last = m["c"][1]
    assert S.writable(halves, last, known(m, "abd", 1), 1)                                   # up to `keep` from b, `grown` and `fill` from a: one cut is enough here


def test_two_values_have_to_be_kept_for_a_colour_and_cells():
    m = made(most=1)                                                                          # one line a piece, so that nothing can be hidden inside one
    small, last = m["d"][0]
    everything = set(small.values())
    assert not S.writable(small, last, everything, 1)                                         # fill takes the colour and the cells
    assert S.writable(small, last, everything, 2)


def test_functions_stay_inside_a_piece_and_colours_do_not_count():
    m = made()
    assert m["b"][2]["x2"] == "function"
    assert all("x2" not in takes and w != "x2" for w, takes in m["b"][0][0])
    assert all("function" not in n for t in m for n in m[t][0][0].values())
    first = {t: {n for (w, takes), n in m[t][0][0].items() if not takes} for t in "ab"}
    assert " | v0 = cells(I, N)" in first["a"] & first["b"]                                   # the cells of colour 1 and the cells of colour 3


def test_the_whole_solution_is_a_piece_when_it_is_short():
    m = made()
    P, last = m["a"][0]
    assert (last, frozenset()) in P and (last, frozenset()) not in made(most=2)["a"][0][0]


def test_a_value_says_something_when_it_can_be_drawn_and_is_new():
    grid, one = ((1, 0, 0), (0, 0, 2)), frozenset([(0, 0)])
    thing = frozenset([(1, (0, 0))])
    assert S.drawn(grid, one) == S.drawn(grid, thing) == {(0, 0): 1} and S.drawn(grid, frozenset([(9, 9)])) == {} and S.drawn(grid, 3) is None
    assert S.something(grid, None, one) and S.something(grid, one, ((1, 1, 1), (0, 0, 2)))
    everything = frozenset((r, c) for r in range(2) for c in range(3))
    assert not any(S.something(grid, *v) for v in ((None, frozenset()), (None, everything), (None, grid), (one, grid), (one, thing), (3, one)))    # nothing, the whole picture, what it was given, given no picture
    two = frozenset([thing, frozenset([(2, (1, 2))])])
    assert S.read_back("objects", S.drawn(grid, two)) == two and S.read_back("object", S.drawn(grid, thing)) == thing and S.read_back("cells", S.drawn(grid, one)) == one
    assert len(S.read_back("objects", {(0, 0): 1, (1, 1): 1, (1, 2): 2})) == 2                # a corner joins cells of one colour, a side does not join two colours


def test_pieces_that_can_be_asked_one_by_one():
    lang = S.J.Language(FUNCTIONS, PROGRAMS + PROGRAMS.replace("verify_", "verify_e").replace("ONE", "SIX"))      # tasks ea, eb, ec, ed: twins of the four, recoloured
    made_ = {t: S.in_form(lang, t, [{"input": GRID, "output": GRID}], 1) for t in lang.lines}
    names = {t: set(m["pieces"].values()) for t, m in made_.items()}
    assert names["a"] == {" | v0 = cells(I, N)", "cells | v1 = grown(v0)", "cells | v1 = fill(I, N, v0)"}
    assert not any("colour" in n or "fill" in n for n in names["d"])                          # a number cannot be drawn, and fill takes two values there
    assert [made_["a"]["pieces"][k] for k in made_["a"]["does"]] == [" | v0 = cells(I, N)", "cells | v1 = grown(v0)", "cells | v1 = fill(I, N, v0)"] and not made_["ea"]["does"]    # no cell has colour 6
    assert set(made_["a"]["does"]) == made_["a"]["server"]                                     # `grown` leaves no colour behind: cells are shown in the colours of the picture
    twin = S.twins_of({"general": (lang, made_)})
    assert twin == {**{t: t for t in "abcd"}, **{f"e{t}": t for t in "abcd"}}


def test_both_halves_of_a_joined_rule():
    lang = S.J.Language(FUNCTIONS, PROGRAMS)
    made_ = {t: S.in_form(lang, t, [{"input": GRID, "output": GRID}], 2) for t in lang.lines}
    rule = {"front of": "b", "front ends at": "x3", "back of": "a", "back starts from": "x0"}   # the cells below a row, grown and filled
    small = {" | v0 = cells(I, N)", "cells | v1 = below(N) ; v2 = keep(v0, v1)", "cells | v1 = grown(v0)", "cells | v1 = fill(I, N, v0)"}
    assert S.halves_listed(lang, made_, small, rule) == "both as lists"
    assert S.halves_listed(lang, made_, {" | v0 = cells(I, N) ; v1 = grown(v0)", *(small - {"cells | v1 = grown(v0)"})}, rule) == "not both"    # the first makes the handed value itself
    made_ = {t: S.in_form(lang, t, [{"input": GRID, "output": GRID}], 5) for t in lang.lines}
    halves = {made_["b"]["pieces"]["x3", frozenset()], made_["a"]["pieces"][made_["a"]["last"], frozenset(["x0"])]}
    assert "cells | v1 = grown(v0) ; v2 = fill(I, N, v1)" in halves and S.halves_listed(lang, made_, halves, rule) == "both as they are"
