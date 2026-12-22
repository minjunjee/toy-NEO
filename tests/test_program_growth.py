"""How ARC programs share pieces (scripts/arc/program_growth.py): programs are read as trees, pieces are cut out and used again."""
import ast
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "arc"))
import program_growth as g  # noqa: E402

FIRST = """
def verify_a(I):
    x0 = f(I, ONE)
    x1 = g(x0, h)
    return x1
"""
SECOND = """
def verify_b(I):
    a = f(I, TWO)
    b = g(a, h)
    c = k(b, b)
    d = lb(k, c)
    e = d(THREE)
    return e
"""


def program(text, size=3):
    f = ast.parse(text).body[0]
    return g.prepared((f.name, g.tree_of(f), size))


def test_a_program_is_the_tree_of_what_it_returns():
    _, calls, pieces = program(FIRST)
    assert [c[1] for c in calls] == ["f", "h", "g"]                          # a function handed over is a call without arguments
    assert {s for s, _, _ in pieces[2]} == {"g(_,_,)", "g(f(_,_,),_,)", "g(_,h(),)", "g(f(_,_,),h(),)"}
    assert {(s, n) for s, n, _ in pieces[0]} == {("f(_,_,)", 1)}             # constants and the input are not told apart
    _, calls, _ = program(SECOND)
    assert [c[1] if isinstance(c[1], str) else "computed" for c in calls] == ["k", "f", "h", "g", "k", "lb", "computed"]


def test_known_pieces_shorten_a_new_program():
    a, b = program(FIRST), program(SECOND)
    base = {s for p in (a, b) for at in p[2].values() for s, n, _ in at if n == 1}
    alone = lambda s: 1 if s in base else None  # noqa: E731
    kept = {s for at in a[2].values() for s, n, _ in at if n > 1}
    known = lambda s: 1 if s in base or s in kept else None  # noqa: E731
    assert len(g.written(*a[1:], alone)[0]) == 3 and len(g.written(*a[1:], known)[0]) == 1
    assert len(g.written(*b[1:], alone)[0]) == 7                             # the part used twice is written once
    used, cost = g.written(*b[1:], known)
    assert len(used) == cost == 5 and "g(f(_,_,),h(),)" in used              # g, f and h in one step; k, k handed over, lb, the computed call


def test_bits_fall_when_the_same_program_was_known(monkeypatch):
    monkeypatch.setattr(g, "PROGRAMS", [program(FIRST), program(FIRST), program(SECOND)])
    base = {s for p in g.PROGRAMS for at in p[2].values() for s, n, _ in at if n == 1}
    kept = {s for at in g.PROGRAMS[0][2].values() for s, n, _ in at if n > 1}
    nothing, calls, whole = (g.learned_bits(k, [1], keep, base)[0] for k, keep in (([], set()), ([0], set()), ([0], kept)))
    assert nothing == 3 * math.log2(len(base)) and whole < calls < nothing
