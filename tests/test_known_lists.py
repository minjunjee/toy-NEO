"""Does known_lists.py write a task with the programs it is made of, in their order, and answer with the right one? Against a made-up network whose programs are plain functions: the first code says which."""
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
SCRIPTS = Path(__file__).resolve().parents[1] / "scripts/arc"
sys.path[:0] = [str(SCRIPTS), str(SCRIPTS / "lists")]
import known_lists as K  # noqa: E402

tup = lambda g: tuple(map(tuple, g))  # noqa: E731


def cut(g):
    a = np.array(g); r, c = np.nonzero(a); return tup(a[r.min(): r.max() + 1, c.min(): c.max() + 1].tolist()) if len(r) else None


ACTS = {1: lambda g: tup(zip(*g)), 2: cut, 3: lambda g: tup(r[::-1] for r in g), 4: lambda g: tup(g[::-1]), 5: lambda g: None, 6: tup, 7: lambda g: tup(np.rot90(np.array(g), 2).tolist()),
        8: lambda g: tup(np.pad(np.array(g), 1).tolist()), 9: lambda g: tup([4 if v == 3 else v for v in r] for r in g)}
LIBRARY = [(k, 0, 0, 0, 0, 0) for k in ACTS]


first = lambda p: p[0][0] if isinstance(p[0], tuple) else p[0]  # noqa: E731      a program comes as its codes, or as one row of codes a pair


class Network:
    """its programs are carried out without a fault; a right answer is likelier than a wrong one, and the higher the code the likelier; a pair is read as the first program that does it, or as code 0, which does nothing"""
    torch, codes = torch, torch.eye(10)

    def apply(self, items, **how): return [(z := ACTS[first(p)](x)) and [list(r) for r in z] for x, p, *_ in items]

    def check(self, items): ok = [first(p) > 0 and ACTS[first(p)](x) == y for x, y, p, *_ in items]; return ok, [first(p) - (10. if o else 100.) for o, (_, _, p, *_) in zip(ok, items)], [1] * len(items)

    def programs_of(self, pairs, **how): return [(next((k for k in ACTS if ACTS[k](tup(p["input"])) == tup(p["output"])), 0), 0, 0, 0, 0, 0) for p in pairs]


def picture(rng, high=12, wide=12):
    """blocks of colours somewhere on a dark ground"""
    g = np.zeros((high, wide), int); a = np.repeat(np.repeat(rng.choice(range(1, 9), (2, 3), False), 3, 0), 2, 1); a[0, 0] = 3; r, c = rng.integers(1, 4, 2); g[r: r + 6, c: c + 6] = a; return tup(g.tolist())


def task(act, seed=0, make=picture):
    rng = np.random.default_rng(seed); grids = [make(rng) for _ in range(6)]; return {"task": f"made up {seed}", "shown": [(g, act(g)) for g in grids[:4]], "asked": [(g, act(g)) for g in grids[4:]]}


def answer(*tasks):
    d = K.W.Desk(Network(), LIBRARY); K.W.undoers(d, [picture(np.random.default_rng(s)) for s in range(20, 26)]); return list(K.written(d, list(tasks)).values())


def chain(*ks):
    def act(g):
        for k in ks: g = ACTS[k](g)
        return g
    return act


def test_a_task_of_one_operation_is_written_with_its_program():
    (r,) = answer(task(cut))
    assert r["written"] and r["chosen"] == [[2, 0, 0, 0, 0, 0]]


def test_two_and_three_operations_are_written_in_their_order():
    two, three, none = answer(task(chain(2, 8)), task(chain(2, 9, 8), 1), task(lambda g: tup([(v + 1) % 10 for v in r] for r in g), 2))            # the other way round the rim would be cut off again
    assert two["written"] and two["chosen"] == [[2, 0, 0, 0, 0, 0], [8, 0, 0, 0, 0, 0]]
    assert three["written"] and len(three["chosen"]) == 3 and [c[0] for c in three["chosen"] if c[0] != 9] == [2, 8]                               # 3 becomes 4 at any place of the list
    assert none == {"fit": 0, "of them right": 0, "written": False, "chosen": []}


def test_a_list_has_to_give_every_demonstration_also_those_the_search_did_not_see():
    q = task(ACTS[3]); big = tup(np.zeros((30, 30), int).tolist()); q["shown"][3] = (big, tup(np.ones((30, 30), int).tolist()))                    # the largest pair: the search looks at the three smallest
    (r,) = answer(q)
    assert r["fit"] == 0 and not r["written"]


def test_the_likeliest_of_the_shortest_is_chosen_and_may_be_wrong():
    def even(rng): a = np.array(picture(rng)); return tup(np.hstack([a, a[:, ::-1]]).tolist())                 # looks the same in the mirror
    q = task(ACTS[4], make=even); g = picture(np.random.default_rng(9)); q["asked"] = [(g, ACTS[4](g))]         # upside down; on such grids a half turn does the same, on the asked one it does not
    (r,) = answer(q)
    assert not r["written"] and r["chosen"] == [[7, 0, 0, 0, 0, 0]] and r["of them right"] >= 1
