"""The world of rules of several steps (scripts/steps/world.py): every operation against a second implementation on sets of cells, true
depths of programs whose depth is known, and what the rules of a stream hold."""
import importlib.util
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1] / "scripts" / "steps"


def load(name):
    """scripts/rules has a world of its own: this one is loaded under another name."""
    spec = importlib.util.spec_from_file_location(f"steps_{name}", ROOT / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[f"steps_{name}"] = module
    spec.loader.exec_module(module)
    return module


w = load("world")
OP = w.OPS.index


def by_hand(name: str, cells: dict):
    """The same operation on {(row, column): colour}, or None when it cannot act."""
    kind, *rest = name.split("_")
    rows, columns = [r for r, _ in cells], [c for _, c in cells]
    r0, r1, c0, c1 = min(rows), max(rows), min(columns), max(columns)
    h, d = r1 - r0 + 1, c1 - c0 + 1
    if kind == "move":
        out = {(r + int(rest[0]), c + int(rest[1])): v for (r, c), v in cells.items()}
    elif kind == "slide":
        dr, dc = {"up": (-r0, 0), "down": (9 - r1, 0), "left": (0, -c0), "right": (0, 9 - c1)}[rest[0]]
        out = {(r + dr, c + dc): v for (r, c), v in cells.items()}
    elif kind in ("copy", "mirror"):
        dr, dc = {"up": (-h, 0), "down": (h, 0), "left": (0, -d), "right": (0, d)}[rest[0]]
        out = dict(cells)
        for (r, c), v in cells.items():
            if kind == "mirror":
                r, c = (r0 + r1 - r, c) if dr else (r, c0 + c1 - c)
            out[r + dr, c + dc] = v
    elif name in w.TURNS:
        turn = {"flip_lr": lambda a, b: (a, d - 1 - b), "flip_ud": lambda a, b: (h - 1 - a, b), "rot180": lambda a, b: (h - 1 - a, d - 1 - b), "transpose": lambda a, b: (b, a),
                "rot90": lambda a, b: (b, h - 1 - a), "rot270": lambda a, b: (d - 1 - b, a), "antitranspose": lambda a, b: (d - 1 - b, h - 1 - a)}[name]
        out = {}
        for (r, c), v in cells.items():
            a, b = turn(r - r0, c - c0)
            out[r0 + a, c0 + b] = v
        if not name.startswith("flip") and name != "rot180" and (r0 + d > 10 or c0 + h > 10):
            return None
    elif kind == "paint":
        out = {k: int(rest[0]) for k in cells}
    elif kind == "outline":
        if r0 == 0 or c0 == 0 or r1 == 9 or c1 == 9:
            return None
        out = {(r + a, c + b): int(rest[0]) for r, c in cells for a in (-1, 0, 1) for b in (-1, 0, 1)} | cells
    elif kind == "fill":
        out = {(r, c): int(rest[0]) for r in range(r0, r1 + 1) for c in range(c0, c1 + 1)} | cells
    else:
        if (h if rest[0] in ("up", "down") else d) == 1:
            return None
        gone = {"up": lambda r, c: r == r0, "down": lambda r, c: r == r1, "left": lambda r, c: c == c0, "right": lambda r, c: c == c1}[rest[0]]
        out = {k: v for k, v in cells.items() if not gone(*k)}
    return None if out == cells or any(not (0 <= r < 10 and 0 <= c < 10) for r, c in out) else out


def test_every_operation_against_a_second_implementation():
    torch.manual_seed(0)
    states = torch.cat([w.patterns(150), w.grown(350, 3)])
    acted = torch.zeros(len(w.OPS))
    for op, name in enumerate(w.OPS):
        out, ok = w.operate(op, states)
        for g, y, fine in zip(states.tolist(), out.tolist(), ok.tolist()):
            want = by_hand(name, {(r, c): v for r, row in enumerate(g) for c, v in enumerate(row) if v})
            assert fine == (want is not None), name
            if fine:
                assert {(r, c): v for r, row in enumerate(y) for c, v in enumerate(row) if v} == want, name
        acted[op] = ok.float().mean()
    assert (acted > 0.1).all()


def test_patterns_are_small_and_anywhere():
    torch.manual_seed(1)
    g = w.patterns(4000)
    r0, r1, c0, c1 = w.box(g)
    size = (g != 0).flatten(1).sum(1)
    assert size.min() == 2 and size.max() == 6 and (r1 - r0).max() == 2 and (c1 - c0).max() == 2
    assert r0.min() == c0.min() == 0 and r1.max() == c1.max() == 9
    colours = torch.tensor([len(set(x.tolist()) - {0}) for x in g.flatten(1)])
    assert set(colours.tolist()) == {1, 2}


@pytest.mark.parametrize("program, depth", [(("move_0_1", "move_1_0"), 1), (("paint_3", "paint_4"), 1), (("rot90", "rot90"), 1), (("copy_right", "outline_3"), 2), (("move_0_1", "move_0_1"), 2),
                                            (("paint_3", "outline_3", "move_0_1"), 3), (("move_0_1", "paint_2", "move_0_-1"), 1), (("flip_lr", "copy_down", "flip_lr"), 1),
                                            (("outline_2", "outline_5", "copy_right"), 3), (("move_0_1", "paint_2", "move_1_0", "outline_4"), 3)])
def test_true_depth(program, depth):
    generator = torch.Generator().manual_seed(0)
    x, y = w.pairs([OP(o) for o in program], 24, generator=generator)
    assert w.depth_of(x, y, len(program) - 1) == depth


def test_a_stream_holds_what_it_should():
    got = w.rules(0, 0.5, torch.device("cpu"), count=4, tests=4, queries=24)
    assert {k: len(v) for k, v in got.items()} == {"2": 4, "3": 4, "4": 4, "test holding": 4, "test not holding": 4}
    chunks, threes = {p for p, _, _ in got["2"]}, {p for p, _, _ in got["3"]}
    holds = lambda p: any(p[i: i + 2] in chunks for i in range(len(p) - 1)) or any(p[i: i + 3] in threes - {p} for i in range(len(p) - 2))  # noqa: E731
    assert [holds(p) for p, _, _ in got["3"]] == [True, True, False, False] == [holds(p) for p, _, _ in got["4"]]
    assert all(holds(p) for p, _, _ in got["test holding"]) and not any(holds(p) for p, _, _ in got["test not holding"])
    assert len({p for rs in got.values() for p, _, _ in rs}) == 20
    for rs in got.values():
        for p, x, y in rs:
            assert x.shape == y.shape == (27, 100) and torch.equal(w.run(p, x.view(-1, 10, 10))[0].flatten(1), y)
    again = w.rules(0, 0.0, torch.device("cpu"), count=4, tests=4, queries=24)
    assert [p for p, _, _ in again["2"]] == [p for p, _, _ in got["2"]]                    # the same start for every share
