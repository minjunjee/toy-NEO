"""The single-rule world (scripts/rules/world.py): its parts against a second, independent implementation on numpy grids, the mark of
the changed objects read from the pair alone, and the split."""
import json
import random
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "rules"))
import world as w  # noqa: E402

S = w.S


def objects_of(grid):
    """[(colour, bool mask)] by labelling each colour's 8-connected cells: objects never touch, so a label is an object."""
    out = []
    for colour in np.unique(grid[grid != 0]):
        lab, n = ndimage.label(grid == colour, structure=np.ones((3, 3)))
        out += [(int(colour), lab == i) for i in range(1, n + 1)]
    return out


def box(mask):
    r, c = np.where(mask)
    return r.min(), r.max(), c.min(), c.max()


def pick_by_name(name, objs):
    sizes = [int(m.sum()) for _, m in objs]
    boxes = [box(m) for _, m in objs]
    colours = [c for c, _ in objs]
    border = [b[0] == 0 or b[1] == S - 1 or b[2] == 0 or b[3] == S - 1 for b in boxes]
    single = {"largest": [-s for s in sizes], "smallest": sizes, "topmost": [b[0] for b in boxes], "bottommost": [-b[1] for b in boxes],
              "leftmost": [b[2] for b in boxes], "rightmost": [-b[3] for b in boxes], "widest": [b[2] - b[3] for b in boxes], "tallest": [b[0] - b[1] for b in boxes]}
    if name in single:
        return [i for i, v in enumerate(single[name]) if v == min(single[name])]
    if name == "all":
        return list(range(len(objs)))
    if name == "odd_colour":
        return [i for i, c in enumerate(colours) if colours.count(c) == 1]
    if name in ("on_border", "off_border"):
        return [i for i, b in enumerate(border) if b == (name == "on_border")]
    kind, k = name.split("_")
    return [i for i, v in enumerate(colours if kind == "colour" else sizes) if v == int(k)]


def act_by_name(name, colour, mask):
    """The grid (S,S) that one object becomes, by array operations on its crop."""
    out = np.zeros((S, S), dtype=int)
    r0, r1, c0, c1 = box(mask)
    crop = mask[r0:r1 + 1, c0:c1 + 1]
    turns = {"flip_lr": lambda a: a[:, ::-1], "flip_ud": lambda a: a[::-1], "rot90": lambda a: np.rot90(a, -1), "rot180": lambda a: np.rot90(a, 2),
             "rot270": lambda a: np.rot90(a, 1), "transpose": lambda a: a.T, "antitranspose": lambda a: np.rot90(a, 2).T}
    if name in turns:
        t = turns[name](crop)
        out[r0:r0 + t.shape[0], c0:c0 + t.shape[1]] = t * colour
        return out
    if name.startswith("recolour"):
        return mask * int(name.split("_")[1])
    if name == "erase":
        return out
    if name.startswith("outline"):
        ring = ndimage.binary_dilation(mask, structure=np.ones((3, 3))) & ~mask
        return mask * colour + ring * int(name.split("_")[1])
    if name == "fill_box":
        out[r0:r1 + 1, c0:c1 + 1] = colour
        return out
    if name.startswith("keep"):
        side = name.split("_")[1]
        out[{"top": (r0, slice(None)), "bottom": (r1, slice(None)), "left": (slice(None), c0), "right": (slice(None), c1)}[side]] = colour
        return out * mask
    h, wd = crop.shape
    if name.startswith("move"):
        dr, dc = (int(v) for v in name.split("_")[1:])
    else:
        kind, side = name.split("_")
        far = {"slide": {"up": r0, "down": S - 1 - r1, "left": c0, "right": S - 1 - c1}, "extend": dict.fromkeys(("up", "down", "left", "right"), 1),
               "copy": {"up": h, "down": h, "left": wd, "right": wd}}[kind][side]
        dr, dc = {"up": (-far, 0), "down": (far, 0), "left": (0, -far), "right": (0, far)}[side]
    moved = np.zeros((S, S), dtype=bool)
    r, c = np.where(mask)
    moved[r + dr, c + dc] = True
    if name.startswith(("extend", "copy")):
        moved |= mask
    return moved * colour


@pytest.fixture(scope="module")
def valid():
    every = [(a, b) for a in range(len(w.WHERE)) for b in range(len(w.WHAT))]
    return [r for r in every if w._acceptance(r) >= 0.01]


def test_every_rule_against_a_second_implementation(valid):
    rnd = random.Random(0)
    seen_where, seen_what = set(), set()
    for a, b in valid:
        for _ in range(3):
            x, y, objects, picked = w.pair(a, b, rnd)
            x, y = np.frombuffer(x, np.uint8).reshape(S, S).astype(int), np.frombuffer(y, np.uint8).reshape(S, S).astype(int)
            objs = objects_of(x)
            assert len(objs) == len(objects) and len(objs) in (3, 4)
            chosen = pick_by_name(w.WHERE[a], objs)
            assert len(chosen) == len(picked) and (len(chosen) < len(objs) or w.WHERE[a] == "all")
            want = np.zeros((S, S), dtype=int)
            for i, (colour, mask) in enumerate(objs):
                part = act_by_name(w.WHAT[b], colour, mask) if i in chosen else mask * colour
                assert not (want[part != 0]).any(), "results never overlap"
                want += part
            assert (want == y).all(), f"{w.WHERE[a]} + {w.WHAT[b]}"
            assert (x != y).any()
        seen_where.add(a); seen_what.add(b)
    assert len(seen_where) == len(w.WHERE) and len(seen_what) == len(w.WHAT)


def test_observed_objects_are_the_chosen_ones(valid):
    x, y, objs = w.pairs(random.Random(1).sample(valid, 400), 8, "observed", workers=8, objects=True)
    seen = w.observed(torch.from_numpy(x).long(), torch.from_numpy(y).long()).numpy()
    rules = random.Random(1).sample(valid, 400)
    for r, (a, _) in enumerate(rules):
        for i in range(8):
            objects = [(int(s), int(c)) for s, c in objs[r, i] if s >= 0]
            truth = np.zeros(100, dtype=bool)
            for k in w.chosen(a, objects):
                truth[w.cells_of(w.SPOTS[objects[k][0]].mask)] = True
            assert (seen[r, i] == truth).all()


def test_unchosen_objects_stay_and_the_result_is_apart(valid):
    x, y = w.pairs(random.Random(2).sample(valid, 300), 8, "apart", workers=8)
    x, y = torch.from_numpy(x).long(), torch.from_numpy(y).long()
    seen = w.observed(x, y)
    still = (x != 0) & ~seen
    assert (y[still] == x[still]).all()


def test_split_keeps_test_rules_out_of_every_known_set():
    info = json.loads(json.dumps(w.split(workers=16)))
    tests = {tuple(r) for rules in info["tests"].values() for r in rules}
    assert len(tests) == 62
    for seed in range(3):
        sets = [w.known(info, r, seed) for r in (8, 32, 128, 512)]
        for small, large in zip(sets, sets[1:]):
            assert set(small) < set(large)
        assert not tests & set(sets[-1])
        assert not {w.WHERE[a] for a, _ in sets[-1]} & set(w.NEW_WHERE) and not {w.WHAT[b] for _, b in sets[-1]} & set(w.NEW_WHAT)
    for a, b in info["tests"]["new pairing"]:
        assert w.WHERE[a] not in w.NEW_WHERE and w.WHAT[b] not in w.NEW_WHAT
    for a, b in info["tests"]["new what"]:
        assert w.WHERE[a] not in w.NEW_WHERE and w.WHAT[b] in w.NEW_WHAT
    for a, b in info["tests"]["new where"]:
        assert w.WHERE[a] in w.NEW_WHERE and w.WHAT[b] not in w.NEW_WHAT


def test_pairs_are_reproducible_and_differ_between_seeds(valid):
    rules = valid[:3]
    a, b, c = (w.pairs(rules, 20, s, workers=4)[0] for s in ("s", "s", "t"))
    assert (a == b).all() and not (a == c).all()
