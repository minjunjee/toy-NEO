"""The learners of rules of several steps (scripts/steps/stream.py), with an executor that is the world itself: the search finds programs, a
noted program brings longer ones within two items, and every learner runs from end to end with a real, untrained executor."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_steps_world import load, w  # noqa: E402

RULES = {k: v for k, v in sys.modules.items() if k in ("world", "nets", "pretrain", "train", "stream")}
for name in RULES:                                                          # tests of scripts/rules may have loaded modules of the same names
    del sys.modules[name]
s = load("stream")
t, W = sys.modules["train"], sys.modules["world"]
for name in ("world", "nets", "pretrain", "train", "stream"):
    sys.modules.pop(name, None)
sys.modules.update(RULES)
CPU = torch.device("cpu")


class World(torch.nn.Module):
    """Stands in for a trained executor: a code is the number of an operation."""

    def __init__(self, codes: int = len(w.OPS), size: int = 1) -> None:
        super().__init__()
        self.codes = lambda rule, noise=0.0: self.table[rule]
        self.table = torch.arange(float(codes))[:, None]

    def net(self, x, code):
        out = x.clone()
        for op in code[:, 0].unique().long().tolist():
            row = code[:, 0].long() == op
            out[row] = w.operate(op, x[row].view(-1, 10, 10))[0].flatten(1)
        return 40.0 * torch.nn.functional.one_hot(out, 10).float()

    def loss(self, x, y, code):
        right = (self.net(x, code).argmax(-1) == y).all(1)
        return (~right).float(), right


def test_sequences_of_different_lengths_run_side_by_side():
    machine, x = s.Machine(World(), CPU), w.patterns(6, generator=torch.Generator().manual_seed(3)).flatten(1)
    a, b, c = w.OPS.index("paint_3"), w.OPS.index("outline_5"), w.OPS.index("flip_lr")
    rows, lengths = torch.tensor([[a, -1, -1], [a, b, -1], [a, b, c]] * 2), torch.tensor([1, 2, 3] * 2)
    want = torch.stack([w.run(p, x[i: i + 1].view(-1, 10, 10))[0].flatten() for i, p in enumerate([(a,), (a, b), (a, b, c)] * 2)])
    out, loss = machine.through(rows, lengths, x, want)
    assert torch.equal(out, want) and machine.drawn == 12 and (loss < 1e-3).all()
    out, loss = machine.through(rows, lengths, x, (want + 1) % 10)
    assert (loss > 100).all()


def test_the_search_finds_what_made_the_pairs():
    generator = torch.Generator().manual_seed(0)
    program = (w.OPS.index("copy_right"), w.OPS.index("outline_3"))
    x, y = w.pairs(program, 3, generator=generator)
    machine, items = s.Machine(World(), CPU), s.Items(len(w.OPS))
    ranked = s.search(machine, items, x, y, 2)
    assert 58 * 3 + 58 * 58 < machine.drawn < 58 * 3 + 58 * 58 + 400 and program in [f[3] for f in ranked] and all(f[0] == 3 for f in ranked)
    held, answer = w.pairs(program, 40, generator=generator)
    assert torch.equal(machine.program(items, ranked[0][3], held), answer)
    one, two = w.pairs((5,), 3, generator=generator)
    assert s.search(machine, items, one, two, 2)[0][1:] == (1, 0.0, (5,), 1)                 # fewest items first
    # four operations are out of reach of two items, and within it once the first two are one
    long = program + (w.OPS.index("fill_7"), w.OPS.index("drop_up"))
    x, y = w.pairs(long, 3, generator=generator)
    assert w.depth_of(x, y, 2) == 3 and s.search(machine, items, x, y, 2)[0][0] < 3
    items.add(program, program); items.add(long[2:], long[2:])
    ranked = s.search(machine, items, x, y, 2)
    assert ranked[0][0] == 3 and (58, 59) in [f[3] for f in ranked]


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    out = tmp_path_factory.mktemp("steps")
    got = w.rules(0, 1.0, CPU, count=3, tests=2, queries=24)
    groups, programs = [g for g, rs in got.items() for _ in rs], [p for rs in got.values() for p, _, _ in rs]
    x, y = (torch.stack([r[k] for rs in got.values() for r in rs]).to(torch.uint8).numpy() for k in (1, 2))
    np.savez(out / "s0_share100.npz", x=x, y=y, groups=np.array(groups), programs=np.array([p + (-1,) * (4 - len(p)) for p in programs]))
    return out


def run(learner, data, out, monkeypatch, *more):
    monkeypatch.setattr(sys, "argv", ["stream", "--seed", "0", "--share", "100", "--learner", learner, "--base", str(out / "base"), "--data", str(data), "--out", str(out / f"{learner}.json"), "--device", "cpu", *more])
    s.main()
    return json.loads((out / f"{learner}.json").read_text())


def test_noting_brings_deep_rules_within_reach_and_forgetting_does_not(data, tmp_path, monkeypatch):
    (tmp_path / "base").mkdir()
    torch.save({"model": {}}, tmp_path / "base/model.pt")
    monkeypatch.setattr(t, "Executor", World)
    monkeypatch.setattr(t, "pool", lambda each, seed, device, grow=3: (torch.zeros(58, 1, 100, dtype=torch.uint8), torch.zeros(58, 1, 100, dtype=torch.uint8)))
    note, forget = (run(k, data, tmp_path, monkeypatch) for k in ("note", "forget"))
    there = lambda d, depth: np.mean([r["a right one among them"] for r in d["rows"] if r["depth"] == depth and r["group"] != "test not holding"])  # noqa: E731
    assert there(note, 2) == there(forget, 2) == 1 and there(note, 3) == 1 and there(note, 4) == 1
    assert there(forget, 3) < 1 and there(forget, 4) < 1
    assert all(r["found"] for r in note["rows"]) and note["rows"][0]["drawn to search"] > 58 * 3 + 58 * 58


@pytest.mark.parametrize("learner", ("fold", "direct", "note"))
def test_every_learner_runs_with_a_real_executor(learner, data, tmp_path, monkeypatch):
    (tmp_path / "base").mkdir()
    model = t.Executor(58)
    torch.save({"model": model.state_dict()}, tmp_path / "base/model.pt")
    if learner == "fold":                                                   # an untrained executor finds nothing: hand it something to fold
        monkeypatch.setattr(s, "search", lambda machine, items, x, y, most: [(len(x), 2, 0.0, (1, 2), 1)])
    else:
        monkeypatch.setattr(s, "search", lambda machine, items, x, y, most: [(0, 1, 0.0, (1,), 1)])
    nights, asleep = [], s.sleep
    monkeypatch.setattr(s, "sleep", lambda machine, nx, ny, ox, oy, first, *a: nights.append((nx.clone(), ox.clone(), first)) or asleep(machine, nx, ny, ox, oy, first, *a))
    got = run(learner, data, tmp_path, monkeypatch, "--steps", "2", "--batch", "8", "--made", "4", "--rules", "2")
    if learner != "note":                                                   # what a night learned is replayed in the later ones
        assert [f for _, _, f in nights] == [58, 60, 62] == [len(o) for _, o, _ in nights]
        assert all(torch.equal(nights[1][1][58:, : n.shape[1]].long(), n.long()) for n in (nights[0][0],))
    assert [r["group"] for r in got["rows"]] == ["2"] * 2 + ["3"] * 2 + ["4"] * 2 + ["test holding"] * 2 + ["test not holding"] * 2
    if learner == "direct":
        assert all("right after the sleep" in r for r in got["rows"][:6]) and got["nights"][1]["sleep kept"] in (True, False)
    if learner == "fold":
        assert got["nights"][1]["new items"] == 2 and "folded codes that do what their program did %" in got["nights"][1]


def test_three_items_find_three_operations_and_count_the_ways():
    generator = torch.Generator().manual_seed(1)
    few = s.Items(0)
    for name in ("move_0_1", "move_0_-1", "paint_3", "outline_5", "copy_down"):
        few.add((w.OPS.index(name),), (w.OPS.index(name),))
    x, y = w.pairs([w.OPS.index(n) for n in ("move_0_1", "paint_3", "outline_5")], 3, generator=generator)
    ranked = s.search(s.Machine(World(), CPU), few, x, y, 3)
    # paint and move commute, and the move may come last: 0 2 3, 2 0 3, 2 3 0 all do it; the first two come to the same grids after two steps
    assert {f[3] for f in ranked} == {(0, 2, 3), (2, 3, 0)} and sum(f[4] for f in ranked) == 3


def test_a_shared_beginning_is_drawn_once_and_changes_nothing():
    generator = torch.Generator().manual_seed(2)
    items = s.Items(6)
    for rows in ((0, 1), (0, 1, 2), (4, 5), (0, 3), (4, 5, 1, 0)):
        items.add(rows, rows)
    levels, ends = items.tree(CPU)
    assert [len(r) for _, r in levels] == [6, 3, 2, 1] and len(ends) == 11
    x = w.patterns(5, generator=generator).flatten(1)
    machine = s.Machine(World(), CPU)
    out, loss = machine.every((levels, ends), x, x)
    assert machine.drawn == 5 * 12
    table, lengths = items.table(CPU)
    want, cost = machine.through(table.repeat(5, 1), lengths.repeat(5), x.repeat_interleave(11, 0), x.repeat_interleave(11, 0))
    assert torch.equal(out.flatten(0, 1), want) and torch.allclose(loss.flatten(), cost)
