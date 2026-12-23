"""Known codes in other views of the grid (scripts/rules/views.py): the views themselves, the search over them, and a learner with perfect
parts that must answer new rules through a mirror or with two colours swapped."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1] / "scripts" / "rules"
sys.path.insert(0, str(ROOT))
import fewshot  # noqa: E402
import nets  # noqa: E402
import pretrain  # noqa: E402
import views  # noqa: E402
import world  # noqa: E402

SPOT = {o.mask: i for i, o in enumerate(world.SPOTS)}


def objects_of(grid) -> list:
    """[(spot, colour)] of a grid (100,), found by filling."""
    left, found = {i for i in range(100) if grid[i]}, []
    while left:
        todo, cells = [min(left)], set()
        while todo:
            k = todo.pop()
            if k in left:
                left.remove(k); cells.add(k)
                todo += [k + d for d, ok in ((1, k % 10 < 9), (-1, k % 10 > 0), (10, k < 90), (-10, k > 9)) if ok]
        found.append((SPOT[sum(1 << c for c in cells)], int(grid[min(cells)])))
    return found


class Perfect(nets.Split):
    """Stands in for a trained learner: a code is the number of a true part, and the two networks are the world itself."""

    def __init__(self, rules) -> None:
        torch.nn.Module.__init__(self)
        self.where, self.what = nets.Codes(len(rules), 1), nets.Codes(len(rules), 1)
        for table, side in ((self.where, 0), (self.what, 1)):
            table.table.data = torch.tensor([[float(r[side])] for r in rules])

    def pick(self, x, where):
        mark = torch.zeros_like(x, dtype=torch.bool)
        for i, grid in enumerate(x.tolist()):
            objects = objects_of(grid)
            for k in world.chosen(int(where[i, 0]), objects) or ():
                mark[i, world.cells_of(world.SPOTS[objects[k][0]].mask)] = True
        return mark

    def draw(self, chosen, what):
        out = chosen.clone()
        for i, grid in enumerate(chosen.tolist()):
            objects = objects_of(grid)
            made = world.outcome(int(what[i, 0]), objects, tuple(range(len(objects)))) if objects else None
            if made is not None:
                out[i] = torch.tensor(list(made))
        return out

    def select_loss(self, x, mark, code):
        wrong = ((self.pick(x, code) != mark) & (x != 0)).sum(1)
        return wrong.float(), wrong == 0

    def act_loss(self, x, y, mark, code):
        wrong = (self.draw(nets.selected(x, mark), code) != torch.where(nets.still(x, mark), torch.zeros_like(y), y)).sum(1)
        return wrong.float(), wrong == 0


def rule(where: str, what: str) -> tuple:
    return world.WHERE.index(where), world.WHAT.index(what)


def new_rules(rules, n: int, queries: int = 12) -> fewshot.Tests:
    x, y = world.pairs(rules, n + queries, "views", workers=2)
    return fewshot.Tests(x, y, ["new"] * len(rules), {n: np.arange(n)[None, None].repeat(len(rules), 0)}, n, torch.device("cpu"))


def test_a_view_and_its_undoing():
    sight = nets.Views()
    assert len(sight) == len(sight.names) == 44 == len({tuple(torch.cat([a, b]).tolist()) for a, b in zip(sight.cells, sight.colour)})
    x, view = torch.randint(0, 10, (440, 100)), torch.arange(44).repeat(10)
    assert torch.equal(sight.off(sight.on(x, view), view), x) and torch.equal(sight.on(sight.off(x, view), view), x)
    assert torch.equal(sight.mark_off(sight.mark_on(x > 4, view), view), x > 4)
    assert torch.equal(sight.on(x, torch.zeros_like(view)), x)
    shown = sight.on(x[:1], torch.tensor([4])).view(10, 10)
    assert torch.equal(shown, x[0].view(10, 10).flip(1)) and sight.names[4].startswith("flipped")
    assert ((sight.on(x, view) == 0).sum(1) == (x == 0).sum(1)).all()


def test_groups_shown_at_random_keep_their_rule():
    """A pair of `largest + move_0_1` turned and recoloured is a pair of `largest` with a move by one cell in the turned direction."""
    x, y = (torch.from_numpy(a).long() for a in world.pairs([rule("largest", "move_0_1")] * 30, 3, "random", workers=2))
    torch.manual_seed(0)
    a, b = nets.Views().at_random(x, y)
    steps = {tuple(world.WHAT.index(f"move_{r}_{c}") for r, c in ((0, 1), (0, -1), (1, 0), (-1, 0)))}
    kinds = set()
    for group in range(30):
        fits = []
        for what in next(iter(steps)):
            fits.append(all(world.outcome(what, o := objects_of(g), world.chosen(world.WHERE.index("largest"), o)) == bytes(t.tolist()) for g, t in zip(a[group].tolist(), b[group].to(torch.uint8))))
        assert sum(fits) == 1
        kinds.add(fits.index(True))
    assert kinds == {0, 1, 2, 3} and not torch.equal(a, x)


def test_perfect_parts_reach_new_rules_through_other_views(monkeypatch):
    known = [rule("largest", "slide_right"), rule("topmost", "recolour_3"), rule("colour_2", "copy_down")]
    new = [rule("largest", "slide_left"), rule("bottommost", "recolour_7"), rule("colour_5", "copy_up"), rule("topmost", "slide_right")]
    model, tests = Perfect(known), new_rules(new, 10)
    monkeypatch.setattr(fewshot, "fit", lambda *a, **k: pytest.fail("nothing here needs a new code"))
    groups = {"where": torch.arange(3), "what": torch.arange(3)}
    got, how = views.coded(model, "split", tests, nets.Views(), groups, 1, 0.1, 0.1)
    assert (got["ladder with views"][10] == 1).all() and (got["reuse in views"][10] == 1).all()
    assert how["where"][10][:, 0].tolist() == [0, 1, 1, 0] and how["what"][10][:, 0].tolist() == [1, 1, 1, 0]


def test_codes_that_do_the_same_are_one_group():
    known = [rule("largest", "slide_right"), rule("topmost", "slide_right"), rule("largest", "recolour_3"), rule("topmost", "recolour_4"), rule("colour_2", "recolour_3")]
    model, memory = Perfect(known), pretrain.Known(known, 32, "known/0", torch.device("cpu"), 2)
    for name, want in (("where", [0, 1, 0, 1, 4]), ("what", [0, 0, 2, 3, 2])):
        table, loss_of = views.halves_of(model, "split")[name]
        first, of = views.distinct(loss_of, table, memory)
        assert of.tolist() == want and first.tolist() == sorted(set(want))


def test_the_narrowed_search_finds_what_trying_everything_finds():
    torch.manual_seed(1)
    sight, codes = nets.Views(), torch.randn(5, 8)
    x, y, mark = torch.randint(0, 10, (6, 14, 100)), torch.randint(0, 10, (6, 14, 100)), torch.rand(6, 14, 100) > 0.5
    mix = torch.randn(300, 8)

    def loss_of(b, c):                                                     # any function of a batch and a code; a few pass
        z = torch.cat([b[0] / 9.0, b[1] / 9.0, b[2].float()], 1) @ mix
        score = (torch.tanh(z / 4) * c).sum(1)
        return score.square(), score.abs() > 0.02
    view, row, loss, right = views.search(loss_of, sight, x, y, mark, codes, stages=())
    for m in range(6):
        best = None
        for v in range(1, 44):
            for r in range(5):
                look = torch.full((14,), v)
                a, b = loss_of((sight.on(x[m], look), sight.on(y[m], look), sight.mark_on(mark[m], look)), codes[r].expand(14, -1))
                mine = (float(a.sum()) + views.FAR * (not bool(b.all())), v, r, float(a.sum()), bool(b.all()))
                best = mine if best is None or mine[0] < best[0] else best
        assert (int(view[m]), int(row[m]), bool(right[m])) == (best[1], best[2], best[4]) and abs(float(loss[m]) - best[3]) < 1e-3
    near = views.search(loss_of, sight, x, y, mark, codes, stages=((3, 200), (10, 120)))
    assert (near[3] | ~right).float().mean() >= 0.5                         # narrowing may miss a chance match, not the shape of the answer


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    out = tmp_path_factory.mktemp("rules")
    info = world.split(workers=16)
    rules = [r for v in info["tests"].values() for r in v[:2]]
    kinds = [k for k, v in info["tests"].items() for _ in v[:2]]
    x, y = world.pairs(rules, 28, "small", workers=4)
    info["sizes"], info["support"] = [1, 3, 20], 20
    (out / "rules.json").write_text(json.dumps(info))
    rng = np.random.default_rng(0)
    np.savez(out / "test.npz", x=x, y=y, kinds=np.array(kinds), rules=np.array(rules), **{f"support_{n}": np.stack([[rng.permutation(20)[:n] for _ in range(2)] for _ in rules]) for n in (1, 3, 20)})
    return out


def trained(kind: str, folder, out, monkeypatch, *more) -> Path:
    monkeypatch.setattr(sys, "argv", ["pretrain", "--kind", kind, "--rules", "4", "--world", str(folder), "--out", str(out), "--pairs", "1024", "--steps", "30", "--batch", "32", "--lr", "1e-3", "--warmup", "5",
                                      "--device", "cpu", "--workers", "4", "--no-compile", *more])
    pretrain.main()
    return out


@pytest.mark.parametrize("kind", ("split", "one_code"))
def test_without_views_it_is_the_ladder_of_fewshot(kind, folder, tmp_path, monkeypatch):
    model, _ = fewshot.load(trained(kind, folder, tmp_path / kind, monkeypatch), "cpu")
    tests = fewshot.Tests.saved(folder, torch.device("cpu"))
    torch.manual_seed(3)
    old, _ = fewshot.coded(model, kind, tests, 3, 0.3, 0.1)
    torch.manual_seed(3)
    new, how = views.coded(model, kind, tests, None, {}, 3, 0.3, 0.1)
    for n in tests.supports:
        assert torch.equal(old["ladder"][n], new["ladder with views"][n]) and torch.equal(old["reuse"][n], new["reuse in views"][n])
        assert all(set(h[n].flatten().tolist()) <= {0, 2} for h in how.values())


@pytest.mark.parametrize("kind", tuple(nets.KINDS))
def test_every_learner_answers_with_views(kind, folder, tmp_path, monkeypatch):
    run = trained(kind, folder, tmp_path / kind, monkeypatch, *(["--views"] if kind.endswith("in_context") else []))
    monkeypatch.setattr(sys, "argv", ["views", "--run", str(run), "--world", str(folder), "--device", "cpu", "--fit-steps", "2", "--sizes", "1", "3", "--workers", "4"])
    views.main()
    got = json.loads((run / "views.json").read_text())
    assert set(got["accuracy %"]) == ({"in context, own view", "in context, vote"} if kind.endswith("in_context") else {"reuse in views", "ladder with views"})
    assert all(set(v) == {"1", "3"} for by_group in got["accuracy %"].values() for v in by_group.values())


def test_the_vote_and_the_own_view_of_a_learner_that_copies():
    """A stand-in that answers each new input with itself: in every view the answer taken back is the input, so vote and own view agree."""
    x, _ = world.pairs([rule("largest", "erase")], 9, "copy", workers=2)
    y = x.copy(); y[0, 5:] = 0                                              # the truth of the eight queries: the first four are copies
    tests = fewshot.Tests(x, y, ["new"], {1: np.zeros((1, 1, 1), int)}, 1, torch.device("cpu"))
    got = views.in_context(lambda ex, ey, qx: torch.nn.functional.one_hot(qx, 10).float(), tests, nets.Views(), batch=3)
    assert float(got["in context, vote"][1]) == float(got["in context, own view"][1]) == 0.5


@pytest.mark.parametrize("kind", ("split", "one_code"))
def test_a_code_learner_can_learn_every_rule_in_every_view(kind, folder, tmp_path, monkeypatch):
    run = trained(kind, folder, tmp_path / kind, monkeypatch, "--views")
    model, saved = fewshot.load(run, "cpu")
    table = model.where.table if kind == "split" else model.code.table
    assert saved["codes a rule"] == 44 and len(table) == 4 * 44
    monkeypatch.setattr(sys, "argv", ["fewshot", "--run", str(run), "--world", str(folder), "--device", "cpu", "--fit-steps", "1"])
    fewshot.main()
    monkeypatch.setattr(sys, "argv", ["views", "--run", str(run), "--world", str(folder), "--device", "cpu"])
    with pytest.raises(SystemExit, match="every view"):
        views.main()


def test_the_code_of_a_view_is_trained_on_the_rule_in_that_view(monkeypatch):
    data = type("Data", (), {"device": "cpu", "batch": lambda self, n: (torch.arange(n) % 3, x[:n], y[:n], x[:n] > 4)})()
    torch.manual_seed(0)
    x, y = torch.randint(0, 10, (64, 100)), torch.randint(0, 10, (64, 100))
    seen = {}

    class Watch(nets.Split):
        def __init__(self):
            torch.nn.Module.__init__(self)
            self.where, self.what = (lambda r, noise: seen.update(rule=r) or torch.zeros(len(r), 1)), (lambda r, noise: torch.zeros(len(r), 1))

        def select_loss(self, a, mark, code):
            seen.update(x=a, mark=mark)
            return torch.zeros(len(a)), torch.ones(len(a), dtype=torch.bool)

        def act_loss(self, a, b, mark, code):
            seen.update(y=b)
            return torch.zeros(len(a)), torch.ones(len(a), dtype=torch.bool)
    sight = nets.Views()
    pretrain.step_loss(Watch(), "split", data, 64, 6, 0.0, 0.0, sight)
    view = seen["rule"] % 44
    assert torch.equal(seen["rule"] // 44, torch.arange(64) % 3) and len(view.unique()) > 20
    assert torch.equal(sight.off(seen["x"], view), x) and torch.equal(sight.off(seen["y"], view), y) and torch.equal(sight.mark_off(seen["mark"], view), x > 4)
