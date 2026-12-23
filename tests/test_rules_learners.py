"""The learners of the single-rule world and the way they take on new rules (scripts/rules): each trains and answers on CPU, the pieces
of an answer fit together, and a new code can be found by the descent when it exists."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1] / "scripts" / "rules"
sys.path.insert(0, str(ROOT))
import absorb  # noqa: E402
import fewshot  # noqa: E402
import nets  # noqa: E402
import pretrain  # noqa: E402
import stream  # noqa: E402
import world  # noqa: E402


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


@pytest.mark.parametrize("kind", tuple(nets.KINDS))
def test_a_learner_trains_and_answers_new_rules(kind, folder, tmp_path, monkeypatch):
    run = tmp_path / kind
    monkeypatch.setattr(sys, "argv", ["pretrain", "--kind", kind, "--rules", "4", "--world", str(folder), "--out", str(run), "--pairs", "256", "--steps", "2", "--batch", "16",
                                      "--device", "cpu", "--workers", "4", "--no-compile", "--log-every", "1"])
    pretrain.main()
    monkeypatch.setattr(sys, "argv", ["fewshot", "--run", str(run), "--world", str(folder), "--device", "cpu", "--fit-steps", "2"])
    fewshot.main()
    got = json.loads((run / "fewshot.json").read_text())
    methods = {"in context"} if kind.endswith("in_context") else {"reuse", "ladder"}
    assert set(got["accuracy %"]) == methods
    for by_group in got["accuracy %"].values():
        assert set(by_group) == {"new pairing", "new what", "new where"} and all(set(v) == {"1", "3", "20"} for v in by_group.values())


@pytest.mark.parametrize("kind", ("split", "one_code", "in_context"))
def test_new_rules_are_absorbed_beside_the_known_ones(kind, folder, tmp_path, monkeypatch):
    run = tmp_path / kind
    monkeypatch.setattr(sys, "argv", ["pretrain", "--kind", kind, "--rules", "4", "--world", str(folder), "--out", str(run), "--pairs", "256", "--steps", "1", "--batch", "16",
                                      "--device", "cpu", "--workers", "4", "--no-compile"])
    pretrain.main()
    common = ["--world", str(folder), "--n", "3", "--steps", "2", "--batch", "16", "--memory", "64", "--fit-steps", "2", "--device", "cpu", "--workers", "4"]
    monkeypatch.setattr(sys, "argv", ["absorb", "--run", str(run), *common])
    absorb.main()
    got = json.loads((run / "absorb_n3.json").read_text())
    assert got["known rules"] == 4 and len(got["per rule %"]) == 6 and len(got["known rules exact % before and after"]) == 2
    monkeypatch.setattr(sys, "argv", ["absorb", "--scratch", kind, "--out", str(tmp_path / "scratch"), *common])
    absorb.main()
    assert json.loads((tmp_path / "scratch" / "absorb_n3.json").read_text())["known rules"] == 0


def test_rules_share_the_mean_code_of_the_known_ones_among_them():
    codes = nets.Codes(6, 3)
    old = codes.table.detach().clone()
    codes.share(torch.tensor([0, 1, 0, 2, 1, 2]), 3, first=3)                 # rules 0 to 2 are known; row 2 belongs to new rules alone
    assert codes.table.shape == (3, 3)
    now = codes(torch.arange(6)).detach()
    want = torch.stack([(old[0] + old[2]) / 2, old[1], (old[3] + old[5]) / 2])
    assert torch.allclose(now, want[[0, 1, 0, 2, 1, 2]])
    codes(torch.tensor([3, 5])).sum().backward()
    assert codes.table.grad[2].tolist() == [2, 2, 2] and codes.table.grad[:2].abs().sum() == 0


def test_the_bound_gives_rules_of_one_part_one_code(folder, tmp_path, monkeypatch):
    run = tmp_path / "split"
    small = ["--world", str(folder), "--device", "cpu"]
    monkeypatch.setattr(sys, "argv", ["pretrain", "--kind", "split", "--rules", "4", "--out", str(run), "--pairs", "256", "--steps", "1", "--batch", "16", "--workers", "4", "--no-compile", *small])
    pretrain.main()
    monkeypatch.setattr(sys, "argv", ["fewshot", "--run", str(run), "--fit-steps", "1", *small])
    fewshot.main()
    seen, build = [], absorb.fewshot.load
    monkeypatch.setattr(absorb.fewshot, "load", lambda *a: seen.append(build(*a)) or seen[-1])
    monkeypatch.setattr(sys, "argv", ["absorb", "--run", str(run), "--share-parts", "--n", "3", "--steps", "2", "--batch", "16", "--memory", "64", "--fit-steps", "2", "--workers", "4", *small])
    absorb.main()
    got = json.loads((run / "shared_n3.json").read_text())
    assert not (run / "absorb_n3.json").exists() and len(got["per rule %"]) == 6
    model, saved = seen[0]
    everyone = [tuple(r) for r in saved["rules"]] + [tuple(r) for r in np.load(folder / "test.npz")["rules"].tolist()]
    for side, codes in enumerate((model.where, model.what)):
        assert len(codes.table) == len({r[side] for r in everyone})
        assert all((codes.which[i] == codes.which[j]) == (a[side] == b[side]) for i, a in enumerate(everyone) for j, b in enumerate(everyone))


def test_a_mixed_batch_is_half_new_and_numbers_the_new_rules_after_the_known(folder):
    info = json.loads((folder / "rules.json").read_text())
    memory = pretrain.Known(world.known(info, 4, 0), 8, "memory", "cpu", workers=2)
    x = torch.arange(6).view(3, 2, 1).expand(3, 2, 100) % 10
    data = absorb.Mixed(x, x, x > 0, memory)
    rule, bx, _, _ = data.batch(40)
    assert (rule[:20] >= 4).all() and (rule[:20] < 7).all() and (rule[20:] < 4).all()
    assert all(bx[i, 0] in x[rule[i] - 4, :, 0] for i in range(20))
    ex, _, qx, _ = absorb.Mixed(x, x, x > 0, None).groups(16, 6)
    assert ex.shape[1] == 1 and qx.shape[1] == 1 and (ex[:, 0, 0] != qx[:, 0, 0]).all() and (ex[:, 0, 0] // 2 == qx[:, 0, 0] // 2).all()


class Oracle(torch.nn.Module):
    """Stands in for a network of `Split`: says exactly what it is told."""

    def __init__(self, table):
        super().__init__()
        self.answers = table

    def forward(self, grid, code):
        return torch.stack([self.answers[bytes(g.to(torch.uint8).tolist())] for g in grid])


def test_split_answer_is_the_output_when_its_parts_are_right(folder):
    x, y = (torch.from_numpy(a).long().flatten(0, 1) for a in world.pairs(world.known(json.loads((folder / "rules.json").read_text()), 40, 0), 4, "parts", workers=4))
    mark = world.observed(x, y)
    model = nets.Split(1)
    model.selector = Oracle({bytes(g.to(torch.uint8).tolist()): (m.float() * 2 - 1)[:, None] for g, m in zip(x, mark)})
    want = torch.where(nets.still(x, mark), torch.zeros_like(y), y)
    model.executor = Oracle({bytes(g.to(torch.uint8).tolist()): torch.nn.functional.one_hot(w, 10).float() for g, w in zip(nets.selected(x, mark), want)})
    out, said = model.answer(x, None, None)
    assert (out == y).all() and (said == mark).all()
    assert model.select_loss(x, mark, None)[1].all() and model.act_loss(x, y, mark, None)[1].all()


def test_in_context_does_not_mind_the_order_of_examples():
    torch.manual_seed(0)
    model = nets.InContext(d=32, heads=2, reading=1, answering=1).eval()
    ex, ey, q = (torch.randint(0, 10, (2, n, 100)) for n in (5, 5, 3))
    turn = torch.tensor([3, 0, 4, 1, 2])
    with torch.no_grad():
        assert torch.allclose(model(ex, ey, q), model(ex[:, turn], ey[:, turn], q), atol=1e-5)


def test_divided_reading_puts_its_two_halves_together(folder):
    rules = world.known(json.loads((folder / "rules.json").read_text()), 3, 0)
    x, y = (torch.from_numpy(a).long() for a in world.pairs(rules, 7, "divided", workers=2))
    mark, asked = world.observed(x, y), {}
    model = nets.SplitInContext()

    def selector(ex, shown, qx):
        asked["marks"] = shown
        return torch.where(world.observed(qx, y[:, 3:]), 5.0, -5.0)[..., None]

    def executor(before, after, chosen):
        asked.update(before=before, after=after, chosen=chosen)
        want = torch.where(nets.still(x[:, 3:], mark[:, 3:]), 0, y[:, 3:])
        return 40.0 * torch.nn.functional.one_hot(want, 10)
    del model.selector, model.executor
    model.selector, model.executor = selector, executor
    assert torch.equal(model(x[:, :3], y[:, :3], x[:, 3:]).argmax(-1), y[:, 3:])
    assert torch.equal(asked["marks"], mark[:, :3].long()) and torch.equal(asked["chosen"], torch.where(mark[:, 3:], x[:, 3:], 0))
    assert torch.equal(asked["before"], torch.where(mark[:, :3], x[:, :3], 0)) and (asked["after"][nets.still(x[:, :3], mark[:, :3])] == 0).all()


def test_fit_finds_a_code_that_exists():
    """A made-up loss whose best code is known: the descent must reach it from the known codes' mean, for one pair and for many."""
    torch.manual_seed(0)
    table = torch.randn(50, 8) * 0.3 + 1.0
    truth = torch.randn(3, 8) * 0.3 + 1.0                                       # three rules, one best code each
    loss_of = lambda rule, code: (50 * (code - truth[rule]).square().sum(1), (code - truth[rule]).abs().amax(1) < 0.1)  # noqa: E731
    take = lambda rule, k: rule  # noqa: E731
    for n in (1, 40):
        rule = torch.tensor([2, 0, 1, 1])
        support = torch.stack([torch.randperm(64)[:n] for _ in rule])
        starts = torch.stack([table.mean(0).expand(4, -1), table[:4]], dim=1)
        code, right = fewshot.fit(loss_of, take, rule, support, starts, table, 200, 0.1, prior=0.01)
        assert code.shape == (4, 8) and right.all()
        assert (code - truth[rule]).abs().max() < 0.1


def test_score_known_is_the_loss_of_each_pair_under_each_code():
    loss_of = lambda b, code: (b[0] * 100.0 + b[1] * 10.0 + code[:, 0], (b[0] + b[1]) % 2 == 0)  # noqa: E731
    table = torch.tensor([[1.0], [2.0], [3.0]])
    loss, right = fewshot.score_known(loss_of, table, 4, 5, lambda rule, k: (rule, k))
    assert loss.shape == (4, 5, 3) and loss[2, 3, 1] == 232.0 and loss[0, 4, 2] == 43.0 and right[1, 3].all() and not right[1, 2].any()


def test_tuning_rules_are_neither_known_nor_test_rules(folder):
    info = json.loads((folder / "rules.json").read_text())
    tests = fewshot.Tests.tuning(folder, 32, 0, "cpu", each=3)
    assert set(tests.kinds) == {"tuning: known", "tuning: new pairing", "tuning: new what"} and tests.x.shape == (9, 164, 100)
    rest = set(world.known(info, len(info["pool"]), 0)[512:])
    assert not rest & {tuple(r) for v in info["tests"].values() for r in v} and not rest & set(world.known(info, 512, 0))


def test_recombined_rules_pair_known_parts_that_never_met(folder):
    info = json.loads((folder / "rules.json").read_text())
    tests = {tuple(r) for rules in info["tests"].values() for r in rules}
    for count, seed in ((8, 0), (32, 1), (512, 2)):
        have = set(world.known(info, count, seed))
        rules = fewshot.recombined_rules(info, count, seed)
        assert 0 < len(rules) == len(set(rules)) <= 48 and not set(rules) & (have | tests)
        assert not set(rules) & set(fewshot.tuning_rules(info, count, seed)["tuning: new pairing"])
        assert all(a in {r[0] for r in have} and b in {r[1] for r in have} for a, b in rules)


def test_store_draws_each_rule_from_its_own_pairs():
    store = stream.Store("cpu")
    pair = lambda v, n: (torch.full((n, 100), v), torch.full((n, 100), v), torch.zeros(n, 100, dtype=torch.bool))  # noqa: E731
    store.add(*pair(1, 5), torch.tensor([5]))
    x, y, m = (torch.cat(p) for p in zip(pair(2, 1), pair(3, 7)))
    store.add(x, y, m, torch.tensor([1, 7]))
    rule, x, y, _ = store.take(torch.tensor([0, 1, 2] * 200))
    assert (x[:, 0] == rule + 1).all() and (y == x).all()
    rule, x, _, _ = stream.Night(store, 1).batch(100)
    assert (rule[:50] >= 1).all() and (rule[50:] == 0).all() and (x[:, 0] == rule + 1).all()
    rule, x, _, _ = stream.Night(store, 1, even=True).batch(6000)
    assert (x[:, 0] == rule + 1).all() and (rule.bincount(minlength=3) > 1800).all()


@pytest.mark.parametrize("sleep", (True, False))
def test_a_stream_runs_and_keeps_the_weights_when_awake_only(sleep, folder, tmp_path, monkeypatch):
    run = tmp_path / "start"
    monkeypatch.setattr(sys, "argv", ["pretrain", "--kind", "split", "--rules", "4", "--world", str(folder), "--out", str(run), "--pairs", "256", "--steps", "1", "--batch", "16",
                                      "--device", "cpu", "--workers", "4", "--no-compile"])
    pretrain.main()
    monkeypatch.setattr(stream, "SCHEDULES", {"shrinking": [4, 2]})
    monkeypatch.setattr(sys, "argv", ["stream", "--seed", "0", "--schedule", "shrinking", "--start", str(run), "--world", str(folder), "--out", str(tmp_path / "s"), "--upto", "6", "9",
                                      "--steps", "2", "--batch", "16", "--dreams", "4", "--first", "64", "--fit-steps", "1", "--device", "cpu", "--workers", "4", *(["--sleep"] if sleep else [])])
    stream.main()
    rows = json.loads((tmp_path / "s" / "stream.json").read_text())["rows"]
    assert [r["rules met"] for r in rows] == [4, 6, 9] and len(rows[2]["rules by the stage they came in %"]) == 3
    a, b = (torch.load(p / "model.pt", weights_only=False)["model"] for p in (run, tmp_path / "s"))
    same = all((a[k] == b[k]).all() for k in a if not k.endswith("table"))
    assert b["where.table"].shape[0] == 9 and (b["what.table"][:4] == a["what.table"]).all() == (not sleep) and same == (not sleep)


@pytest.mark.parametrize("rounds", (1, 2))
def test_at_once_every_rule_is_tried_with_the_codes_from_before_alone(rounds, folder, tmp_path, monkeypatch):
    run = tmp_path / "start"
    monkeypatch.setattr(sys, "argv", ["pretrain", "--kind", "split", "--rules", "4", "--world", str(folder), "--out", str(run), "--pairs", "256", "--steps", "1", "--batch", "16",
                                      "--device", "cpu", "--workers", "4", "--no-compile"])
    pretrain.main()
    monkeypatch.setattr(stream, "SCHEDULES", {"shrinking": [4, 2]})
    seen, coded = [], fewshot.coded
    monkeypatch.setattr(fewshot, "coded", lambda model, kind, tests, *a, **k: seen.append((k.get("among"), tests.rules, sorted(tests.supports))) or coded(model, kind, tests, *a, **k))
    monkeypatch.setattr(sys, "argv", ["stream", "--seed", "0", "--schedule", "shrinking", "--sleep", "--at-once", "--rounds", str(rounds), "--start", str(run), "--world", str(folder), "--out", str(tmp_path / "s"), "--upto", "6", "9",
                                      "--steps", "2", "--batch", "16", "--dreams", "4", "--first", "64", "--fit-steps", "1", "--device", "cpu", "--workers", "4"])
    stream.main()
    d = json.loads((tmp_path / "s" / "stream.json").read_text())
    assert d["at once"] and [r["rules met"] for r in d["rows"]] == [4] + [9] * rounds and d["rows"][-1]["new rules"] == 5 and d["rows"][-1]["pairs a new rule"] == [4, 2]
    assert len(d["rows"][-1]["rules by the stage they came in %"]) == 3
    waking = [s for s in seen if s[1] in (2, 3)]                             # not the test rules: the first time with the 4 codes known before, then with all
    assert waking == [(4, 2, [4]), (4, 3, [2])] + [(None, 2, [4]), (None, 3, [2])] * (rounds - 1)
    saved = torch.load(tmp_path / "s" / "model.pt", weights_only=False)
    assert saved["model"]["where.table"].shape[0] == saved["model"]["what.table"].shape[0] == len(saved["rules"]) == 9


def test_dreams_are_what_the_codes_do_and_only_for_rules_that_hold(folder):
    x, y = (torch.from_numpy(a).long() for a in world.pairs(world.known(json.loads((folder / "rules.json").read_text()), 3, 0), 2, "dream", workers=2))
    store = stream.Store("cpu")
    store.add(x[0], y[0], world.observed(x[0], y[0]), torch.tensor([2]))

    erase = lambda grid, rule: (torch.zeros_like(grid), grid != 0)          # noqa: E731  stands in for the codes: rubs out everything
    dx, dy, dm, count = stream.dream(erase, torch.tensor([True, False]), store, x[1:], y[1:], world.observed(x[1:], y[1:]), 5)
    assert count.tolist() == [7, 2] and (dy[2:7] == 0).all() and (dm[2:7] == (dx[2:7] != 0)).all() and (dx[7:] == x[2]).all()


def test_a_stream_with_views_runs_and_keeps_a_view_a_rule(folder, tmp_path, monkeypatch):
    run = tmp_path / "start"
    monkeypatch.setattr(sys, "argv", ["pretrain", "--kind", "split", "--rules", "4", "--world", str(folder), "--out", str(run), "--pairs", "256", "--steps", "20", "--batch", "32", "--lr", "1e-3", "--warmup", "4",
                                      "--device", "cpu", "--workers", "4", "--no-compile"])
    pretrain.main()
    monkeypatch.setattr(stream, "SCHEDULES", {"shrinking": [4, 2]})
    monkeypatch.setattr(sys, "argv", ["stream", "--seed", "0", "--schedule", "shrinking", "--sleep", "--views", "--start", str(run), "--world", str(folder), "--out", str(tmp_path / "s"), "--upto", "6", "9",
                                      "--steps", "2", "--batch", "16", "--dreams", "4", "--first", "64", "--fit-steps", "1", "--sizes", "1", "3", "--device", "cpu", "--workers", "4"])
    stream.main()
    d, saved = json.loads((tmp_path / "s" / "stream.json").read_text()), torch.load(tmp_path / "s" / "model.pt", weights_only=False)
    assert d["views"] and [r["rules met"] for r in d["rows"]] == [4, 6, 9] and all(len(r["rules with a code in another view %, where and what"]) == 2 for r in d["rows"][1:])
    assert [len(v) for v in saved["views"]] == [9, 9] and all((v[:4] == 0).all() and v.max() < 44 for v in saved["views"])


def test_a_sleep_in_the_plain_view_is_the_sleep_without_views():
    model, store, sight = nets.Split(3), stream.Store("cpu"), nets.Views()
    x = torch.randint(0, 10, (12, 100))
    store.add(x, x.flip(1), x > 5, torch.tensor([4, 4, 4]))
    night, plain, losses = stream.Night(store, 1), [torch.zeros(3, dtype=torch.long)] * 2, []
    for f in (lambda: pretrain.step_loss(model, "split", night, 16, 6, 0.1, 1e-3)[0], lambda: stream.viewed_loss(model, night, 16, 0.1, 1e-3, sight, plain)):
        torch.manual_seed(0)
        losses.append(f())
    assert torch.equal(*losses)
    shown = stream.Shown(store, sight, torch.tensor([0, 4, 20])).take(torch.tensor([0, 1, 2]), torch.tensor([1, 6, 3]))
    at = torch.tensor([1, 4 + 2, 8 + 3])
    assert torch.equal(sight.off(shown[0], torch.tensor([0, 4, 20])), x[at]) and torch.equal(sight.mark_off(shown[2], torch.tensor([0, 4, 20])), (x > 5)[at])


def test_a_stream_replays_no_more_than_its_start_has_seen(folder, tmp_path, monkeypatch):
    run = tmp_path / "start"
    monkeypatch.setattr(sys, "argv", ["pretrain", "--kind", "split", "--rules", "4", "--world", str(folder), "--out", str(run), "--pairs", "256", "--steps", "1", "--batch", "16",
                                      "--device", "cpu", "--workers", "4", "--no-compile"])
    pretrain.main()
    monkeypatch.setattr(sys, "argv", ["stream", "--seed", "0", "--schedule", "three", "--first", "65", "--start", str(run), "--world", str(folder), "--out", str(tmp_path / "s"), "--device", "cpu", "--workers", "4"])
    with pytest.raises(SystemExit, match="--first"):
        stream.main()
