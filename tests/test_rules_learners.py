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
    methods = {"in context"} if kind == "in_context" else {"reuse", "ladder"}
    assert set(got["accuracy %"]) == methods
    for by_group in got["accuracy %"].values():
        assert set(by_group) == {"new pairing", "new what", "new where"} and all(set(v) == {"1", "3", "20"} for v in by_group.values())


@pytest.mark.parametrize("kind", tuple(nets.KINDS))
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
