"""Checks of the parts of model.py and train.py that a training run would not show. CPU, no trained model.

    python code/check_model.py
"""
import json
import time

import numpy as np
import torch

import parts
from model import ARMS, HALF, Keys, Learner, Rows, nets, size
from train import Lender

torch.manual_seed(0)
# 1. the books: 30 planted groups are found again; more groups than room are joined; groups nearer than the noise become one
centres = torch.randn(30, HALF) * 0.6
belongs = torch.randint(30, (512,))
book = Rows(512, HALF, 32)
book.table.data = centres[belongs] + 0.03 * torch.randn(512, HALF)
t = time.time(); found = book.settle(0.1); t = time.time() - t
same = (book.entry[:, None] == book.entry[None]) == (belongs[:, None] == belongs[None])
assert found == len(belongs.unique()) and same.all(), found
print(f"books: {found} planted groups found again, {t:.2f} s")
small = Rows(512, HALF, 8); small.table.data = book.table.data.clone(); assert small.settle(0.1) == 8
one = Rows(512, HALF, 32); one.table.data = 0.01 * torch.randn(512, HALF); assert one.settle(0.1) == 1
z = book(torch.arange(4)); assert torch.allclose(z, book.book[book.entry[:4]])
z.sum().backward(); assert (book.table.grad[:4] == 1).all() and (book.table.grad[4:] == 0).all()
print("books: at most 8 of 8, one of one; a use reads its entry and the gradient reaches the use's own vector")
# 2. same size, and what shares what
folder = parts.DATA / "acts_s0"
rules = [tuple(r) for r in json.loads((folder / "tests.json").read_text())["rules"]]
print("parameters, books in:", {f"{a}/{r}": size(Learner(a, 512, r)) for a in ARMS for r in ("look", "plain")}, "old report:", 6381003)
x = torch.from_numpy(np.load(folder / "train_x.npy", mmap_mode="r")[:64, 0].copy()).long()
y = torch.from_numpy(np.load(folder / "train_y.npy", mmap_mode="r")[:64, 0].copy()).long()
from parts import world  # noqa: E402
mark = world.observed(x, y)
rule = torch.arange(64)
for arm in ARMS:
    model = Learner(arm, 512)
    torch.nn.init.normal_(model.executor.gate.weight, std=0.1)           # these start at zero, which would hide the gradient behind them
    for m in model.modules():
        if isinstance(m, nets.Block):
            torch.nn.init.normal_(m.modulate.weight, std=0.01)
    where, what = model.where_code(rule), model.what_code(rule, rule)
    a, _ = model.select_loss(x, mark, where); b, _ = model.act_loss(x, y, mark, what)
    parameters = dict(model.named_parameters())
    for p, target in enumerate((a.sum(), b.sum())):
        grads = torch.autograd.grad(target, list(parameters.values()), retain_graph=True, allow_unused=True)
        if p == 0:
            by_select = {n for n, g in zip(parameters, grads) if g is not None and g.abs().sum() > 0}
        else:
            by_act = {n for n, g in zip(parameters, grads) if g is not None and g.abs().sum() > 0}
    both = sorted(by_select & by_act)
    assert not set(parameters) - by_select - by_act, set(parameters) - by_select - by_act
    print(f"{arm}: selector and executor both train {both}")
# 3. a code of the attribute alone moves only what Look reads: same act, other attribute -> other drawing; attribute at zero -> no field, no pointer
model = Learner("C", 512); torch.nn.init.normal_(model.executor.gate.weight, std=0.1)
code = model.what_code(rule, rule); blank = code.clone(); blank[:, HALF:] = 0
body = model.executor.body
assert torch.allclose(model.drawing(x, blank), body(x, blank[:, :HALF]), atol=1e-4) and not torch.allclose(model.drawing(x, code), model.drawing(x, blank), atol=1e-4)
print("attribute left out (zeros): the executor is the plain one that sees the act alone")
# 4. what is lent: value partners share the value and not the act, act partners the act and not the value; the share of lent rows
for where_too in (False, True):
    value, act, select = parts.partners(rules, where_too)
    names = [parts.WHAT_PARTS[b] for _, b in rules] + ([parts.WHERE_PARTS[a] for a, _ in rules] if where_too else [])
    assert all(names[j][1] == names[i][1] and names[j][0] != names[i][0] for i, l in enumerate(value) for j in l)
    assert all(names[j][0] == names[i][0] and names[j][1] != names[i][1] for i, l in enumerate(act) for j in l)
    use = torch.randint(512, (200000,)); drawn = Lender(value, "cpu").draw(use, use, 1 / 3)
    has = torch.tensor([bool(l) for l in value])[use]
    print(f"lent, where halves {'in' if where_too else 'out'}: {float((drawn != use)[has].float().mean()):.3f} of the uses that have a partner, {float((drawn != use)[~has].float().sum()):.0f} of the others; "
          f"values that are told: {len({names[i][1] for i, l in enumerate(value) if l})}, acts that are told: {len({names[i][0] for i, l in enumerate(act) if l})}")
