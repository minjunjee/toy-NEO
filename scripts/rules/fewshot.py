#!/usr/bin/env python3
"""How well a trained learner (scripts/rules/pretrain.py) takes on the 62 test rules from n example pairs, its weights frozen.

A test rule gives 100 pairs that supports are drawn from and 128 queries (data/rules/test.npz, the same for every learner). For n = 1,
2, 3, 5, 10 and 30 up to three supports are drawn (DRAWS), for n = 100 all pairs are the support. Nothing but the support is used to choose
or fit.

Code learners, in the order a new rule is met:
  reuse   the known rules' codes are run on the support and the one that explains it best (least loss) answers. For `split` the WHERE
          code and the WHAT code are chosen apart, so a WHERE of one rule can meet a WHAT of another.
  ladder  the reused code stands when it reproduces the whole support. Otherwise a new code is found by gradient descent on the
          support's loss plus the loss of the code under a Gaussian fitted to the known codes, from the best known codes and from the
          Gaussian's mean; the start that ends lowest is kept. This is what a learner that tries what it has before making something new
          does, and it is the number to read.
In context: the support is read as examples. Nothing is chosen or fitted.

With --recombined the rules are not the 62 test rules but up to 48 pairings of parts this very learner knows, each known from other
rules and never seen together. The test rules mix two causes, whether the parts are known at all and whether a learner can put known
parts together from a few pairs; these measure the second alone.

    python scripts/rules/fewshot.py --run runs/rules/split_r128_s0
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nets  # noqa: E402
import world  # noqa: E402

CHUNK = 16384
DRAWS = {5: 2, 10: 2, 30: 1, 100: 1}                                     # supports drawn for a size, three where not said: large ones differ little


def tuning_rules(info: dict, count: int, seed: int, each: int = 20) -> dict:
    """Rules for choosing how a code is fitted, none of them a test rule: known ones, known parts in a new pairing, and, while the known
    set does not cover the unreserved WHAT parts yet, rules with a WHAT part it lacks."""
    have = world.known(info, count, seed)
    a, b = {r[0] for r in have}, {r[1] for r in have}
    rest = world.known(info, len(info["pool"]), seed)[max(512, count):]
    return {"tuning: known": have[:each], "tuning: new pairing": [r for r in rest if r[0] in a and r[1] in b][:each], "tuning: new what": [r for r in rest if r[0] in a and r[1] not in b][:each]}


def recombined_rules(info: dict, count: int, seed: int, most: int = 48) -> list:
    """Rules whose WHERE part and WHAT part some known rules have, but no known rule has together. No test rule, no tuning rule."""
    have = world.known(info, count, seed)
    a, b = {r[0] for r in have}, {r[1] for r in have}
    out = set(have) | set(tuning_rules(info, count, seed)["tuning: new pairing"]) | {tuple(r) for rules in info["tests"].values() for r in rules}
    left = [r for r in map(tuple, info["pool"]) if r[0] in a and r[1] in b and r not in out]
    return random.Random(f"recombined/{seed}").sample(left, min(most, len(left)))


class Tests:
    """New rules on the device. The first `pool` pairs of a rule are for supports, the rest are queries."""

    def __init__(self, x, y, kinds, supports: dict, pool: int, device) -> None:
        self.x, self.y = torch.from_numpy(x).to(device).long(), torch.from_numpy(y).to(device).long()
        self.kinds, self.supports = np.asarray(kinds), {n: torch.from_numpy(s[:, : DRAWS.get(n, 3)]).to(device) for n, s in supports.items()}   # n -> (rules, draws, n)
        self.mark = world.observed(self.x.flatten(0, 1), self.y.flatten(0, 1)).view(self.x.shape)
        self.pool, self.rules, self.device = pool, len(self.x), device

    @classmethod
    def saved(cls, folder: Path, device) -> "Tests":
        info = json.loads((folder / "rules.json").read_text())
        with np.load(folder / "test.npz") as f:
            out = cls(f["x"], f["y"], f["kinds"], {n: f[f"support_{n}"] for n in info["sizes"]}, info["support"], device)
            out.names = f["rules"].tolist()                              # (WHERE, WHAT) of each rule, for bounds and reports only
        return out

    @classmethod
    def tuning(cls, folder: Path, count: int, seed: int, device, each: int = 20) -> "Tests":
        """`tuning_rules`, the known ones among them on fresh pairs: fitting must find again what training found."""
        groups = tuning_rules(json.loads((folder / "rules.json").read_text()), count, seed, each)
        rules, kinds = [r for g in groups.values() for r in g], [k for k, g in groups.items() for _ in g]
        x, y = world.pairs(rules, 164, "tuning")
        rng = np.random.default_rng(1)
        return cls(x, y, kinds, {n: np.stack([[rng.permutation(100)[:n] for _ in range(2)] for _ in rules]) for n in (1, 3, 10, 30)}, 100, device)

    @classmethod
    def recombined(cls, folder: Path, count: int, seed: int, device, pool: int = 20) -> "Tests":
        rules = recombined_rules(json.loads((folder / "rules.json").read_text()), count, seed)
        x, y = world.pairs(rules, pool + 128, "recombined")
        rng = np.random.default_rng(2)
        return cls(x, y, ["parts known, pairing new"] * len(rules), {n: np.stack([[rng.permutation(pool)[:n] for _ in range(2)] for _ in rules]) for n in (1, 3, 10)}, pool, device)


def score_known(loss_of, table: torch.Tensor, rules: int, pairs: int, take):
    """Loss (nats) and exactness of every known code on every support pair: (rules, pairs, codes)."""
    codes = len(table)
    index = torch.arange(rules * pairs * codes, device=table.device)
    loss, right = [], []
    for part in index.split(CHUNK):
        row, c = part // codes, part % codes
        a, b = loss_of(take(row // pairs, row % pairs), table[c])
        loss.append(a); right.append(b)
    return torch.cat(loss).view(rules, pairs, codes), torch.cat(right).view(rules, pairs, codes)


def fit(loss_of, take, rule: torch.Tensor, support: torch.Tensor, starts: torch.Tensor, table: torch.Tensor, steps: int, lr: float, prior: float = 1.0, most: int = 16):
    """New codes for m supports: rule (m,), its n pairs (m,n), by descent from each of the `starts` (m,k,size), in units of the known codes'
    spread. The loss is that of the support in nats plus `prior` times the Gaussian's; a step sees at most `most` pairs of a support.
    -> codes (m,size), exact on the whole support (m,)."""
    m, k, size = starts.shape
    n, device = support.shape[1], starts.device
    mean, spread = table.mean(0), table.std(0).clamp(min=1e-3) if len(table) > 1 else torch.full_like(table[0], 0.1)
    u = ((starts.flatten(0, 1) - mean) / spread).requires_grad_(True)
    opt = torch.optim.Adam([u], lr=lr)
    rules, pairs_ = rule.repeat_interleave(k), support.repeat_interleave(k, 0)
    per = min(n, most)

    def descend(columns, scale, learn):
        """Loss of each code on the given columns of its support, and whether all of them are right; with `learn` the gradient is added."""
        width = columns.shape[1]
        owner = torch.arange(len(u), device=device).repeat_interleave(width)
        which = pairs_.gather(1, columns).flatten()
        loss, right = [], []
        for part in torch.arange(len(owner), device=device).split(CHUNK // 2):
            a, b = loss_of(take(rules[owner[part]], which[part]), mean + spread * u[owner[part]])
            if learn:
                (a.sum() * scale).backward()
            loss.append(a.detach().float()); right.append(b)
        return torch.cat(loss).view(-1, width).sum(1), torch.cat(right).view(-1, width).all(1)

    everything = torch.arange(n, device=device).expand(len(u), -1)
    for step in range(steps):
        for g in opt.param_groups:
            g["lr"] = lr * (0.02 + 0.98 * 0.5 * (1 + np.cos(np.pi * step / steps)))
        opt.zero_grad(set_to_none=True)
        descend(everything if n <= per else torch.rand(len(u), n, device=device).argsort(1)[:, :per], n / per, True)
        (0.5 * prior * u.square().sum()).backward()
        opt.step()
    with torch.no_grad():
        total, right = descend(everything, 1.0, False)
        best = (total + 0.5 * prior * u.square().sum(1)).view(m, k).argmin(1)
    at = (torch.arange(m, device=device), best)
    return (mean + spread * u.detach()).view(m, k, size)[at], right.view(m, k)[at]


@torch.no_grad()
def ask(answer, tests: Tests, codes: list[torch.Tensor]) -> torch.Tensor:
    """Share of the queries answered exactly by the codes [(rules, draws, size), ...] -> (rules, draws)."""
    r, d = codes[0].shape[:2]
    q = tests.x.shape[1] - tests.pool
    x, y = tests.x[:, tests.pool:], tests.y[:, tests.pool:]
    right = []
    for part in torch.arange(r * d * q, device=tests.device).split(CHUNK):
        rule, draw, k = part // (d * q), part // q % d, part % q
        right.append((answer(x[rule, k], *(c[rule, draw] for c in codes)) == y[rule, k]).all(-1))
    return torch.cat(right).view(r, d, q).float().mean(2)


def coded(model, kind: str, tests: Tests, steps: int, lr: float, prior: float, keep: dict | None = None, known_starts: int = 1, among: int | None = None) -> tuple[dict, dict]:
    """{method: {n: (rules, draws) share of queries right}} for the code learners, and how often the ladder reused. With `keep` the ladder's
    codes are left in it: {n: {part: (rules, draws, size)}}. With `among` only the first so many known codes are there to be tried."""
    if kind == "split":
        halves = {"where": (model.where.table[:among], lambda b, c: model.select_loss(b[0], b[2], c)), "what": (model.what.table[:among], lambda b, c: model.act_loss(b[0], b[1], b[2], c))}
        answer = lambda x, a, b: model.answer(x, a, b)[0]  # noqa: E731
    else:
        halves = {"code": (model.code.table[:among], lambda b, c: model.loss(b[0], b[1], c))}
        answer = model.answer
    take = lambda rule, k: (tests.x[rule, k], tests.y[rule, k], tests.mark[rule, k])  # noqa: E731
    known = {}
    for name, (table, loss_of) in halves.items():
        with torch.no_grad():
            known[name] = score_known(loss_of, table.detach(), tests.rules, tests.pool, take)
    out, reused = {"reuse": {}, "ladder": {}}, {}
    for n, support in tests.supports.items():
        codes = {"reuse": [], "ladder": []}
        for name, (table, loss_of) in halves.items():
            table = table.detach()
            loss, right = known[name]
            rows = torch.arange(tests.rules, device=tests.device)[:, None, None]
            total, whole = loss[rows, support].sum(2), right[rows, support].all(2)                          # (rules, draws, codes)
            order = total.argsort(-1)
            first = order[..., 0]
            old, solved = table[first], whole.gather(2, first[..., None]).squeeze(2)
            new = old.clone()
            if not solved.all():
                rule, draw = torch.nonzero(~solved, as_tuple=True)
                starts = torch.cat([table[order[rule, draw, : min(known_starts, len(table))]], table.mean(0).expand(len(rule), 1, -1)], dim=1)
                new[rule, draw] = fit(loss_of, take, rule, support[rule, draw], starts, table, steps, lr, prior)[0]
            codes["reuse"].append(old); codes["ladder"].append(new)
            reused.setdefault(name, {})[n] = solved
            if keep is not None:
                keep.setdefault(n, {})[name] = codes["ladder"][-1]
        for method, c in codes.items():
            out[method][n] = ask(answer, tests, c)
    return out, reused


@torch.no_grad()
def in_context(model, tests: Tests, batch: int = 32) -> dict:
    out = {}
    x, y = tests.x[:, tests.pool:], tests.y[:, tests.pool:]
    for n, support in tests.supports.items():
        got = torch.zeros(support.shape[:2], device=tests.device)
        for rule in range(tests.rules):
            for draw in range(support.shape[1]):
                s = support[rule, draw]
                right = [(model(tests.x[rule, s][None], tests.y[rule, s][None], q[None]).argmax(-1)[0] == a).all(-1) for q, a in zip(x[rule].split(batch), y[rule].split(batch))]
                got[rule, draw] = torch.cat(right).float().mean()
        out[n] = got
    return {"in context": out}


def load(run: Path, device):
    saved = torch.load(run / "model.pt", map_location=device, weights_only=False)
    model = nets.build(saved["kind"], len(saved["rules"]) * saved.get("codes a rule", 1)).to(device)
    model.load_state_dict(saved["model"])
    return model.eval().requires_grad_(False), saved


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--world", type=Path, default=Path("data/rules"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--fit-steps", type=int, default=300)
    parser.add_argument("--known-starts", type=int, default=1, help="how many of the best known codes a descent starts from")
    parser.add_argument("--fit-lr", type=float, default=0.3, help="in units of the known codes' spread")
    parser.add_argument("--fit-prior", type=float, default=0.1, help="weight of the Gaussian of the known codes")
    parser.add_argument("--tuning", action="store_true", help="answer the tuning rules instead of the test rules (to choose the options above)")
    parser.add_argument("--recombined", action="store_true", help="answer new pairings of parts this learner knows; writes recombined.json")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    device = torch.device(args.device)
    torch.manual_seed(0); torch.set_float32_matmul_precision("high")
    model, saved = load(args.run, device)
    if device.type == "cuda":                                            # the networks run on millions of grids in chunks of one size
        for net in ("selector", "executor", "net"):
            if hasattr(model, net):
                getattr(model, net).compile(dynamic=True)
    own = (args.world, len(saved["rules"]), saved["args"]["seed"], device)
    tests = Tests.tuning(*own) if args.tuning else Tests.recombined(*own) if args.recombined else Tests.saved(args.world, device)
    kind, started = saved["kind"], time.time()
    with torch.autocast(device.type, dtype=torch.bfloat16):
        got, reused = (in_context(model, tests), {}) if kind.endswith("in_context") else coded(model, kind, tests, args.fit_steps, args.fit_lr, args.fit_prior, known_starts=args.known_starts)
    groups = list(dict.fromkeys(tests.kinds.tolist()))
    pick = {g: torch.from_numpy(tests.kinds == g).to(device) for g in groups}
    table = {method: {g: {str(n): round(100 * float(v[pick[g]].mean()), 2) for n, v in by_n.items()} for g in groups} for method, by_n in got.items()}
    out = {"run": args.run.name, "kind": kind, "known rules": len(saved["rules"]), "seed": saved["args"]["seed"], "seconds": round(time.time() - started),
           "fit": {"steps": args.fit_steps, "lr": args.fit_lr, "prior": args.fit_prior, "known starts": args.known_starts}, "accuracy %": table,
           "per rule %": {m: {str(n): [round(100 * float(a), 1) for a in v.mean(1)] for n, v in by_n.items()} for m, by_n in got.items()},
           "ladder reused the known code %": {name: {g: {str(n): round(100 * float(v[pick[g]].float().mean()), 1) for n, v in by_n.items()} for g in groups} for name, by_n in reused.items()}}
    if args.out or not args.tuning:
        (args.out or args.run / ("recombined.json" if args.recombined else "fewshot.json")).write_text(json.dumps(out | {"rules": tests.rules}))
    print(json.dumps({k: v for k, v in out.items() if k != "per rule %"}, indent=1))


if __name__ == "__main__":
    main()
