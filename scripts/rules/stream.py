#!/usr/bin/env python3
"""A stream of rules met with fewer and fewer pairs, with or without sleep between the stages.

The learner starts as the `split` model that knows 32 rules (scripts/rules/pretrain.py). Four stages each double the rules it has met: 32,
64, 128 and 256 new ones, the next rules of the same seeded order, so after a stage it has met exactly the known set of the models trained
at once on 64 .. 512 rules. A schedule says how many pairs a new rule of each stage comes with:

  shrinking  100, 30, 10, 3      many while little is known, as few as an ARC task shows at the end (7,168 pairs in all)
  flat       15, 15, 15, 15      as many pairs in all (7,200), spread evenly
  three      3, 3, 3, 3          never more than an ARC task shows (1,440)

A stage. Awake, weights frozen: every new rule gets its codes from its pairs by the ladder of scripts/rules/fewshot.py (a known code if one
reproduces them all, otherwise a fitted one). Asleep (--sleep): all weights and codes are trained on the stage's pairs (half of a batch)
and on the pairs of every rule met before (the other half; a rule is replayed from the pairs it came with, the first 32 from 1,024 each).
For a rule whose codes reproduce all its pairs, `--dreams` more pairs are made before the sleep by running those codes on inputs of other
rules, so that a rule met three times is not rehearsed on three pairs alone. The sleep is kept only when the rules known before lose at most
two points, measured on held pairs that no training sees; otherwise the weights from before it come back and only the codes stay.

With --at-once the same rules with the same pairs all come in one stage and one sleep, with as many updates as the sleeps of all stages
together and every rule as likely in a batch as another: what the order of the stream is worth, the data being equal. With --rounds 4 this
is cut into four: after a sleep all these rules are met again with the same pairs, now with the weights and codes the sleep left, and slept
on again, the updates in all being the same. That is as many wakings and sleeps as the stream has, without its order.

With --views a new rule's codes are looked for by the ladder of scripts/rules/views.py: a known code may be used in another view of the
grid, and the rule keeps the view its WHERE code and its WHAT code were found in. In a sleep each half then sees the rule's pairs in that
view, so what comes in a mirror trains the code it mirrors.

Measured after every stage: the new rules on 64 fresh pairs each, right after waking up to them and after the sleep; all rules met before;
and the 62 test rules, never met, from --sizes pairs.

    python scripts/rules/stream.py --seed 0 --schedule shrinking --sleep --out runs/rules/stream_shrinking_sleep_s0
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fewshot  # noqa: E402
import nets  # noqa: E402
import pretrain  # noqa: E402
import views  # noqa: E402
import world  # noqa: E402

UPTO = [64, 128, 256, 512]
SCHEDULES = {"shrinking": [100, 30, 10, 3], "flat": [15, 15, 15, 15], "three": [3, 3, 3, 3]}


class Store:
    """Pairs of rules, a different number for each. Rules are numbered in the order they are added."""

    def __init__(self, device) -> None:
        self.x = self.y = torch.empty(0, 100, dtype=torch.uint8, device=device)
        self.mark = torch.empty(0, 100, dtype=torch.bool, device=device)
        self.first, self.count, self.device = torch.empty(0, dtype=torch.long, device=device), torch.empty(0, dtype=torch.long, device=device), device

    def add(self, x, y, mark, count) -> None:
        """Pairs of new rules laid end to end, `count` (rules,) of each."""
        ends = count.cumsum(0)
        self.first = torch.cat([self.first, len(self.x) + ends - count])
        self.count = torch.cat([self.count, count])
        self.x, self.y, self.mark = torch.cat([self.x, x.to(torch.uint8)]), torch.cat([self.y, y.to(torch.uint8)]), torch.cat([self.mark, mark])

    def take(self, rule):
        k = self.first[rule] + (torch.rand(len(rule), device=self.device) * self.count[rule]).long().minimum(self.count[rule] - 1)
        return rule, self.x[k].long(), self.y[k].long(), self.mark[k]


class Night:
    """What a sleep is trained on: half of a batch from the stage's rules, half from the rules met before, a rule as likely as another in
    its half. With `even` a rule is as likely as any other."""

    def __init__(self, store: Store, old: int, even: bool = False) -> None:
        self.store, self.old, self.even, self.device = store, old, even, store.device

    def batch(self, n: int):
        if self.even:
            return self.store.take(torch.randint(len(self.store.count), (n,), device=self.device))
        half = n // 2
        new = torch.randint(self.old, len(self.store.count), (half,), device=self.device)
        return self.store.take(torch.cat([new, torch.randint(self.old, (n - half,), device=self.device)]))


class Shown:
    """The stored pairs of the rules met, each rule's in the view one half of the model knows it in (for views.distinct)."""

    def __init__(self, store: Store, sight: nets.Views, view) -> None:
        self.store, self.sight, self.view = store, sight, view

    def take(self, rule, k):
        at = self.store.first[rule] + k % self.store.count[rule]
        x, y, mark, v = self.store.x[at].long(), self.store.y[at].long(), self.store.mark[at], self.view[rule]
        return self.sight.on(x, v), self.sight.on(y, v), self.sight.mark_on(mark, v)


def viewed_loss(model, night, batch: int, noise: float, prior: float, sight: nets.Views, seen):
    """pretrain.step_loss for `split`, each half of the model seeing a rule's pairs in the view it knows the rule in."""
    rule, x, y, mark = night.batch(batch)
    where, what, (a, b) = model.where(rule, noise), model.what(rule, noise), (v[rule] for v in seen)
    pick = model.select_loss(sight.on(x, a), sight.mark_on(mark, a), where)[0]
    draw = model.act_loss(sight.on(x, b), sight.on(y, b), sight.mark_on(mark, b), what)[0]
    return (pick.mean() + draw.mean()) / nets.CELLS + prior * (where.square().mean() + what.square().mean())


@torch.no_grad()
def dream(answer, exact, store: Store, x, y, mark, wanted: int, tries: int = 4):
    """The stage's own pairs (rules, n, 100) plus, for every rule whose codes reproduce all of them, up to `wanted` pairs made by running
    the codes on stored inputs of other rules: `answer` (x, rule of the stage) gives the output and the mark. A made pair counts only when
    the rule changed something. -> pairs laid end to end, count."""
    rules, n = x.shape[:2]
    xs, ys, marks, counts = [], [], [], []
    for r in range(rules):
        parts = [(x[r], y[r], mark[r])]
        if wanted and exact[r]:
            q = store.x[torch.randint(len(store.x), (wanted * tries,), device=store.device)].long()
            out, said = answer(q, torch.full((len(q),), r, device=store.device))
            good = torch.nonzero(said.any(1) & (out != q).any(1)).flatten()[:wanted]
            parts.append((q[good], out[good], said[good]))
        xs.append(torch.cat([p[0] for p in parts])); ys.append(torch.cat([p[1] for p in parts])); marks.append(torch.cat([p[2] for p in parts]))
        counts.append(len(xs[-1]))
    return torch.cat(xs), torch.cat(ys), torch.cat(marks), torch.tensor(counts, device=store.device)


@torch.no_grad()
def exact_by_rule(model, x, y, first: int = 0, sight: nets.Views | None = None, seen=None) -> torch.Tensor:
    """(rules, m, 100) held pairs of rules numbered from `first`, answered with the rules' own codes, in the rules' own views when there
    are any -> share right a rule."""
    rules, m = x.shape[:2]
    rule = torch.arange(first, first + rules, device=x.device).repeat_interleave(m)
    right = []
    for part in torch.arange(len(rule), device=x.device).split(fewshot.CHUNK):
        codes = model.where(rule[part]), model.what(rule[part])
        out = model.answer(x.flatten(0, 1)[part].long(), *codes)[0] if sight is None else views.answer(model, "split", sight, x.flatten(0, 1)[part].long(), *codes, *(v[rule[part]] for v in seen))
        right.append((out == y.flatten(0, 1)[part].long()).all(-1))
    return torch.cat(right).view(rules, m).float().mean(1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--schedule", choices=tuple(SCHEDULES), default="flat")
    parser.add_argument("--each", type=int, help="pairs of every new rule, whatever the stage, in place of the schedule's")
    parser.add_argument("--sleep", action="store_true")
    parser.add_argument("--at-once", action="store_true", help="every rule in one stage")
    parser.add_argument("--rounds", type=int, default=1, help="with --at-once: times the rules are met and slept on")
    parser.add_argument("--views", action="store_true", help="a known code may be used in another view of the grid")
    parser.add_argument("--start", type=Path, help="the 32-rule run; runs/rules/split_r32_s<seed> when not given")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--world", type=Path, default=Path("data/rules"))
    parser.add_argument("--upto", type=int, nargs="+", default=UPTO)
    parser.add_argument("--steps", type=int, default=3000, help="updates of a sleep")
    parser.add_argument("--batch", type=int, default=512)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--dreams", type=int, default=64)
    parser.add_argument("--first", type=int, default=1024, help="pairs of each of the first rules kept for replay; not more than the start was trained on")
    parser.add_argument("--allowed", type=float, default=2.0, help="points the rules met before may lose in a sleep")
    parser.add_argument("--fit-steps", type=int, default=300)
    parser.add_argument("--sizes", type=int, nargs="+", default=[1, 3, 10], help="pairs the 62 test rules are tried from after every stage")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--workers", type=int, default=32)
    args = parser.parse_args()
    device = torch.device(args.device)
    if args.views and args.at_once:
        raise SystemExit("--views goes with the stream, not with --at-once")
    torch.manual_seed(args.seed); torch.set_float32_matmul_precision("high")
    model, saved = fewshot.load(args.start or Path(f"runs/rules/split_r32_s{args.seed}"), device)
    if saved["kind"] != "split" or saved["args"]["seed"] != args.seed:
        raise SystemExit("the stream starts from the split model of the same seed")
    if args.first > saved["args"]["pairs"] // len(saved["rules"]):
        raise SystemExit("the start has not seen that many pairs a rule: give --first")
    info = json.loads((args.world / "rules.json").read_text())
    start = len(saved["rules"])
    order = world.known(info, args.upto[-1], args.seed)
    assert order[:start] == [tuple(r) for r in saved["rules"]]
    if device.type == "cuda":
        for net in ("selector", "executor"):
            getattr(model, net).compile(dynamic=True)
    autocast = lambda: torch.autocast(device.type, dtype=torch.bfloat16)  # noqa: E731
    pairs = [args.each] * len(args.upto) if args.each else SCHEDULES[args.schedule]
    tests = fewshot.Tests.saved(args.world, device)
    tests.supports = {n: s for n, s in tests.supports.items() if n in args.sizes}
    groups = list(dict.fromkeys(tests.kinds.tolist()))

    first = pretrain.Known(order[:start], args.first, f"known/{args.seed}", device, args.workers)

    def begun() -> Store:
        store = Store(device)
        store.add(first.x.flatten(0, 1), first.y.flatten(0, 1), first.mark.flatten(0, 1), torch.full((start,), first.m, device=device))
        return store

    store = begun()
    hx, hy = world.pairs(order, 128, f"held/{args.seed}", workers=args.workers)          # 64 pairs to judge a sleep, 64 to report
    hx, hy = torch.from_numpy(hx).to(device), torch.from_numpy(hy).to(device)

    sight = nets.Views(device) if args.views else None
    seen = [torch.zeros(start, dtype=torch.long, device=device) for _ in range(2)]       # with --views: the view of each rule met, for WHERE and WHAT

    def groups_now() -> dict:
        """The rows of the codes that differ in what they do."""
        return {name: views.distinct(loss_of, table, Shown(store, sight, v))[0] for (name, (table, loss_of)), v in zip(views.halves_of(model, "split").items(), seen)}

    def report_tests() -> dict:
        with autocast():
            if args.views:
                got, _ = views.coded(model, "split", tests, sight, groups_now(), args.fit_steps, 0.3, 0.1)
                got = {"reuse": got["reuse in views"], "ladder": got["ladder with views"]}
            else:
                got, _ = fewshot.coded(model, "split", tests, args.fit_steps, 0.3, 0.1)
        return {m: {g: {str(n): round(100 * float(v[torch.from_numpy(tests.kinds == g).to(device)].mean()), 2) for n, v in by_n.items()} for g in groups} for m, by_n in got.items()}

    args.out.mkdir(parents=True, exist_ok=True)
    rows = [{"stage": 0, "rules met": start, "test rules %": report_tests()}]
    print(json.dumps({"stage": 0, "test rules, 3 pairs": {g: rows[0]["test rules %"]["ladder"][g].get("3") for g in groups}}), flush=True)
    met, started = start, time.time()
    plan = list(zip(args.upto, pairs))                                    # the rules met up to here come with n pairs each
    stages = [plan] * args.rounds if args.at_once else [[b] for b in plan]
    for stage, blocks in enumerate(stages, start=1):
        again = args.at_once and stage > 1                                # the same rules once more: their pairs and dreams are laid out anew
        begin, parts = start if again else met, []                        # the rules met before the stage; what is measured on each block
        if again:
            store, met = begun(), start
        for upto, n in blocks:
            rules = order[met:upto]
            x, y = world.pairs(rules, n, f"stream/{args.seed}", workers=args.workers)
            new = fewshot.Tests(np.concatenate([x, hx[met:upto, 64:].cpu().numpy()], 1), np.concatenate([y, hy[met:upto, 64:].cpu().numpy()], 1), ["new"] * len(rules),
                                {n: np.arange(n)[None, None].repeat(len(rules), 0)}, n, device)
            codes = {}
            with autocast():
                if args.views:
                    got, how = views.coded(model, "split", new, sight, groups_now(), args.fit_steps, 0.3, 0.1, keep=codes)
                    got, reused = {"reuse": got["reuse in views"], "ladder": got["ladder with views"]}, {h: {n: by[n] < 2} for h, by in how.items()}
                    fresh = [codes[n][h][1][:, 0] for h in ("where", "what")]
                    codes, seen = {n: {h: codes[n][h][0] for h in ("where", "what")}}, [torch.cat([v, f]) for v, f in zip(seen, fresh)]
                else:
                    got, reused = fewshot.coded(model, "split", new, args.fit_steps, 0.3, 0.1, keep=codes, among=None if again else begin)
            where, what = codes[n]["where"][:, 0].float(), codes[n]["what"][:, 0].float()
            sx, sy, sm = new.x[:, :n], new.y[:, :n], new.mark[:, :n]

            def answer(x, r):
                """Output and mark of x under the codes just found for rule r of the stage, in their views."""
                if not args.views:
                    return model.answer(x, where[r], what[r])                                             # noqa: B023
                a = fresh[0][r]                                                                             # noqa: B023
                return views.answer(model, "split", sight, x, where[r], what[r], a, fresh[1][r]), sight.mark_off(model.pick(sight.on(x, a), where[r]), a)  # noqa: B023

            with torch.no_grad(), autocast():
                owner = torch.arange(len(rules), device=device).repeat_interleave(n)
                exact = (answer(sx.flatten(0, 1), owner)[0] == sy.flatten(0, 1)).all(-1).view(len(rules), n).all(1)
                made = dream(answer, exact, store, sx, sy, sm, args.dreams if args.sleep else 0)
            parts.append(torch.stack([got["ladder"][n][:, 0], got["reuse"][n][:, 0], (reused["where"][n] & reused["what"][n])[:, 0].float(), exact.float()]))
            store.add(*made)
            for part, found in ((model.where, where), (model.what, what)):
                table = part.table.detach()
                part.table = torch.nn.Parameter(torch.cat([table[:met], found, table[upto:]]), requires_grad=False)
            met = upto
        awake = 100 * torch.cat(parts, 1).mean(1)
        row = {"stage": stage, "rules met": met, "new rules": met - begin, "pairs a new rule": blocks[0][1] if len(blocks) == 1 else [n for _, n in blocks], "new rules after waking %": round(float(awake[0]), 2),
               "new rules by known codes alone %": round(float(awake[1]), 2), "both codes reused %": round(float(awake[2]), 1), "new rules whose codes reproduce their pairs %": round(float(awake[3]), 1)}
        eyes = (sight, seen) if args.views else ()
        if args.views:
            row["rules with a code in another view %, where and what"] = [round(100 * float((v[begin:] > 0).float().mean()), 1) for v in seen]
        with autocast():
            old_before = exact_by_rule(model, hx[:begin, :64], hy[:begin, :64], 0, *eyes).mean()
        if args.sleep:
            before = copy.deepcopy(model.state_dict())
            model.train().requires_grad_(True)
            steps = args.steps * len(blocks) // (len(stages) if args.at_once else 1)
            opt, schedule = pretrain.optimizer(model, args.lr, steps, steps // 20 + 1)
            night = Night(store, begin, even=args.at_once)
            # The networks were compiled while their weights were fixed, and that graph passes no gradient to them even after they are set
            # free (12-22: a sleep that changed nothing). A sleep therefore runs without the compiled graphs, and is checked.
            with torch.compiler.set_stance("force_eager"):
                for step in range(steps):
                    with autocast():
                        loss = viewed_loss(model, night, args.batch, 0.1, 1e-3, sight, seen) if args.views else pretrain.step_loss(model, "split", night, args.batch, 6, 0.1, 1e-3)[0]
                    opt.zero_grad(set_to_none=True); loss.backward()
                    if step == 0:
                        silent = [name for name, p in model.named_parameters() if p.grad is None]
                        if silent:
                            raise RuntimeError(f"the sleep does not reach {len(silent)} tensors, {silent[0]} among them")
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step(); schedule.step()
            model.eval().requires_grad_(False)
            now = model.state_dict()
            row["change of the weights in the sleep, relative"] = round(float(torch.stack([(now[k] - v).norm() / v.norm().clamp(min=1e-6) for k, v in before.items() if v.ndim == 2 and not k.endswith("table")]).mean()), 4)
            with torch.no_grad(), autocast():                             # and the compiled graphs must see the weights the sleep left
                rule, x_, y_, _ = night.batch(256)
                a = model.answer(x_, model.where(rule), model.what(rule))[0]
                with torch.compiler.set_stance("force_eager"):
                    b = model.answer(x_, model.where(rule), model.what(rule))[0]
                if (a != b).float().mean() > 0.002:
                    raise RuntimeError("the compiled networks do not answer with the weights the sleep left")
            with autocast():
                old_after = exact_by_rule(model, hx[:begin, :64], hy[:begin, :64], 0, *eyes).mean()
            row["rules met before, held pairs for the judgement, before and after the sleep %"] = [round(100 * float(old_before), 2), round(100 * float(old_after), 2)]
            row["sleep kept"] = bool(100 * (old_before - old_after) <= args.allowed)
            if not row["sleep kept"]:
                model.load_state_dict(before)
            with autocast():
                row["new rules after the sleep %"] = round(100 * float(exact_by_rule(model, hx[begin:met, 64:], hy[begin:met, 64:], begin, *eyes).mean()), 2)
        with autocast():
            by_rule = exact_by_rule(model, hx[:met, 64:], hy[:met, 64:], 0, *eyes)
        edges = [0, start, *[u for u in args.upto if u <= met]]
        row["all rules met %"] = round(100 * float(by_rule.mean()), 2)
        row["rules by the stage they came in %"] = [round(100 * float(by_rule[a:b].mean()), 2) for a, b in zip(edges, edges[1:])]
        row["test rules %"], row["seconds"] = report_tests(), round(time.time() - started)
        rows.append(row)
        (args.out / "stream.json").write_text(json.dumps({"seed": args.seed, "schedule": args.schedule, "sleep": args.sleep, "at once": args.at_once, "rounds": args.rounds, "views": args.views, "dreams": args.dreams, "first": args.first, "start": str(args.start), "pairs a new rule": pairs, "rows": rows}))
        print(json.dumps({**{k: v for k, v in row.items() if k != "test rules %"}, "test rules, 3 pairs": {g: row["test rules %"]["ladder"][g].get("3") for g in groups}}), flush=True)
    torch.save({"model": model.state_dict(), "kind": "split", "rules": order[:met], "args": {**saved["args"], "stream": args.schedule, "sleep": args.sleep, "at once": args.at_once, "rounds": args.rounds}, **({"views": [v.cpu() for v in seen]} if args.views else {})}, args.out / "model.pt")


if __name__ == "__main__":
    main()
