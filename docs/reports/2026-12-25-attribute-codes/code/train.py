"""Train one arm on the 512 known rules of a split and seed.

    python code/train.py --arm C --split acts --seed 0

Same pairs, updates, batch and optimizer as scripts/rules/pretrain.py (512 x 2,048 pairs, 20,000 updates of 512 grids). The first 40% is
trained on free vectors; then the books are made (model.Rows.settle), made anew every 250 updates until 80%, and fixed for the rest.

Lending (C, D, E, E0). In a third of the rows the attribute half is read from another use, in a third, drawn apart from it, the act half.
  C, E, E0  the other use is one the analyst names: same value and another act; same act and another value (parts.partners)
  D         the other use is found: from the first book on, every 500 updates, each rule tries on 8 of its training pairs every attribute entry in
            use beside its own act, and every act entry in use beside its own attribute. The best one held by rules of another act (of another
            attribute) lends in the rows above, if it has 7 of the 8 pairs right already and a typical entry has not. If an entry explains the 8 pairs better than
            the rule's own, rarity priced in, the rule keeps it.
  B         nothing is lent.
  A --sums  arm A_told: whole codes with C's information. In 5/9 of the rows (the share of C's rows in which anything is lent) the WHAT code of a rule
            (act a, value v) is code(a, u) + code(b, v) - code(b, u), three other known rules, drawn from the same partner lists (parts.sums).
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

import parts
from model import ARMS, Learner, nets, size
from pretrain import optimizer  # rules/pretrain.py, on the path through model
import world


class Pairs:
    def __init__(self, folder: Path, name: str, device) -> None:
        self.x, self.y = (torch.from_numpy(np.load(folder / f"{name}_{k}.npy")).to(device) for k in "xy")
        self.mark = torch.cat([world.observed(a.long(), b.long()) for a, b in zip(self.x.flatten(0, 1).split(16384), self.y.flatten(0, 1).split(16384))]).view(self.x.shape)
        self.rules, self.m, self.device = *self.x.shape[:2], device

    def take(self, rule, k):
        return self.x[rule, k].long(), self.y[rule, k].long(), self.mark[rule, k]


class Lender:
    """For every use, the uses that may lend to it. A use without one keeps its own."""

    def __init__(self, lists: list[list[int]], device) -> None:
        most = max(1, max(map(len, lists)))
        self.count = torch.tensor([len(a) for a in lists], device=device)
        self.table = torch.tensor([a + [i] * (most - len(a)) for i, a in enumerate(lists)], device=device)

    def draw(self, use: torch.Tensor, own: torch.Tensor, share: float) -> torch.Tensor:
        pick = (torch.rand(len(use), device=use.device) * self.count[use]).long()
        lent = (torch.rand(len(use), device=use.device) < share) & (self.count[use] > 0)
        return torch.where(lent, self.table[use, pick], own)


class Sums:
    """For arm A_told: three known rules whose codes, first + second - third, stand for the code of a rule. A rule without them keeps its own."""

    def __init__(self, rules, device) -> None:
        have, sums = parts.groups(rules), parts.sums(rules)
        names = list(have); at = {n: i for i, n in enumerate(names)}
        most, wide = max(map(len, have.values())), max(len(sums.get(n, [])) for n in names)
        self.members = torch.tensor([have[n] + [0] * (most - len(have[n])) for n in names], device=device)
        self.size = torch.tensor([len(have[n]) for n in names], device=device)
        self.triples = torch.tensor([[[at[p] for p in t] for t in sums.get(n, [])] + [[0, 0, 0]] * (wide - len(sums.get(n, []))) for n in names], device=device)
        self.count = torch.tensor([len(sums.get(n, [])) for n in names], device=device)
        self.part = torch.tensor([at.get(parts.WHAT_PARTS[b], -1) for _, b in rules], device=device)
        self.told = sum(bool(sums.get(parts.WHAT_PARTS[b])) for _, b in rules)

    def draw(self, rule: torch.Tensor, share: float) -> tuple[torch.Tensor, torch.Tensor]:
        """-> which rows are sums (N,), and the three rules of every row (N,3)."""
        part = self.part[rule]
        count = torch.where(part >= 0, self.count[part], torch.zeros_like(part))
        use = (torch.rand(len(rule), device=rule.device) < share) & (count > 0)
        three = self.triples[part, (torch.rand(len(rule), device=rule.device) * count).long()]                       # (N,3) parts
        return use, self.members[three, (torch.rand(three.shape, device=rule.device) * self.size[three]).long()]


@torch.no_grad()
def find_lenders(model: Learner, data: Pairs, price: float, pairs: int = 8, chunk: int = 4096) -> tuple[Lender, Lender, dict]:
    """Arm D's search: nothing but the training pairs and the books. -> who lends attributes, who lends acts, what was seen."""
    n, device = data.rules, data.device
    k = torch.randint(data.m, (n, pairs), device=device)
    moved, lenders = {}, []
    for name, other in (("attribute", "act"), ("act", "attribute")):
        book, beside = getattr(model, name), getattr(model, other)
        tried = book.used()
        rule, entry, pair = (t.flatten() for t in torch.meshgrid(torch.arange(n, device=device), tried, torch.arange(pairs, device=device), indexing="ij"))
        loss, right = [], []
        for r, e, p in zip(rule.split(chunk), entry.split(chunk), pair.split(chunk)):
            halves = {name: book.book[e], other: beside.book[beside.entry[r]]}
            a, b = model.act_loss(*data.take(r, k[r, p]), torch.cat([halves["act"], halves["attribute"]], 1))
            loss.append(a); right.append(b)
        loss, right = torch.cat(loss).view(n, len(tried), pairs).mean(2), torch.cat(right).view(n, len(tried), pairs).float().mean(2)
        share = torch.bincount(book.entry, minlength=book.most)[tried].float() / n
        best = tried[(loss - price * share.log()).argmin(1)]
        change = best != book.entry
        book.table[change] = book.book[best[change]]
        book.entry.copy_(best); book.means()
        # the lender: the best entry, not the rule's own, that a rule with another `other` entry holds. Two bars, or the wrong ones lend: it has
        # 7 of the 8 pairs right already, and a typical entry has under a quarter (else the other half holds the whole rule and anything works).
        held = torch.zeros(book.most, beside.most, dtype=torch.bool, device=device)
        held[book.entry, beside.entry] = True
        abroad = (held[tried].sum(1)[None] - held[tried][:, beside.entry].T.long()) > 0
        allowed = abroad & (tried[None] != book.entry[:, None]) & (right >= 0.875) & (right.mean(1, keepdim=True) < 0.25)
        found = tried[torch.where(allowed, loss, torch.full_like(loss, float("inf"))).argmin(1)]
        own, theirs, any_ = book.entry.tolist(), beside.entry.tolist(), allowed.any(1).tolist()
        members = [[j for j, e in enumerate(own) if e == k] for k in range(book.most)]
        lists = [[j for j in members[e] if theirs[j] != theirs[i]] if any_[i] else [] for i, e in enumerate(found.tolist())]
        lenders.append(Lender(lists, device))
        moved[f"{name} moved"], moved[f"rules lent an {name}"] = int(change.sum()), sum(map(bool, lists))
    return *lenders, moved


@torch.no_grad()
def known_exact(model: Learner, fresh: Pairs) -> float:
    model.eval()
    rule = torch.arange(fresh.rules, device=fresh.device).repeat_interleave(fresh.m)
    right = []
    with torch.autocast(fresh.device.type, dtype=torch.bfloat16):
        for r, x, y in zip(rule.split(2048), fresh.x.flatten(0, 1).split(2048), fresh.y.flatten(0, 1).split(2048)):
            right.append((model.answer(x.long(), model.where_code(r), model.what_code(r, r)) == y.long()).all(-1).float())
    model.train()
    return round(100 * float(torch.cat(right).mean()), 2)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--split", choices=("acts", "selections", "thin"), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--reader", choices=("look", "plain"), default="look")
    parser.add_argument("--steps", type=int, default=20000)
    parser.add_argument("--stop", type=int, help="stop here, on the schedule of --steps (short checks)")
    parser.add_argument("--batch", type=int, default=512)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--noise", type=float, default=0.1)
    parser.add_argument("--prior", type=float, default=1e-3)
    parser.add_argument("--pull", type=float, default=0.25, help="weight of the distance between a vector and its entry")
    parser.add_argument("--lend", type=float, default=1 / 3, help="share of rows whose attribute, and share whose act, is lent")
    parser.add_argument("--lend-act", choices=("yes", "no"), default="yes", help="no: only the attribute is lent (see DESIGN.md, the hole)")
    parser.add_argument("--sums", action="store_true", help="arm A only: whole codes, told what C is told (A_told)")
    parser.add_argument("--price", type=float, default=0.02, help="D: nats a grid for each nat of an entry's rarity")
    parser.add_argument("--memory", type=float, default=0.05, help="share of the card this process may take")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--books-from", type=float, default=0.4, help="share of the updates after which the books are made")
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument("--log-every", type=int, default=500)
    args = parser.parse_args()
    assert torch.cuda.device_count() == 1, "pin one card by CUDA_VISIBLE_DEVICES"
    torch.cuda.set_per_process_memory_fraction(args.memory)
    device = torch.device("cuda")
    torch.set_float32_matmul_precision("high")
    folder = parts.DATA / f"{args.split}_s{args.seed}"
    rules = [tuple(r) for r in json.loads((folder / "tests.json").read_text())["rules"]]
    assert rules == parts.known(args.split, args.seed)
    data, fresh = Pairs(folder, "train", device), Pairs(folder, "fresh", device)
    torch.manual_seed(args.seed)
    model = Learner(args.arm, len(rules), args.reader).to(device)
    opt, schedule = optimizer(model, args.lr, args.steps, 500)
    if not args.no_compile:
        model.selector.compile(dynamic=False); model.executor.compile(dynamic=False)
    lend_value = lend_act = lend_select = None
    assert not args.sums or args.arm == "A"
    adds = Sums(rules, device) if args.sums else None
    told = {"told which rules share": args.arm in ("C", "E", "E0") and args.lend > 0 or args.sums} | ({"uses with a sum": adds.told} if adds else {})
    if args.arm in ("C", "E", "E0"):
        value, act, select = parts.partners(rules, model.tied)
        lend_value, lend_act = Lender(value, device), Lender(act, device) if args.lend_act == "yes" else None
        lend_select = Lender(select, device) if model.tied and args.lend_act == "yes" else None
        told |= {"uses with the same value elsewhere": sum(map(bool, value)), "with the same act": sum(map(bool, act)), "with the same selecting act": sum(map(bool, select))}
    first, last, every = int(args.steps * args.books_from), args.steps * 4 // 5, 250
    args.out.mkdir(parents=True, exist_ok=True)
    log = (args.out / "train.jsonl").open("w")
    def say(row):
        log.write(json.dumps(row) + "\n"); log.flush(); print(json.dumps(row), flush=True)
    say({"arm": args.arm, "split": args.split, "seed": args.seed, "reader": args.reader, "known rules": len(rules), "pairs a rule": data.m, "parameters, books in": size(model)} | told)
    total, exact, started, searching = torch.zeros((), device=device), torch.zeros((), device=device), time.time(), 0.0
    n = len(rules)
    stop = args.stop or args.steps
    for step in range(1, stop + 1):
        rule = torch.randint(n, (args.batch,), device=device)
        x, y, mark = data.take(rule, torch.randint(data.m, (args.batch,), device=device))
        act_of = lend_act.draw(rule, rule, args.lend) if lend_act else rule
        value_of = lend_value.draw(rule, rule, args.lend) if lend_value else rule
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if model.tied:
                select_of = lend_select.draw(rule, rule, args.lend) if lend_select else rule
                where = model.where_code(select_of, lend_value.draw(rule + n, rule + n, args.lend), args.noise)
            else:
                where = model.where_code(rule, noise=args.noise)
            if adds:
                use, three = adds.draw(rule, 1 - (1 - args.lend) ** 2)
                a, b, c = (model.what(three[:, i]) for i in range(3))
                what = torch.where(use[:, None], a + b - c, model.what(rule))
                what = what + args.noise * torch.randn_like(what)
            else:
                what = model.what_code(act_of, value_of, args.noise)
            a, right_a = model.select_loss(x, mark, where)
            b, right_b = model.act_loss(x, y, mark, what)
        loss = (a.mean() + b.mean()) / nets.CELLS + args.prior * (where.square().mean() + what.square().mean()) + args.pull * sum(book.pull() for book in model.books().values())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); schedule.step()
        for book in model.books().values():
            if book.on:
                book.means()
        if step < first and step % 1000 == 0:                            # what the grouping would find now; nothing is changed
            say({"step": step, "entries if made now": {name: copy.deepcopy(book).settle(args.noise) for name, book in model.books().items()}})
        if first <= step <= last and step % every == 0:
            sizes = {name: book.settle(args.noise) for name, book in model.books().items()}
            row = {"step": step, "entries": sizes}
            if args.arm == "D" and step % (2 * every) == 0:
                model.eval(); t = time.time()
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    lend_value, lend_act, moved = find_lenders(model, data, args.price)
                model.train(); searching += time.time() - t
                # for the log only: how often the found lender has the value (the act) of the rule it lends to, by the analyst's names
                agree = {}
                for word, lender, part in (("value", lend_value, 1), ("act", lend_act, 0)):
                    first_, count = lender.table[:, 0].tolist(), lender.count.tolist()
                    names = [parts.WHAT_PARTS[b][part] for _, b in rules]
                    seen = [names[j] == names[i] for i, (j, c) in enumerate(zip(first_, count)) if c and parts.WHAT_PARTS[rules[i][1]][1] is not None]
                    agree[f"found lenders with the same {word} %"] = round(100 * float(np.mean(seen)), 1) if seen else None
                row |= moved | agree | {"seconds of search so far": round(searching, 1)}
            if step % 1000 == 0 or step == first:
                say(row)
        total, exact = total + loss.detach(), exact + (right_a & right_b).float().mean()
        if step % args.log_every == 0 or step == stop:
            count = args.log_every if step % args.log_every == 0 else step % args.log_every
            row = {"step": step, "loss": round(float(total) / count, 5), "batch exact %": round(100 * float(exact) / count, 2), "seconds": round(time.time() - started, 1)}
            if not math.isfinite(row["loss"]):
                raise RuntimeError("the loss is not finite")
            if step % (5 * args.log_every) == 0 or step == stop:
                row["fresh pairs of known rules exact %"] = known_exact(model, fresh)
                row["GiB"] = [round(m / 2**30, 2) for m in (torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved())]
            say(row)
            total, exact = torch.zeros_like(total), torch.zeros_like(exact)
    torch.save({"model": model.state_dict(), "rules": rules, "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}}, args.out / "model.pt")


if __name__ == "__main__":
    main()
