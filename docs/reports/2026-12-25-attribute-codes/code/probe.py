"""Ask a trained arm for the held out pairs of act and value, weights frozen. Writes probe.json beside model.pt.

    python code/probe.py --run runs/C_acts_s0            [--known-only: nothing held out is asked, for checks of the training alone]

FIND          3 pairs are shown. Every WHERE code and every WHAT code the arm knows is run on them and the least loss wins. In arm A a WHAT code is
              an entry of its book; in the others it is any act in use with any attribute in use; in E a WHERE code is any selecting act with
              any attribute.
PUT TOGETHER  the analyst's names choose: the act entry most rules with that act and ANOTHER value use, the attribute entry most uses with
              that value and ANOTHER act use. Arm E counts selections as uses. Beside it: a wrong attribute (every other value of its kind), a
              wrong act (every other act that takes this kind of value), the attribute left out (zeros).
FITTED        a new WHAT vector by descent on the 3 pairs from the best known one, the "ladder" of the old report. Not part of the claim:
              it is what a learner without separate codes could still do.
ARITHMETIC    arm A only: code(other act, value) - code(other act, other value) + code(act, other value), mean of all that are known.
              A_told (train.py --sums) was trained on such sums and told which rules they need, so it may try them itself: its FIND tries its known
              codes and one sum for every pair of act and value that it can add up and does not know.
IN VIEWS      held out pairs only, every arm: FIND, but where no known code has the 3 pairs right, the known codes are also tried on the grid turned,
              flipped or with two colours swapped (43 views; "reuse in views" of rules/views.py). Known codes only, nothing fitted.

"whole" = the whole output is right, the WHERE code found from the same 3 pairs. "what" = right when the changed objects are given.
"""
from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

import parts
import fewshot  # rules/fewshot.py
import views as old_views  # rules/views.py
from make_data import POOL
from model import HALF, Learner, nets
from parts import WHAT_PARTS, WHERE_PARTS, world

CHUNK, FIT_CHUNK = 2048, 1024                                              # grids at once: without gradient, and twice what a step with gradient takes


class Asked:
    """Test rules on the device: the pairs shown (T, draws, n), the queries behind the first `pool` pairs."""

    def __init__(self, x, y, support, rules, pool, device) -> None:
        self.x, self.y, self.support = (torch.from_numpy(np.asarray(a)).to(device).long() for a in (x, y, support))
        self.mark = world.observed(self.x.flatten(0, 1), self.y.flatten(0, 1)).view(self.x.shape)
        self.rules, self.pool, self.device = rules, pool, device

    def take(self, rule, k):
        return self.x[rule, k], self.y[rule, k], self.mark[rule, k]


@torch.no_grad()
def scores(loss_of, codes, asked: Asked):
    """(T, draws, codes): loss of each code on the shown pairs, and whether it has all of them right."""
    t, d, n = asked.support.shape
    loss, right = [], []
    for part in torch.arange(t * d * n * len(codes), device=asked.device).split(CHUNK):
        row, c = part // len(codes), part % len(codes)
        rule = row // (d * n)
        a, b = loss_of(asked.take(rule, asked.support.flatten()[row]), codes[c])
        loss.append(a.float()); right.append(b)
    shape = (t, d, n, len(codes))
    return torch.cat(loss).view(shape).sum(2), torch.cat(right).view(shape).all(2)


@torch.no_grad()
def on_queries(right_of, codes: torch.Tensor, asked: Asked) -> torch.Tensor:
    """codes (T, k, size) -> bool (T, k, queries)."""
    t, k, _ = codes.shape
    q = asked.x.shape[1] - asked.pool
    out = []
    for part in torch.arange(t * k * q, device=asked.device).split(CHUNK):
        rule, c, j = part // (k * q), part // q % k, part % q
        out.append(right_of(asked.take(rule, asked.pool + j), codes[rule, c]))
    return torch.cat(out).view(t, k, q)


@torch.no_grad()
def on_queries_seen(right_of, codes: torch.Tensor, view: torch.Tensor, asked: Asked, views: nets.Views) -> torch.Tensor:
    """on_queries with every code used in a view of its own: codes (T, k, size), view (T, k)."""
    t, k, _ = codes.shape
    q = asked.x.shape[1] - asked.pool
    out = []
    for part in torch.arange(t * k * q, device=asked.device).split(CHUNK):
        rule, c, j = part // (k * q), part // q % k, part % q
        x, y, mark = asked.take(rule, asked.pool + j)
        v = view[rule, c]
        out.append(right_of((views.on(x, v), views.on(y, v), views.mark_on(mark, v)), codes[rule, c]))
    return torch.cat(out).view(t, k, q)


@torch.no_grad()
def in_views(loss_of, codes: torch.Tensor, loss, whole, asked: Asked, views: nets.Views):
    """`reuse in views` of the old report for one half. -> codes (T, draws, size), views (T, draws), how: 0 known as it is, 1 in a view, 2 not solved."""
    first = loss.argmin(2)
    solved = whole.gather(2, first[..., None]).squeeze(2)
    code, view, by = codes[first].clone(), torch.zeros_like(first), torch.where(solved, 0, 2)
    rule, draw = torch.nonzero(~solved, as_tuple=True)
    for part in torch.arange(len(rule), device=asked.device).split(32) if len(rule) else ():
        r, d = rule[part], draw[part]
        v, row, far, holds = old_views.search(loss_of, views, *(t[r[:, None], asked.support[r, d]] for t in (asked.x, asked.y, asked.mark)), codes)
        better = holds | (far < loss[r, d].gather(1, first[r, d][:, None]).squeeze(1))
        code[r[better], d[better]], view[r[better], d[better]] = codes[row[better]], v[better]
        by[r[holds], d[holds]] = 1
    return code, view, by


class Known:
    """The codes a trained arm has, and which the analyst's names would choose."""

    def __init__(self, model: Learner, rules, told_sums: bool = False) -> None:
        self.model, self.rules = model, rules
        self.what_names = [WHAT_PARTS[b] for _, b in rules]
        self.uses = self.what_names + ([WHERE_PARTS[a] for a, _ in rules] if model.tied else [])
        def cross(first, second):
            a, b = first.used(), second.used()
            return torch.cat([first.book[a].repeat_interleave(len(b), 0), second.book[b].repeat(len(a), 1)], 1)
        self.where_codes = cross(model.select, model.attribute) if model.tied else model.where.book[model.where.used()]
        self.what_codes = model.what.book[model.what.used()] if model.arm == "A" else cross(model.act, model.attribute)
        self.halves = None                                               # for every what code its act entry and its attribute entry
        if model.arm != "A":
            a, b = model.act.used(), model.attribute.used()
            self.halves = torch.stack([a.repeat_interleave(len(b)), b.repeat(len(a))], 1)
        if told_sums:
            code, have = self.part_codes(), parts.groups(rules)
            new = [torch.stack([code[p] + code[q] - code[r] for p, q, r in t]).mean(0) for name, t in parts.sums(rules).items() if name not in have]
            self.what_codes = torch.cat([self.what_codes, torch.stack(new)])

    def part_codes(self) -> dict:
        """Arm A: (act, value) -> the code most rules with that part use."""
        entry = self.model.what.entry.tolist()
        return {n: self.model.what.book[self.most([entry[i] for i, m in enumerate(self.what_names) if m == n])] for n in set(self.what_names)}

    @staticmethod
    def most(entries):
        return Counter(entries).most_common(1)[0][0] if entries else None

    def act_entry(self, act, value):
        entry = self.model.act.entry.tolist()
        return self.most([entry[i] for i, (a, v) in enumerate(self.what_names) if a == act and v != value])

    def value_entry(self, act, value):
        entry = self.model.attribute.entry.tolist()
        return self.most([entry[i] for i, (a, v) in enumerate(self.uses) if v == value and a != act])

    def variants(self, act, value) -> dict[str, list[torch.Tensor]]:
        """What codes for a pair by name. A list that is empty means the arm has no such code."""
        out = {"right": [], "wrong attribute": [], "wrong act": [], "attribute left out": []}
        if self.model.arm == "A":
            code = self.part_codes()
            pieces = [code[a, value] - code[a, v] + code[act, v] for (a, v) in code if a != act and v not in (None, value) and (a, value) in code and (act, v) in code]
            return {"right": [torch.stack(pieces).mean(0)] if pieces else []}
        kind = lambda v: v is not None and v.startswith("colour") == value.startswith("colour")  # noqa: E731
        act_book, value_book = self.model.act.book, self.model.attribute.book
        a, v = self.act_entry(act, value), self.value_entry(act, value)
        values = {u: self.value_entry(act, u) for u in {n[1] for n in self.uses if kind(n[1])} - {value}}
        acts = {b: self.act_entry(b, value) for b in {n[0] for n in self.what_names if kind(n[1])} - {act}}
        if a is not None and v is not None:
            out["right"] = [torch.cat([act_book[a], value_book[v]])]
        if a is not None:
            out["wrong attribute"] = [torch.cat([act_book[a], value_book[e]]) for e in values.values() if e is not None]
            out["attribute left out"] = [torch.cat([act_book[a], torch.zeros_like(act_book[a])])]
        if v is not None:
            out["wrong act"] = [torch.cat([act_book[e], value_book[v]]) for e in acts.values() if e is not None]
        return out


def oneness(entry: list[int], names: list[tuple], other: int) -> dict:
    """Do two uses with the same name and another partner read the same entry? `other` = place in the name that has to differ."""
    this = 1 - other
    use = [(e, n) for e, n in zip(entry, names) if n[1] is not None]
    same = [a[0] == b[0] for i, a in enumerate(use) for b in use[:i] if a[1][this] == b[1][this] and a[1][other] != b[1][other]]
    unlike = [a[0] == b[0] for i, a in enumerate(use) for b in use[:i] if a[1][this] != b[1][this]]
    each = {n: len({e for e, m in use if m[this] == n}) for n in {m[this] for _, m in use}}
    return {"same name, other partner: same entry %": round(100 * float(np.mean(same)), 1), "another name: same entry %": round(100 * float(np.mean(unlike)), 1),
            "entries a name": round(float(np.mean(list(each.values()))), 2), "entries in use": len(set(entry))}


def ask(model: Learner, known: Known, asked: Asked, fitted: bool, views: nets.Views | None = None) -> list[dict]:
    where_right = lambda b, c: model.select_loss(b[0], b[2], c)[1]  # noqa: E731
    what_loss = lambda b, c: model.act_loss(b[0], b[1], b[2], c)  # noqa: E731
    what_right = lambda b, c: what_loss(b, c)[1]  # noqa: E731
    rows = [{} for _ in asked.rules]
    def put(name, got):                                                  # (T, draws or codes, queries) -> a number a rule
        for r, v in zip(rows, got.float().mean((1, 2)).tolist()):
            r[name] = round(100 * v, 2)
    with torch.autocast(asked.device.type, dtype=torch.bfloat16):
        where_loss = lambda b, c: model.select_loss(b[0], b[2], c)  # noqa: E731
        loss, whole = scores(where_loss, known.where_codes, asked)
        if views is not None:
            code, view, by = in_views(where_loss, known.where_codes, loss, whole, asked, views)
            seen, how = on_queries_seen(where_right, code, view, asked, views), {"where": by}
        marked = on_queries(where_right, known.where_codes[loss.argmin(2)], asked)
        put("where right", marked)
        loss, whole = scores(what_loss, known.what_codes, asked)
        first = loss.argmin(2)
        found = known.what_codes[first]
        drawn = on_queries(what_right, found, asked)
        put("find, what", drawn); put("find, whole", drawn & marked)
        for i, r in enumerate(rows):
            r["the found code has the 3 pairs right %"] = round(100 * float(whole[i].gather(1, first[i][:, None]).float().mean()), 1)
            act, value = WHAT_PARTS[asked.rules[i][1]]
            if known.halves is not None and value is not None:           # of each draw: the act and attribute entry it chose, the share it got right
                own = known.act_entry(act, value), known.value_entry(act, value)
                r["chosen"] = [{"act entry": a, "attribute entry": e, "own act": a == own[0], "own attribute": e == own[1], "what right %": round(100 * float(g), 1)}
                               for (a, e), g in zip(known.halves[first[i]].tolist(), drawn[i].float().mean(1))]
        if views is not None:
            code, view, by = in_views(what_loss, known.what_codes, loss, whole, asked, views)
            got = on_queries_seen(what_right, code, view, asked, views)
            put("in views, what", got); put("in views, whole", got & seen)
            for name, by in (how | {"what": by}).items():
                for r, b in zip(rows, by.tolist()):
                    r[f"in views, {name} known as it is, in a view, not found"] = [b.count(k) for k in range(3)]
        if fitted:
            codes, solved = found.clone(), whole.gather(2, first[..., None]).squeeze(2)
            rule, draw = torch.nonzero(~solved, as_tuple=True)
            if len(rule):
                table, fewshot.CHUNK = known.what_codes, FIT_CHUNK
                starts = torch.cat([table[loss[rule, draw].argsort(1)[:, :1]], table.mean(0).expand(len(rule), 1, -1)], 1)
                with torch.enable_grad():
                    codes[rule, draw] = fewshot.fit(what_loss, asked.take, rule, asked.support[rule, draw], starts, table, 300, 0.3, 0.1)[0].to(codes.dtype)
                fewshot.CHUNK = CHUNK
            drawn = on_queries(what_right, codes, asked)
            put("fitted, what", drawn); put("fitted, whole", drawn & marked)
        for i, (_, b) in enumerate(asked.rules):
            act, value = WHAT_PARTS[b]
            if value is None:
                continue
            one = Asked.__new__(Asked)
            one.x, one.y, one.mark, one.pool, one.device = asked.x[i: i + 1], asked.y[i: i + 1], asked.mark[i: i + 1], asked.pool, asked.device
            for name, codes in known.variants(act, value).items():
                label = "arithmetic" if model.arm == "A" else f"put together, {name}"
                if not codes:
                    rows[i][f"{label}, whole"] = None
                    continue
                got = on_queries(what_right, torch.stack(codes)[None], one)
                rows[i][f"{label}, what"] = round(100 * float(got.float().mean()), 2)
                rows[i][f"{label}, whole"] = round(100 * float((got & marked[i][:, None]).float().mean()), 2) if got.shape[1] == 1 else round(100 * float((got[0][None] & marked[i][:, None]).float().mean()), 2)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--known-only", action="store_true")
    parser.add_argument("--no-fit", action="store_true")
    parser.add_argument("--at-most", type=int, help="only the first so many tests, for checks of this script")
    parser.add_argument("--known-as-held", action="store_true", help="known pairs, with the search in views as well, for checks of this script")
    parser.add_argument("--memory", type=float, default=0.05)
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        assert torch.cuda.device_count() == 1, "pin one card by CUDA_VISIBLE_DEVICES"
        torch.cuda.set_per_process_memory_fraction(args.memory)
    torch.manual_seed(0); torch.set_float32_matmul_precision("high")
    fewshot.CHUNK = CHUNK
    saved = torch.load(args.run / "model.pt", map_location=device, weights_only=False)
    a, rules, started = saved["args"], [tuple(r) for r in saved["rules"]], time.time()
    model = Learner(a["arm"], len(rules), a["reader"]).to(device)
    model.load_state_dict(saved["model"])
    model.eval().requires_grad_(False)
    known = Known(model, rules, a.get("sums", False))
    folder = parts.DATA / f"{a['split']}_s{a['seed']}"
    meta = json.loads((folder / "tests.json").read_text())
    assert [tuple(r) for r in meta["rules"]] == rules
    tests = [t | {"at": i} for i, t in enumerate(meta["tests"]) if t["group"] == "known" or not args.known_only][: args.at_most]
    with np.load(folder / "tests.npz") as f:
        at = [t["at"] for t in tests]
        some = lambda a: Asked(f["x"][a], f["y"][a], f["support"][a], [tuple(meta["tests"][i]["rule"]) for i in a], POOL, device)  # noqa: E731
        held = [t["group"] == "held" or args.known_as_held for t in tests]
        groups = [(some([i for i, h in zip(at, held) if h == look]), nets.Views(device) if look else None) for look in (True, False) if look in held]
    got = iter([r for asked, views in groups for r in ask(model, known, asked, not args.no_fit, views)])
    tests = [t for look in (True, False) for t, h in zip(tests, held) if h == look]
    rows = [t | r for t, r in zip(tests, got)]
    out = {"arm": a["arm"], "split": a["split"], "seed": a["seed"], "reader": a["reader"], "lend act": a["lend_act"], "lent": a["lend"], "told sums": a.get("sums", False), "steps": a["steps"], "stopped": a["stop"],
           "codes tried": {"where": len(known.where_codes), "what": len(known.what_codes)}, "tests": rows}
    if model.arm == "A":
        entry, names = model.what.entry.tolist(), known.what_names
        out["one code"] = {"what": {"entries in use": len(set(entry)), "parts known": len(set(names)), "rules on their part's main entry %": round(100 * float(np.mean([e == Known.most([f for f, m in zip(entry, names) if m == n]) for e, n in zip(entry, names)])), 1)}}
    else:
        out["one code"] = {"attribute": oneness(model.attribute.entry.tolist(), known.uses, 0), "act": oneness(model.act.entry.tolist(), known.what_names, 1)}
    if not args.known_only and a["split"] != "thin":                     # the old report's own test rules, its pairs and its supports
        old = parts.info()
        with np.load(parts.DATA / "test.npz") as f:
            at = [i for i, k in enumerate(f["kinds"].tolist()) if k in ("new pairing", "new what")]
            was = Asked(f["x"][at], f["y"][at], f["support_3"][at], [tuple(r) for r in f["rules"][at].tolist()], old["support"], device)
            kinds = f["kinds"][at].tolist()
        have_where, have_what = {r[0] for r in rules}, {r[1] for r in rules}
        out["old tests"] = [{"kind": k, "where": world.WHERE[r[0]], "what": world.WHAT[r[1]], "where known here": r[0] in have_where, "what known here": r[1] in have_what,
                             "a training rule here": r in set(rules)} | row for k, r, row in zip(kinds, was.rules, ask(model, known, was, not args.no_fit))]
    out["seconds"] = round(time.time() - started, 1)
    if device.type == "cuda":
        out["GiB"] = [round(m / 2**30, 2) for m in (torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved())]
    (args.run / ("probe_known.json" if args.known_only or args.at_most else "probe.json")).write_text(json.dumps(out))
    mean = lambda key, group: round(float(np.mean([r[key] or 0.0 for r in rows if r["group"] == group and key in r])), 1) if any(r["group"] == group and key in r for r in rows) else None  # noqa: E731
    keys = sorted({k for r in rows for k, v in r.items() if isinstance(v, float)})
    print(json.dumps({"run": args.run.name, "one code": out["one code"], "codes tried": out["codes tried"], "seconds": out["seconds"], "GiB": out.get("GiB")} | ({"known pairs, new WHERE": {k: mean(k, "known") for k in keys}})))


if __name__ == "__main__":
    main()
