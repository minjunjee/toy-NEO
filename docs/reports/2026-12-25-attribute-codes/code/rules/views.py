#!/usr/bin/env python3
"""How well a trained learner takes on the 62 test rules when it may also look at them in other views of the grid, its weights frozen.

A view (nets.Views) turns or flips the grid, or swaps two colours. Sliding an object to the left wall is, in a mirror, sliding it to the
right one, so a part the learner lacks can be a part it has, seen otherwise. Supports, queries and the fit of a new code are those of
fewshot.py.

Code learners look for a rule's codes in this order, `split` for the WHERE code and the WHAT code apart, each with a view of its own:
  1  a known code in the grid as it is, if it reproduces the whole support
  2  a known code in one of the 43 other views, if it reproduces the whole support (of several, the one with the least loss)
  3  a new code, fitted in the view in which a known code came closest
`reuse in views` stops after 2 and answers with the closest known code; `ladder with views` goes on to 3. Known codes that do the same
are tried in the other views once: they are grouped before, on stored pairs of the known rules (`distinct`).
In context there is no code: `own view` answers in the view in which the learner best answers each support pair from the others, `vote`
takes the answer most of the 44 views give.

    python scripts/rules/views.py --run runs/rules/split_r128_s0
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fewshot  # noqa: E402
import nets  # noqa: E402
import pretrain  # noqa: E402
import world  # noqa: E402

FAR = 1e6                                                                 # added to the loss of what failed, so that what held comes first


@torch.no_grad()
def distinct(loss_of, table, memory, agree: float = 0.95, pairs: int = 32) -> tuple[torch.Tensor, torch.Tensor]:
    """Known codes grouped by what they do. Row i joins the group whose first row answers at least `agree` of rule i's stored pairs and
    has its own answered as well by row i, else it starts a group. -> the first rows of the groups, and for every row its group's first."""
    device, k = table.device, torch.arange(pairs, device=table.device)

    def right(rule, row):
        """Share of the stored pairs of rule[j] that code row[j] answers."""
        r, c, got = rule.repeat_interleave(pairs), row.repeat_interleave(pairs), []
        for part in torch.arange(len(r), device=device).split(fewshot.CHUNK):
            got.append(loss_of(memory.take(r[part], k[part % pairs]), table[c[part]])[1])
        return torch.cat(got).view(-1, pairs).float().mean(1)

    first, of = [], []
    for i in range(len(table)):
        if first:
            j = torch.tensor(first, device=device)
            both = torch.minimum(right(torch.full_like(j, i), j), right(j, torch.full_like(j, i)))
            if float(both.max()) >= agree:
                of.append(first[int(both.argmax())])
                continue
        first.append(i); of.append(i)
    return torch.tensor(first, device=device), torch.tensor(of, device=device)


@torch.no_grad()
def search(loss_of, views: nets.Views, x, y, mark, codes, stages=((1, 4096), (3, 256), (10, 32))):
    """m supports (m,n,100): the best known code in the best view but the first. All are tried on the first pairs of a support, fewer on
    the later ones (`stages`: pairs looked at, then how many go on). -> view (m,), row of `codes` (m,), loss (m,), whole support right (m,)."""
    m, n, device = x.shape[0], x.shape[1], x.device
    total = (len(views) - 1) * len(codes)
    tried = torch.arange(total, device=device).expand(m, -1)              # view * codes + row, the first view left out
    loss, right, seen = torch.zeros(m, total, device=device), torch.ones(m, total, dtype=torch.bool, device=device), 0
    for upto, keep in (*stages, (n, None)):
        upto = min(upto, n)
        if upto > seen:
            c, w, a, b = tried.shape[1], upto - seen, [], []
            for part in torch.arange(m * c * w, device=device).split(fewshot.CHUNK):
                i, k = part // (c * w), seen + part % w
                which = tried[i, part // w % c]
                view = which // len(codes) + 1
                got = loss_of((views.on(x[i, k], view), views.on(y[i, k], view), views.mark_on(mark[i, k], view)), codes[which % len(codes)])
                a.append(got[0].float()); b.append(got[1])
            loss, right, seen = loss + torch.cat(a).view(m, c, w).sum(2), right & torch.cat(b).view(m, c, w).all(2), upto
        if seen < n and keep < tried.shape[1]:
            order = (loss + FAR * ~right).argsort(1)[:, :keep]
            tried, loss, right = tried.gather(1, order), loss.gather(1, order), right.gather(1, order)
    at = (torch.arange(m, device=device), (loss + FAR * ~right).argmin(1))
    return tried[at] // len(codes) + 1, tried[at] % len(codes), loss[at], right[at]


def halves_of(model, kind: str) -> dict:
    """name -> (table of the known codes, loss and exactness of a batch (x, y, mark) under codes)."""
    if kind == "split":
        return {"where": (model.where.table.detach(), lambda b, c: model.select_loss(b[0], b[2], c)), "what": (model.what.table.detach(), lambda b, c: model.act_loss(b[0], b[1], b[2], c))}
    return {"code": (model.code.table.detach(), lambda b, c: model.loss(b[0], b[1], c))}


def answer(model, kind: str, views: nets.Views, x, *found):
    """The output grids of x from codes, each used in its own view: (where, what, view of where, view of what) or (code, view)."""
    if kind == "one_code":
        code, view = found
        return views.off(model.answer(views.on(x, view), code), view)
    where, what, seen, drawn = found
    mark = views.mark_off(model.pick(views.on(x, seen), where), seen)
    made = views.off(model.draw(views.on(nets.selected(x, mark), drawn), what), drawn)
    return torch.where(nets.still(x, mark), x, made)


def coded(model, kind: str, tests: fewshot.Tests, views: nets.Views | None, groups: dict, steps: int, lr: float, prior: float, keep: dict | None = None) -> tuple[dict, dict]:
    """{method: {n: (rules, draws) share of queries right}} and {half: {n: (rules, draws) 0 known as it is, 1 known in a view, 2 new}}.
    `groups`: the rows of each half to try in the other views. Without views this is fewshot.py's ladder. With `keep` the ladder's codes
    and views are left in it: {n: {half: (codes (rules, draws, size), views (rules, draws))}}."""
    halves, sight = halves_of(model, kind), views or nets.Views(tests.device)
    take = lambda rule, k: (tests.x[rule, k], tests.y[rule, k], tests.mark[rule, k])  # noqa: E731
    known = {name: fewshot.score_known(loss_of, table, tests.rules, tests.pool, take) for name, (table, loss_of) in halves.items()} if tests.rules else {}
    out, how = {"reuse in views": {}, "ladder with views": {}}, {}
    for n, support in tests.supports.items():
        codes, seen = {m: [] for m in out}, {m: [] for m in out}
        for name, (table, loss_of) in halves.items():
            loss, right = known[name]
            rows = torch.arange(tests.rules, device=tests.device)[:, None, None]
            total, whole = loss[rows, support].sum(2), right[rows, support].all(2)
            first = total.argsort(-1)[..., 0]
            code, solved = table[first].clone(), whole.gather(2, first[..., None]).squeeze(2)
            view, by = torch.zeros_like(first), torch.where(solved, 0, 2)
            if views is not None and not solved.all():
                rule, draw = torch.nonzero(~solved, as_tuple=True)
                pairs = support[rule, draw]
                v, row, far, holds = search(loss_of, views, *(t[rule[:, None], pairs] for t in (tests.x, tests.y, tests.mark)), table[groups[name]])
                better = holds | (far < total[rule, draw].gather(1, first[rule, draw][:, None]).squeeze(1))
                code[rule[better], draw[better]], view[rule[better], draw[better]] = table[groups[name]][row[better]], v[better]
                by[rule[holds], draw[holds]] = 1
            codes["reuse in views"].append(code); seen["reuse in views"].append(view)
            new = code.clone()
            if (by == 2).any():
                rule, draw = torch.nonzero(by == 2, as_tuple=True)
                m, look = len(rule), view[rule, draw].repeat_interleave(n)
                x, y, mark = (t[rule[:, None], support[rule, draw]].flatten(0, 1) for t in (tests.x, tests.y, tests.mark))
                x, y, mark = (t.view(m, n, -1) for t in (sight.on(x, look), sight.on(y, look), sight.mark_on(mark, look)))
                starts = torch.stack([code[rule, draw], table.mean(0).expand(m, -1)], dim=1)
                new[rule, draw] = fewshot.fit(loss_of, lambda i, k: (x[i, k], y[i, k], mark[i, k]), torch.arange(m, device=tests.device), torch.arange(n, device=tests.device).expand(m, -1), starts, table, steps, lr, prior)[0]  # noqa: B023
            codes["ladder with views"].append(new); seen["ladder with views"].append(view)
            how.setdefault(name, {})[n] = by
            if keep is not None:
                keep.setdefault(n, {})[name] = (new, view)
        for method in out:
            out[method][n] = fewshot.ask(lambda x, *found: answer(model, kind, sight, x, *found), tests, [*codes[method], *seen[method]])
    return out, how


@torch.no_grad()
def in_context(model, tests: fewshot.Tests, views: nets.Views, batch: int = 32, most: int = 10) -> dict:
    """The learner that reads its examples, with supports of at most `most` pairs: `own view` and `vote`."""
    out, count = {"in context, own view": {}, "in context, vote": {}}, len(views)
    each = torch.arange(count, device=tests.device)
    key = torch.randint(1 << 40, (nets.CELLS,), device=tests.device, generator=torch.Generator(tests.device).manual_seed(0))
    shown = lambda g: views.on(g.repeat(count, 1), each.repeat_interleave(len(g))).view(count, len(g), -1)  # noqa: E731
    for n, support in tests.supports.items():
        if n > most:
            continue
        for got in out.values():
            got[n] = torch.zeros(support.shape[:2], device=tests.device)
        others = torch.tensor([[j for j in range(n) if j != k] for k in range(n)], device=tests.device)
        for rule in range(tests.rules):
            asked, truth = shown(tests.x[rule, tests.pool:]), tests.y[rule, tests.pool:]
            for draw in range(support.shape[1]):
                ex, ey = shown(tests.x[rule, support[rule, draw]]), shown(tests.y[rule, support[rule, draw]])
                best = 0
                if n > 1:
                    z = model(ex[:, others].flatten(0, 1), ey[:, others].flatten(0, 1), ex.flatten(0, 1)[:, None])[:, 0].float()
                    loss = F.cross_entropy(z.flatten(0, 1), ey.flatten(), reduction="none").view(count, -1).sum(1)
                    right = (z.argmax(-1) == ey.flatten(0, 1)).all(-1).view(count, n).sum(1)
                    if right[0] < right.max():
                        best = int(torch.where(right == right.max(), loss, torch.inf).argmin())
                said = torch.cat([model(ex, ey, q).argmax(-1) for q in asked.split(batch, dim=1)], dim=1)       # (views, queries, 100)
                said = views.off(said.flatten(0, 1), each.repeat_interleave(len(truth))).view(count, len(truth), -1)
                out["in context, own view"][n][rule, draw] = (said[best] == truth).all(-1).float().mean()
                out["in context, vote"][n][rule, draw] = ((said * key).sum(-1).mode(0).values == (truth * key).sum(-1)).float().mean()
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--world", type=Path, default=Path("data/rules"))
    parser.add_argument("--sizes", type=int, nargs="+", help="pairs of a support; all sizes of the world when not given")
    parser.add_argument("--fit-steps", type=int, default=300)
    parser.add_argument("--fit-lr", type=float, default=0.3)
    parser.add_argument("--fit-prior", type=float, default=0.1)
    parser.add_argument("--tuning", action="store_true", help="answer the tuning rules instead of the test rules")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--workers", type=int, default=32)
    args = parser.parse_args()
    device = torch.device(args.device)
    torch.manual_seed(0); torch.set_float32_matmul_precision("high")
    model, saved = fewshot.load(args.run, device)
    kind, rules, seed = saved["kind"], [tuple(r) for r in saved["rules"]], saved["args"]["seed"]
    if saved.get("codes a rule", 1) > 1:
        raise SystemExit("this learner has a code for every view already: scripts/rules/fewshot.py tries them all")
    if device.type == "cuda":
        for net in ("selector", "executor", "net"):
            if hasattr(model, net):
                getattr(model, net).compile(dynamic=True)
    tests = fewshot.Tests.tuning(args.world, len(rules), seed, device) if args.tuning else fewshot.Tests.saved(args.world, device)
    if args.sizes:
        tests.supports = {n: s for n, s in tests.supports.items() if n in args.sizes}
    views, started, found = nets.Views(device), time.time(), {}
    with torch.autocast(device.type, dtype=torch.bfloat16):
        if kind.endswith("in_context"):
            got, how = in_context(model, tests, views), {}
        else:
            memory = pretrain.Known(rules, 32, f"known/{seed}", device, args.workers)
            groups = {}
            for side, (name, (table, loss_of)) in enumerate(halves_of(model, kind).items()):
                if kind == "one_code":                                    # whole rules: no two of them do the same
                    groups[name] = torch.arange(len(rules), device=device)
                    continue
                groups[name], of = distinct(loss_of, table, memory)
                found[name] = {"groups": len(groups[name]), "true parts": len({r[side] for r in rules}), "rules in a group of their own part %": round(100 * sum(rules[i][side] == rules[j][side] for i, j in enumerate(of.tolist())) / len(rules), 1)}
            got, how = coded(model, kind, tests, views, groups, args.fit_steps, args.fit_lr, args.fit_prior)
    kinds = list(dict.fromkeys(tests.kinds.tolist()))
    pick = {g: torch.from_numpy(tests.kinds == g).to(device) for g in kinds}
    out = {"run": args.run.name, "kind": kind, "known rules": len(rules), "seed": seed, "seconds": round(time.time() - started), "codes that do the same grouped": found,
           "accuracy %": {m: {g: {str(n): round(100 * float(v[pick[g]].mean()), 2) for n, v in by_n.items()} for g in kinds} for m, by_n in got.items()},
           "per rule %": {m: {str(n): [round(100 * float(a), 1) for a in v.mean(1)] for n, v in by_n.items()} for m, by_n in got.items()},
           "how a code was found, % known as it is, known in a view, new": {name: {g: {str(n): [round(100 * float((v[pick[g]] == k).float().mean()), 1) for k in range(3)] for n, v in by_n.items()} for g in kinds} for name, by_n in how.items()}}
    if args.out or not args.tuning:
        (args.out or args.run / "views.json").write_text(json.dumps(out))
    print(json.dumps({k: v for k, v in out.items() if k != "per rule %"}, indent=1))


if __name__ == "__main__":
    main()
