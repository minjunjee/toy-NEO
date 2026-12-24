#!/usr/bin/env python3
"""Which code of an operation's program decides what is done? For runs that hand over the programs of all pairs side by side (SPLICED_PLACE=off).
(docs/reports/2026-12-23-neo-on-arc-design.md, section 13, which holds the criteria; this script gives the numbers and judges nothing.)

An operation is one of the 7 turns and 45 exchanges of two colours, its program the code most pairs that show it alone have at each place (mdl_primitives.py).

  the codes        For every place: how many operations have a code there that no other operation has, and the share of the pairs that write an operation's code.
  put in           As "its codes beside" in mdl_primitives.py: the operation's program beside those of a task, on grids training did not hold, where the plain
                   answer is right. Then some places are given the codes of ANOTHER operation of the kind, and both answers are asked for: the operation's own and the
                   other one's. The places are one, or two neighbours where most operations have one and the same code. "chosen" takes the places at which
                   the other's answer comes most often on one half of the tasks and counts on the other half. "one kind of code": the code of ONE place is changed for
                   the other's code of that place, at every place of the operation's program where it stands.
  ordinary tasks   The programs ARC training tasks write for their own pairs, which show no operation. Where such a pair has the code of an exchange: are the
                   exchange's two colours those its output puts on the grid? "dealt": the same codes given to other tasks that write one, 300 times.

Several codes an iteration (MDLARC_NEO_PROGRAM_CODES=n): what one code is to a run with one, all n codes of an iteration are here. They stand under "iteration t", are put in
together, and "chosen" is chosen among whole iterations. Every code is besides asked for alone: place 3.2 is slot 2 of iteration 3, and these answers stand under "one slot alone".
"one kind of code" looks for a code in its own slot of every iteration, since each slot reads the codebook with a matrix of its own, and for the n codes of an iteration side by side.

    <the run's MDLARC_NEO_...> <venv>/bin/python scripts/arc/mdl_one_code.py --code <copy>/src --rules <src with spliced_programs.py> --checkpoint <run>.pt --assets <run>/assets --out x.json
"""
from __future__ import annotations

import argparse
import collections
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import mdl_model  # noqa: E402
import mdl_primitives as P  # noqa: E402
from mdl_edit_list import OPERATIONS, tokens  # noqa: E402

GROUPS = ("never met, strictly", "met")


def codes_of(alone, kind: str, steps: int) -> dict:
    """operation -> (its code at every place, the share of the pairs that have it there)"""
    out = {}
    for o in (o for o in OPERATIONS if o[0] == kind):
        rows = [v["chosen"] for (p, *_), v in alone.answered.items() if p == o]
        if rows:
            rows = np.concatenate(rows)
            most = [np.bincount(rows[:, t]) for t in range(steps)]
            out[o] = [int(n.argmax()) for n in most], [float(n.max() / n.sum()) for n in most]
    return out


def one_slot(places: tuple, slots: int) -> bool:
    """Whether these are places of one slot only, where an iteration has several."""
    return slots > 1 and len({p % slots for p in places}) == 1


def name_of(places: tuple, slots: int) -> str:
    """One code an iteration: "3", "3 and 4". Several: "3.2" for slot 2 of iteration 3, "iteration 3" and "iterations 3 and 4" for all codes of them."""
    if slots == 1:
        return " and ".join(str(p + 1) for p in places)
    if one_slot(places, slots):
        return " and ".join(f"{p // slots + 1}.{p % slots + 1}" for p in places)
    iterations = sorted({p // slots + 1 for p in places})
    return f"iteration{'s' if len(iterations) > 1 else ''} {' and '.join(map(str, iterations))}"


def heading(places: tuple, slots: int) -> str:
    return f"place {name_of(places, slots)}" if slots == 1 or one_slot(places, slots) else name_of(places, slots)


def units(steps: int, slots: int) -> list:
    """The places that are looked at as one: every place, and with several codes an iteration all places of every iteration."""
    return [(t,) for t in range(steps)] + ([tuple(range(t, t + slots)) for t in range(0, steps, slots)] if slots > 1 else [])


def about_iterations(alone, table: dict, kind: str, steps: int, slots: int) -> dict:
    """about_codes for all codes of an iteration together: an operation has them for its own when no other has the same n."""
    out = {}
    for places in units(steps, slots)[steps:]:
        at = list(places)
        n = collections.Counter(tuple(codes[p] for p in at) for codes, _ in table.values())
        share = {o: float((np.concatenate([v["chosen"] for (p, *_), v in alone.answered.items() if p == o])[:, at] == np.array(codes)[at]).all(1).mean()) for o, (codes, _) in table.items()}
        own = [o for o, (codes, _) in table.items() if n[tuple(codes[p] for p in at)] == 1]
        out[heading(places, slots)] = {"operations": len(table), "with codes no other has": len(own), "of these, written by at least 90% of the pairs": sum(share[o] >= 0.9 for o in own),
                                       "mean share of the pairs %": round(100 * float(np.mean(list(share.values()))), 1)}
    return out


def about_codes(table: dict, steps: int, slots: int = 1) -> dict:
    out = {}
    for t in range(steps):
        n = collections.Counter(codes[t] for codes, _ in table.values())
        own = [o for o, (codes, _) in table.items() if n[codes[t]] == 1]
        out[heading((t,), slots)] = {"operations": len(table), "with a code no other has": len(own), "of these, written by at least 90% of the pairs": sum(table[o][1][t] >= 0.9 for o in own),
                                 "mean share of the pairs %": round(100 * float(np.mean([share[t] for _, share in table.values()])), 1)}
    return out


def found_again(code, places: tuple, slots: int) -> list:
    """Everywhere the code of the place stands in the program. A code is read by the matrix of its slot, so with several codes an iteration it is looked for in its own slot of
    every iteration, and all codes of an iteration as they stand, side by side."""
    first = [p % slots for p in places]
    return [i + k for i in range(0, len(code), slots) if bool((code[[i + k for k in first]] == code[list(places)]).all()) for k in first]


def place_sets(tables: dict, steps: int, slots: int = 1) -> list:
    """Every single place, and two neighbours where at least eight in ten operations have the same code twice. With several codes an iteration also all places of an iteration,
    and neighbours are two iterations: one slot of both, or all slots of both."""
    every = [codes for table in tables.values() for codes, _ in table.values()]
    twice = lambda places: every and np.mean([all(c[p] == c[p + slots] for p in places) for c in every if len(c) == steps]) >= 0.8  # noqa: E731
    return units(steps, slots) + [places + tuple(p + slots for p in places) for places in units(steps, slots) if places[-1] + slots < steps and twice(places)]


def put_in(net, alone, sets: list, own: dict, unseen: dict, tasks: list, rules, spliced) -> dict:
    todo, group_of = [], {}
    plain = net.answers([net.question(own[t], p["input"], p["output"], key=(t, n), asked=p) for t in tasks for n, p in enumerate(unseen[t])])
    for q, right, written in plain:
        if not right:
            continue
        (task, number), x, y, side, reads = q["key"], q["asked"]["input"], q["asked"]["output"], P.half(q["key"][0]), written["reads"]
        pairs, rng = own[task], random.Random(f"one code {task} {number}")
        more = pairs + [{"input": [[0]], "output": [[1]]}]
        never, met = P.asked_after(task, [p["output"] for p in pairs], y, rng, rules, spliced)
        for o in never + met:
            z = rules.carried_out(o, y)
            other = rng.choice([p for p in OPERATIONS if p[0] == o[0] and p != o and rules.carried_out(p, y) not in (y, z)] or [None])
            code, wrong = alone.table.get((o, side)), alone.table.get((other, side))
            if code is None or wrong is None:
                continue
            before = P.met_all_the_same(task, [p["input"] for p in pairs] + [x], y, z, rules, spliced)
            group_of[task, number, o] = "met" if o in met else "never met" if before else "never met, strictly"
            zz = rules.carried_out(other, y)

            def ask(name, places, values):
                program = P.beside(reads, net.reads(values[None])[0])                                          # noqa: B023
                todo.append(net.question(more, x, z, key=(task, number, o, name, places, "its own answer"), program=program))          # noqa: B023
                todo.append(net.question(more, x, zz, key=(task, number, o, name, places, "the other's answer"), program=program))     # noqa: B023
            ask("all its own", None, code)
            ask("all the other's", None, wrong)
            for places in units(net.steps, net.slots) if net.book else []:   # one KIND of code: wherever the code of the place stands in the operation's program
                at, there = list(places), found_again(code, places, net.slots)
                ask("the other's code of the place, wherever its own stands", places, P.replaced(code[None], there, [*wrong[at]] * (len(there) // len(at)))[0])
                ask("all the other's, but its own code of the place there", places, P.replaced(wrong[None], there, [*code[at]] * (len(there) // len(at)))[0])
            for places in sets:
                ask("the other's codes at", places, P.replaced(code[None], list(places), wrong[list(places)])[0])
                ask("its own codes only at", places, P.replaced(wrong[None], list(places), code[list(places)])[0])
    answers = collections.defaultdict(dict)
    for q, right, _ in net.answers([q for q in todo if len(q["program"]) == q["pairs"]]):
        task, number, o, name, places, whose = q["key"]
        answers[group_of[task, number, o], o[0], name, places, whose][task, number, o] = right
    out = {}
    for group in GROUPS:
        for kind in P.KINDS:
            of = lambda name, places, whose: answers.get((group, kind, name, places, whose), {})  # noqa: E731, B023
            row = {f"{name}: {whose}": P.share_right(of(name, None, whose)) for name in ("all its own", "all the other's") for whose in ("its own answer", "the other's answer")}
            by_place = {name: {name_of(places, net.slots): {whose: P.share_right(of(name, places, whose)) for whose in ("its own answer", "the other's answer")} for places in sets}
                        for name in ("the other's codes at", "its own codes only at")}
            every = units(net.steps, net.slots)
            kinds = {name: {heading(places, net.slots): {whose: P.share_right(of(name, places, whose)) for whose in ("its own answer", "the other's answer")} for places in every}
                     for name in ("the other's code of the place, wherever its own stands", "all the other's, but its own code of the place there")} if net.book else {}
            for apart, alone_in_slot in (("", False), ("one slot alone, ", True)) if net.slots > 1 else (("", False),):
                chosen, chosen_kind = collections.defaultdict(dict), collections.defaultdict(dict)
                for side in (False, True):
                    on = lambda places, half: [r for (task, *_), r in of("the other's code of the place, wherever its own stands", places, "the other's answer").items() if P.half(task) == half]  # noqa: E731, B023
                    there = [s for s in every if one_slot(s, net.slots) == alone_in_slot and on(s, not side)]
                    if there:
                        best = max(there, key=lambda s: np.mean(on(s, not side)))
                        kinds.setdefault(f"{apart}place chosen on the other half", {})[str(side)] = best[0] + 1 if net.slots == 1 else name_of(best, net.slots)
                        for name in ("the other's code of the place, wherever its own stands", "all the other's, but its own code of the place there"):
                            for whose in ("its own answer", "the other's answer"):
                                chosen_kind[name, whose] |= {k: r for k, r in of(name, best, whose).items() if P.half(k[0]) == side}
                if kinds:
                    kinds[f"{apart}chosen"] = {f"{name}: {whose}": P.share_right(v) for (name, whose), v in chosen_kind.items()}
                picked = {}
                for side in (False, True):                                       # the places, picked on the other half of the tasks
                    on = lambda places, half: [r for (task, *_), r in of("the other's codes at", places, "the other's answer").items() if P.half(task) == half]  # noqa: E731, B023
                    there = [s for s in sets if one_slot(s, net.slots) == alone_in_slot and on(s, not side)]
                    if there:
                        best = max(there, key=lambda s: np.mean(on(s, not side)))
                        picked[str(side)] = [p + 1 for p in best] if net.slots == 1 else name_of(best, net.slots)
                        for name in by_place:
                            for whose in ("its own answer", "the other's answer"):
                                chosen[name, whose] |= {k: r for k, r in of(name, best, whose).items() if P.half(k[0]) == side}
                row |= {f"{apart}places chosen on the other half": picked, f"{apart}chosen": {f"{name} these: {whose}": P.share_right(v) for (name, whose), v in chosen.items()}}
            out[f"{group}, {kind}"] = row | {"by place": by_place, "one kind of code": kinds}
    return {"the plain answer": P.share_right({q["key"]: right for q, right, _ in plain})} | out


def put_on_the_grid(pair: dict) -> frozenset:
    """The colours of the cells that change; for an output of another size its colours without the commonest."""
    x, y = np.array(pair["input"]), np.array(pair["output"])
    if x.shape == y.shape:
        return frozenset(y[x != y].tolist())
    n = collections.Counter(y.ravel().tolist())
    return frozenset(n) - ({n.most_common(1)[0][0]} if len(n) > 1 else set())


def ordinary(net, table: dict, own: dict) -> dict:
    asked = [net.question(own[t][:-1], own[t][-1]["input"], own[t][-1]["output"], key=t) for t in sorted(own) if len(own[t]) > 1 and sum(tokens(p[k]) for p in own[t] for k in ("input", "output")) <= 4500]
    wrote = {q["key"]: w["chosen"] for q, _, w in net.answers(asked)}
    mean = lambda by: round(100 * float(np.mean([np.mean(v) for v in by.values()])), 1) if by else None  # noqa: E731   tasks weigh the same
    out = {"tasks": len(wrote)}
    for places in units(net.steps, net.slots):
        at = lambda codes: tuple(int(codes[p]) for p in places)  # noqa: E731, B023   the code of a place, or all codes of an iteration
        n = collections.Counter(at(codes) for codes, _ in table.values())
        exchange = {at(codes): frozenset(o[1:]) for o, (codes, _) in table.items() if n[at(codes)] == 1}
        rows = collections.defaultdict(list)
        for t, chosen in wrote.items():
            for code, pair in zip(map(at, chosen), own[t][:-1]):
                if code in exchange:
                    rows[t].append((exchange[code], put_on_the_grid(pair)))
        names, rng = sorted(rows), np.random.default_rng(0)
        dealt = [mean({t: [rows[u][i % len(rows[u])][0] == s for i, (_, s) in enumerate(rows[t])] for t, u in zip(names, rng.permutation(names))}) for _ in range(300)] if names else [0]
        two = {t: [codes == s for codes, s in ((exchange.get(c), put_on_the_grid(p)) for c, p in zip(map(at, w), own[t][:-1])) if len(s) == 2 and s in exchange.values()] for t, w in wrote.items()}
        two = {t: v for t, v in two.items() if v}
        out[heading(places, net.slots)] = {"exchanges with a code of their own": len(exchange), "tasks that write one": len(rows), "its two colours are exactly those of the output %": mean({t: [a == s for a, s in v] for t, v in rows.items()}),
                                     "both are among them %": mean({t: [a <= s for a, s in v] for t, v in rows.items()}), "exactly, dealt %": round(float(np.mean(dealt)), 1), "exactly, dealt, 97.5%": round(float(np.percentile(dealt, 97.5)), 1),
                                     "tasks whose output has exactly two such colours": len(two), "of these, that write the exchange's code %": mean(two)}
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("code", "rules", "checkpoint", "assets", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--tasks", type=int, default=400)
    parser.add_argument("--grids", type=int, default=16)
    parser.add_argument("--task-tokens", type=int, default=3600)
    parser.add_argument("--grid-tokens", type=int, default=900)
    parser.add_argument("--edit-grids", type=int, default=1, help="of the list of mdl_edit_list.py, which is not used here")
    parser.add_argument("--edit-tokens", type=int, default=1800)
    parser.add_argument("--shown", type=int, nargs=2, default=(16, 8))
    parser.add_argument("--tokens", type=int, default=40000)
    parser.add_argument("--memory", type=float, default=0.1)
    args = parser.parse_args()
    started, lists = time.time(), P.listed(args)
    import torch
    torch.cuda.set_per_process_memory_fraction(args.memory)
    common, model, checkpoint = mdl_model.load(args.code, args.checkpoint)
    sys.path.append(str(args.rules))
    import output_rules as rules
    import spliced_programs as spliced
    net, own, unseen = P.Network(common, model, args.tokens, True), lists["own"], lists["unseen"]
    alone = P.Alone(net, own, unseen, spliced, dict(zip(P.KINDS, args.shown)))
    tables = {kind: codes_of(alone, kind, net.steps) for kind in P.KINDS} if net.book else {}
    sets = place_sets(tables, net.steps, net.slots)
    tasks = [t for t in sorted(own) if len(own[t]) >= 2 and sum(tokens(p[k]) for p in own[t] for k in ("input", "output")) <= args.task_tokens]
    random.Random(0).shuffle(tasks)
    out = {"checkpoint": str(args.checkpoint), "epoch": checkpoint.get("epoch"), "trained with": {"output rules": checkpoint.get("output_rules"), "spliced programs": checkpoint.get("spliced")},
           "every iteration reads all codes": bool(net.at_once), "never met holds for": P.never_met_holds_for(checkpoint), "the operations alone": alone.report(),
           **({"codes an iteration": net.slots} if net.slots > 1 else {}),
           "the codes": {kind: about_codes(table, net.steps, net.slots) | about_iterations(alone, table, kind, net.steps, net.slots) for kind, table in tables.items()}, "put in": put_in(net, alone, sets, own, unseen, sorted(tasks[: args.tasks]), rules, spliced)}
    if net.book:
        out["ordinary tasks"] = ordinary(net, tables["exchange"], own)
        out["the programs"] = {" ".join(map(str, o)): codes for table in tables.values() for o, (codes, _) in table.items()}
    out["seconds"] = round(time.time() - started)
    args.out.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "the programs"}, indent=1))


if __name__ == "__main__":
    main()
