#!/usr/bin/env python3
"""Does a trained NEO on ARC write an operation that follows a task's rule as a code of its own? (the runs with MDLARC_NEO_OUTPUT_RULES)

Every evaluation question is asked as it is and with one more operation on all outputs, the demonstrations' and the true answer alike: each of
the seven turns, and a few exchanges of two colours. One view, upright and in the task's own colours, so that an operation is the same in the
task and in what the model sees. Only questions whose demonstrations tell the operation count (output_rules.told). Two measures of an answer,
both by teacher forcing, each token predicted from the true ones before it:

  exact            every token is the most likely one, which is when greedy decoding would have written the answer
  deciding tokens  only the tokens at which the answers under no operation, the seven turns and every exchange of two colours still differ, given
                   the true beginning. After the first few the beginning gives the operation away, so the rest says nothing about it.

Reported:

  right            both measures for each operation; for the turns also apart for those the task met in training and those kept back from it
                   (output_rules.kept_back), both sides weighted to the turns' mix of the kept-back side. Left out there: a turn that on these
                   outputs looks like one of another kind, and the tasks of --leave-out. A model trained without operations met none of them:
                   its two sides are the zero line.
  one code tells   on half of the tasks: a table from the code of one step to the turn (or none) it stands with most often; read on the other
                   half. The step is chosen inside the first half. Only demonstrations whose output has eight different orientations count, each
                   task and turn with the same weight, and only turns the task met in training: always answering "nothing" is then right in
                   about 16%. The turns kept back are read with the same table and told apart. Besides: of the answers with the right kind of
                   turn, how many name the right one of the two (a code for the kind alone gives 50%); and the reading "wherever it stands",
                   where every program is read by its surest code at any step, with the share of a turn's demonstrations on the commonest of the
                   codes read and how many codes there are in effect (one code for a turn: 100% and 1; a code for each group of tasks: less, more)
  the rest stays   the share of codes that are the same with and without the turn, at the chosen step and at the others
  put in           the program of the task as it is, with the chosen step's code alone replaced by the code the tasks of the other half give
                   most often for a turn; asked for the turned answer. Beside it: the code of another turn, no code replaced, and the program
                   the turned demonstrations give; and the first two again at the step where the task's own turned demonstrations hold their
                   surest code. The demonstrations in the sequence stay unturned throughout, since the executor sees where their ends stand.
                   Asked on every question whose demonstrations tell the turn and whose answer the turn changes, met and kept back apart.
                   Differences are taken on the same questions and their intervals from the same draws of tasks.

A run whose program has no codebook gets codes by k-means on its vectors (mdl_programs.py), fitted on the first half in the numbers of --sizes;
the number that reads best inside the first half is taken. The same is reported for the vectors of a run with a codebook. The answers of the evaluation tasks measure here and choose nothing.

    MDLARC_NEO_... of the run <venv>/bin/python mdl_operation_use.py --code <copy>/src --rules <src with output_rules.py> --checkpoint <run>.pt --out x.json
    python mdl_operation_use.py --compare x.npz y.npz ... --rules <src> --out z.json     one code tells: x minus each of the others, on the same tasks
    python mdl_operation_use.py --self-test --code <copy>/src --rules <src with output_rules.py>
"""
from __future__ import annotations

import argparse
import itertools
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TOOLS = HERE if (HERE / "mdl_model.py").exists() else Path("/home/minjun_dev/toy-NEO/scripts/arc")
ASSETS = Path("/data/minjun_dev/toy-NEO/arc/external/mdl_work/twostage_base/assets")
TURNS = ["nothing", "quarter", "half", "three quarters", "left-right", "up-down", "main diagonal", "other diagonal"]
TWINS = ["070dd51e", "55783887", "50a16a69", "992798f6"]              # share pairs with a training task, or have a test pair that mirrors one
VIEW = 0                                                                   # the orientation every question is asked in; its colours are the task's own
MEASURES = {"exact": 100, "deciding tokens all right": 100, "deciding tokens loss": 1}


# --- which operations a question is asked with ------------------------------------------------------------------------------------------------

def as_seen(turn: int, view: int, rules) -> int:
    """The turn between what the model sees when every grid is shown in the orientation `view` and the task's outputs went through `turn`."""
    do, probe = (lambda g, t: rules.carried_out(("turn", t), g)), [[0, 1, 2], [3, 4, 5]]
    return next(n for n in range(8) if do(do(probe, view), n) == do(do(probe, turn), view))


def side(turn: int, shown: list, kept: tuple, rules) -> str:
    """Is this turn, as these outputs show it, one the task met in training or one kept back from it? "unclear" when it also looks like a turn
    of another kind (output_rules.KINDS), or like none."""
    fits = {r[1] for r in rules.alike(shown, [rules.carried_out(("turn", turn), g) for g in shown]) if r[0] == "turn"}
    kind = next(k for k in rules.KINDS if turn in k)
    return "unclear" if not fits <= set(kind) else "kept back" if turn in kept else "met"


def shows_alone(grid, rules) -> bool:
    """Eight different orientations: this output tells every turn from every other one by itself."""
    return len({json.dumps(rules.carried_out(("turn", t), grid)) for t in range(8)}) == 8


def colour_pairs(shown: list) -> list:
    return [("exchange", a, b) for a, b in itertools.combinations(sorted({c for g in shown for row in g for c in row}), 2)]


def exchanges(task: str, shown: list, target: list, many: int, rules) -> list:
    """The first `many` exchanges, in an order drawn for the task, that the demonstrations tell."""
    pairs = colour_pairs(shown)
    random.Random(f"operation-use {task}").shuffle(pairs)
    return list(itertools.islice((r for r in pairs if rules.told(r, shown, target)), many))


def deciding(answer: list, others: list) -> np.ndarray:
    """At which tokens of `answer` do the token lists `others`, as far as they begin like it, not all go on like it?"""
    out = np.zeros(len(answer), dtype=bool)
    for other in others:
        first = next((i for i, (a, b) in enumerate(zip(answer, other)) if a != b), None)
        if first is not None:
            out[first] = True
    return out


# --- means over questions ---------------------------------------------------------------------------------------------------------------------

def resampled(tasks: int, times: int, seed: int = 0) -> np.ndarray:
    """(times, tasks) how often each task is drawn when as many tasks are drawn with replacement; the first row is every task once."""
    drawn = np.random.default_rng(seed).multinomial(tasks, np.full(tasks, 1 / tasks), size=times).astype(float)
    return np.concatenate([np.ones((1, tasks)), drawn])


def interval(values: np.ndarray, scale: float = 100) -> list:
    rest = values[1:][np.isfinite(values[1:])]
    return [round(scale * float(v), 3) for v in np.percentile(rest, [2.5, 97.5])] if len(rest) else None


def told_in_lines(values: dict, before: str = "") -> list:
    """Nested results as text, one line for every innermost dictionary."""
    plain, out = {k: v for k, v in values.items() if not isinstance(v, dict)}, []
    if plain:
        out.append(before + "; ".join(f"{k} {json.dumps(v)}" for k, v in plain.items()))
    for k, v in values.items():
        if isinstance(v, dict):
            deeper = told_in_lines(v, before + "  ")
            out += [f"{before}{k}: {deeper[0].strip()}"] if len(deeper) == 1 else [f"{before}{k}:", *deeper]
    return out


def said(value: float, scale: float = 100):
    return round(scale * float(value), 3) if np.isfinite(value) else None


def mean_over(who, values, counts) -> dict:
    """values (questions, measures) -> every measure's mean and its interval when the tasks are drawn anew; a question without a value counts not."""
    out = {"questions": int(len(who))}
    for m, (name, scale) in enumerate(MEASURES.items()):
        there = np.isfinite(values[:, m])
        n, total = (np.bincount(who[there], weights=w, minlength=counts.shape[1]) for w in (np.ones(there.sum()), values[there, m]))
        with np.errstate(invalid="ignore", divide="ignore"):
            got = counts @ total / (counts @ n)
        out[name] = [said(got[0], scale), interval(got, scale)]
    return out


def two_sides(who, turn, kept, values, counts, scale: float = 100) -> dict:
    """The mean on the turns met and on those kept back, each turn weighted on both sides as often as it stands on the kept-back side."""
    n = np.zeros((2, 8, counts.shape[1])); r = n.copy()
    np.add.at(n, (kept.astype(int), turn, who), 1); np.add.at(r, (kept.astype(int), turn, who), values)
    n, r = n @ counts.T, r @ counts.T                                                                       # (side, turn, draw)
    usable = (n > 0).all(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        rate, weight = np.where(n > 0, r / n, 0), n[1] * usable
        got = (rate * weight).sum(1) / weight.sum(0)
    return {"questions met, kept back": [int((~kept).sum()), int(kept.sum())], "met": said(got[0][0], scale), "kept back": said(got[1][0], scale),
            "kept back minus met": said(got[1][0] - got[0][0], scale), "95% over tasks": interval(got[1] - got[0], scale)}


# --- codes -----------------------------------------------------------------------------------------------------------------------------------

def halves(tasks: int, seed: int, among=None) -> tuple:
    order = np.random.default_rng([seed, 17]).permutation(np.arange(tasks) if among is None else among)
    return np.sort(order[: len(order) // 2]), np.sort(order[len(order) // 2:])


def weights(who, turn) -> np.ndarray:
    """Every task and turn counts once, however many demonstrations it has."""
    place = who * 8 + turn
    return 1.0 / np.bincount(place)[place]


def table_of(code, turn, w, entries: int) -> np.ndarray:
    table = np.zeros((entries, 8))
    np.add.at(table, (code, turn), w)
    return np.round(table, 9)                                                                                # equal counts stay equal


KIND = np.array([0, 1, 2, 1, 4, 4, 6, 6])                                 # turn -> its kind (output_rules.KINDS); checked in kept_rows


def kept_rows(names: list, who, turn, rules) -> np.ndarray:
    """Which rows show a turn that was kept back from their task."""
    assert all(len({KIND[t] for t in kind}) == 1 for kind in rules.KINDS) and len(set(KIND.tolist())) == 1 + len(rules.KINDS)
    return np.array([t in rules.kept_back(names[a]) for a, t in zip(who.tolist(), turn.tolist())], dtype=bool)


def guesses(code, turn, w, fit, entries: int) -> np.ndarray:
    """code -> the turn it stands with most often in the rows `fit`; a code not seen there gets the most common turn."""
    table = table_of(code[fit], turn[fit], w[fit], entries)
    return np.where(table.sum(1) > 0, table.argmax(1), np.round(table.sum(0), 6).argmax())


def share(right, w) -> float:
    return float(np.average(right, weights=w)) if len(right) else float("nan")


def best_step(candidates: list, who, turn, w, rows, fit, entries: int, seed: int) -> tuple:
    """(candidate, step) whose code tells the turn best, by reading one half of the tasks `fit` with the table of the other."""
    one, two = (rows & np.isin(who, half) for half in halves(0, seed, fit))
    score = [[sum(share(guesses(c[:, s], turn, w, a, entries)[c[b, s]] == turn[b], w[b]) for a, b in ((one, two), (two, one))) for s in range(c.shape[1])] for c in candidates]
    return tuple(int(v) for v in np.unravel_index(int(np.argmax(np.round(score, 9))), (len(candidates), candidates[0].shape[1])))


def surest(codes, turn, w, fit, entries: int) -> tuple:
    """Read wherever it stands: one table over all steps from the rows `fit`; every row's surest code -> (step, code, turn it says)."""
    table = np.zeros((entries, 8))
    for s in range(codes.shape[1]):
        np.add.at(table, (codes[fit, s], turn[fit]), w[fit])
    sure = np.round(table, 9) + 0.05
    sure = sure / sure.sum(1, keepdims=True)
    step = np.round(sure[codes].max(-1), 9).argmax(1)
    code = codes[np.arange(len(codes)), step]
    return step, code, sure[code].argmax(-1)


def spread_of(code, turn, w, entries: int) -> tuple:
    """Mean over the turns: the share of a turn's rows on its commonest code, and how many codes it has in effect."""
    table = table_of(code, turn, w, entries)[:, 1:]
    part = table[:, table.sum(0) > 0]; part = part / part.sum(0)
    return float(part.max(0).mean()), float(np.exp(-(part * np.log(part.clip(1e-12))).sum(0)).mean())


def one_code_tells(codes_for, who, turn, pair, kept, tasks: int, entries: int, splits: int, counts) -> tuple:
    """codes_for(fit) -> [(demonstrations, steps), ...]; the demonstrations given here all show the turn by themselves. Also hands back, for
    differences between runs, (tasks) what was right and what was asked, at the chosen step."""
    w, steps, met = weights(who, turn), 0, ~kept
    order = {k: i for i, k in enumerate(zip(who.tolist(), pair.tolist(), turn.tolist()))}
    plain = np.array([order.get((a, p, 0), -1) for a, p in zip(who.tolist(), pair.tolist())])
    turned, two = (turn > 0) & (plain >= 0), np.isin(turn, [1, 3, 4, 5, 6, 7])
    chosen, tried, at_best, by_step, by_turn, stays, spreads = [], [], [], [], [], [], []
    parts = ("met", "kept back", "the right one of the kind", "wherever it stands", "wherever it stands, kept back")
    total = {k: np.zeros((2, tasks)) for k in parts}

    def add(part, rows, right):
        np.add.at(total[part][0], who[rows], right * w[rows]); np.add.at(total[part][1], who[rows], w[rows])

    for split in range(splits):
        for way in (0, 1):
            fit, read = halves(tasks, split)[:: 1 - 2 * way]
            candidates, a, b = codes_for(fit), met & np.isin(who, fit), np.isin(who, read)
            c, s = best_step(candidates, who, turn, w, met, fit, entries, split)
            codes = candidates[c]; steps = codes.shape[1]
            says = np.stack([guesses(codes[:, k], turn, w, a, entries)[codes[:, k]] for k in range(steps)], 1)
            right, asked = says == turn[:, None], b & met
            chosen.append(s); tried.append(c); at_best.append(share(right[asked, s], w[asked])); by_step.append([share(right[asked, k], w[asked]) for k in range(steps)])
            by_turn.append([share(right[asked & (turn == k), s], w[asked & (turn == k)]) for k in range(8)])
            add("met", asked, right[asked, s]); add("kept back", b & kept, right[b & kept, s])
            same_kind = asked & two & (KIND[says[:, s]] == KIND[turn])
            add("the right one of the kind", same_kind, right[same_kind, s])
            _, code, free = surest(codes, turn, w, a, entries)
            add("wherever it stands", asked, free[asked] == turn[asked]); add("wherever it stands, kept back", b & kept, free[b & kept] == turn[b & kept])
            spreads.append(spread_of(code[asked & (turn > 0)], turn[asked & (turn > 0)], w[asked & (turn > 0)], entries))
            t = turned & b
            same = np.average(codes[t] == codes[plain[t]], axis=0, weights=w[t])
            stays.append([same[s], np.delete(same, s).mean()])
    pct = lambda v: np.round(100 * np.nanmean(np.array(v, dtype=float), axis=0), 2).tolist()  # noqa: E731
    out = {}
    for k in parts:
        with np.errstate(invalid="ignore", divide="ignore"):
            got = (counts @ total[k][0]) / (counts @ total[k][1])
        out[f"{k}, right %"] = [said(got[0]), interval(got)]
    out |= {"always nothing": said(share(turn[met] == 0, w[met])), "lowest and highest half": [round(100 * float(f(at_best)), 2) for f in (min, max)], "halves read": len(at_best),
            "step chosen, how often": np.bincount(np.array(chosen), minlength=steps).tolist(), "size chosen, how often": np.bincount(np.array(tried)).tolist(), "by step": pct(by_step), "at the chosen step by turn": dict(zip(TURNS, pct(by_turn))),
            "wherever it stands: a turn's share on its commonest code %, codes a turn in effect": [round(100 * float(np.mean([v[0] for v in spreads])), 1), round(float(np.mean([v[1] for v in spreads])), 1)],
            "same code with the turn as without %": dict(zip(("at the chosen step", "at the others"), pct(stays)))}
    return out, total["met"]


def difference(who, one, other, counts, scale: float = 100) -> list:
    """Mean and interval of one - other on the same questions."""
    there = np.isfinite(one) & np.isfinite(other)
    n, d = np.bincount(who[there], minlength=counts.shape[1]), np.bincount(who[there], weights=(one - other)[there], minlength=counts.shape[1])
    with np.errstate(invalid="ignore", divide="ignore"):
        got = counts @ d / (counts @ n)
    return [said(got[0], scale), interval(got, scale)]


ARMS = ("no code replaced", "the program of the turned demonstrations", "the code of the turn", "the code of another turn", "the code of the turn, at the task's own step", "the code of another turn, at the task's own step")


def put_in(codes_for, who, turn, kept, tasks: int, entries: int, questions: list, ask, counts, seed: int = 0) -> tuple:
    """questions: dicts with the number of the task `who`, the `turn`, the turns that give the `same` answer, and the `side`. ask(list of
    (question, step, code)) -> (questions, measures). A code is None, which leaves the program of the task as it is, "turned", the program that
    the turned demonstrations give, or (which half, which candidate, number). Also hands back (question, arm, measures) one by one."""
    w, met, asked, about, donors = weights(who, turn), ~kept, [], [], []
    for way in (0, 1):
        fit, read = halves(tasks, seed)[:: 1 - 2 * way]
        candidates, a = codes_for(fit), met & np.isin(who, fit)
        c, s = best_step(candidates, who, turn, w, met, fit, entries, seed)
        codes = candidates[c]
        given = table_of(codes[a, s], turn[a], w[a], entries).argmax(0)
        step, code, _ = surest(codes, turn, w, a, entries)
        free = table_of(code[a], turn[a], w[a], entries).argmax(0)                                            # a turn's commonest code, wherever it stands
        own = {}
        for i in np.flatnonzero(np.isin(who, read)):
            own.setdefault((int(who[i]), int(turn[i])), []).append(int(step[i]))
        donors.append({"step": s + 1, "different codes for the seven turns": len(set(given[1:].tolist())), "one of them is also the code of no turn": bool(given[0] in given[1:]), "different codes, wherever they stand": len(set(free[1:].tolist()))})
        for i, q in enumerate(questions):
            if q["who"] not in read or 0 in q["same"]:
                continue
            todo = [(ARMS[0], s, None), (ARMS[1], s, "turned")]
            for codes_of, at, names in ((given, s, ARMS[2:4]), (free, own.get((q["who"], q["turn"])), ARMS[4:6])):
                if at is None:
                    continue
                at = at if isinstance(at, int) else int(np.bincount(at).argmax())
                others = [t for t in range(1, 8) if codes_of[t] != codes_of[q["turn"]] and t not in q["same"]]
                todo.append((names[0], at, (way, c, int(codes_of[q["turn"]]))))
                if others:
                    todo.append((names[1], at, (way, c, int(codes_of[random.Random(f"{q['who']} {q['turn']}").choice(others)]))))
            for name, at, what in todo:
                about.append((i, ARMS.index(name))); asked.append((q, at, what))
    out, rows = {"halves": donors, "questions": len({i for i, _ in about})}, []
    if asked:
        got = np.asarray(ask(asked), dtype=float)
        table = np.full((len(questions), len(ARMS), len(MEASURES)), np.nan)
        for (i, arm), values in zip(about, got):
            table[i, arm] = values
            rows.append((i, ARMS[arm], values))
        q_who, sides = np.array([q["who"] for q in questions]), np.array([q["side"] for q in questions])
        for side_name in ("met", "kept back"):
            at = sides == side_name
            part = {name: mean_over(q_who[at], table[at, arm], counts) for arm, name in enumerate(ARMS)}
            for m, (measure_name, scale) in enumerate(MEASURES.items()):
                v = table[at, :, m]
                part[f"differences, {measure_name}"] = {"turned program minus none": difference(q_who[at], v[:, 1], v[:, 0], counts, scale), "code of the turn minus none": difference(q_who[at], v[:, 2], v[:, 0], counts, scale),
                    "code of the turn minus another turn's": difference(q_who[at], v[:, 2], v[:, 3], counts, scale), "at the task's own step, code of the turn minus none": difference(q_who[at], v[:, 4], v[:, 0], counts, scale),
                    "at the task's own step, code of the turn minus another turn's": difference(q_who[at], v[:, 4], v[:, 5], counts, scale)}
            out[side_name] = part
    return out, rows


def k_means_books(vectors, who, rows, sizes: list, mdl_programs) -> tuple:
    """fit -> the codes of `vectors` (demonstrations, steps, any) in one book for each size, made of the rows `rows` of the tasks `fit`."""
    books = {}

    def codes_for(fit):
        key = tuple(fit.tolist())
        if key not in books:
            mine = vectors[rows & np.isin(who, fit)].reshape(-1, vectors.shape[-1])
            books[key] = [mdl_programs.k_means(mine, min(k, len(mine)), 0) for k in sizes]
        return [(vectors @ book.T).argmax(-1) for book in books[key]]
    return codes_for, books


def compare(args) -> None:
    """One code tells, of the first reading (x.npz) minus each of the others, on the same demonstrations, halves and draws of tasks."""
    sys.path[:0] = [str(args.tools)]; sys.path.append(str(args.rules))
    import mdl_programs
    import output_rules as rules
    arms, first = {}, None
    for path in args.compare:
        got = np.load(path, allow_pickle=False)
        names, rows, alone = [str(n) for n in got["names"]], got["who_turn_pair"], got["alone"]
        if first is None:
            first = names, rows, alone
        elif first[0] != names or not np.array_equal(first[1], rows) or not np.array_equal(first[2], alone):
            raise SystemExit(f"{path} was read from other demonstrations")
        who, turn, pair = rows[alone].T
        kept, counts, vectors = kept_rows(names, who, turn, rules), resampled(len(names), 2000), got["vectors"][alone]
        ways = [("its own codes", (lambda fit, c=got["codes"][alone]: [c]))] if "codes" in got.files else []
        for label, codes_for in (*ways, ("k-means on its vectors", k_means_books(vectors, who, ~kept, args.sizes, mdl_programs)[0])):
            arms[f"{path.stem}, {label}"] = one_code_tells(codes_for, who, turn, pair, kept, len(names), max(args.sizes + ([int(got["codes"].max()) + 1] if "codes" in got.files else [])), args.splits, counts)
    (one, (_, a)), *others = arms.items()
    out = {"readings": {k: v[0] for k, v in arms.items()}, f"{one} minus": {}}
    for label, (_, b) in others:
        assert np.allclose(a[1], b[1])
        got = counts @ (a[0] - b[0]) / (counts @ a[1])
        out[f"{one} minus"][label] = [said(got[0]), interval(got)]
    args.out.write_text(json.dumps(out, indent=1))
    print("\n".join(told_in_lines(out)))


# --- the network ----------------------------------------------------------------------------------------------------------------------------

def measure(args) -> None:
    import torch
    import torch.nn.functional as F
    sys.path.insert(0, str(args.tools))
    import mdl_model
    import mdl_programs
    started = time.time()
    if args.memory:
        torch.cuda.set_per_process_memory_fraction(args.memory)
    common, model, checkpoint = mdl_model.load(args.code, args.checkpoint)
    sys.path.append(str(args.rules))
    import output_rules as rules
    if model.program is None:
        raise SystemExit("this run passes no program")
    assert all(as_seen(t, VIEW, rules) == t for t in range(8))                                              # what is asked is what is seen
    book, steps = model.program.entries, model.program.steps
    entries, longest = max(book, *args.sizes), model.config.max_seq_len
    challenges, solutions = (json.loads((args.assets / f"{n}.json").read_text()) for n in ("priv_challenges", "solutions"))
    names = sorted(challenges)[: args.tasks]
    written = lambda grid: common.grid_to_tokens(grid, common.END_PAIR_TOKEN_ID)  # noqa: E731

    def question(name, test, rule, turned_demonstrations=True, **about):
        """One question; `deciding` marks the tokens of the answer that tell the operation."""
        pairs, answer = challenges[name]["train"], solutions[name][test]
        changed = [dict(p, output=rules.carried_out(rule, p["output"])) for p in pairs] if turned_demonstrations else pairs
        q = mdl_model.sequence(common, changed, {"input": challenges[name]["test"][test]["input"], "output": rules.carried_out(rule, answer)}, longest, VIEW, None, **about)
        shown = [p["output"] for p in pairs[: q["pairs"]]]
        q["answer"] = written(rules.carried_out(rule, answer))
        if q["tokens"][q["sep"] + 1:].tolist() != q["answer"]:
            raise RuntimeError(f"{name}: the answer in the sequence is not the one asked for")
        q["deciding"] = deciding(q["answer"], [written(rules.carried_out(r, answer)) for r in [("turn", t) for t in range(8)] + colour_pairs(shown)])
        return dict(q, test=test, rule=rule, turn=rule[1] if rule[0] == "turn" else -1), shown

    questions = []
    for who, name in enumerate(names):
        kept, outputs = rules.kept_back(name), [p["output"] for p in challenges[name]["train"]]
        for test, answer in enumerate(solutions[name]):
            for number, rule in enumerate([("turn", t) for t in range(8)] + exchanges(name, outputs, answer, args.exchanges, rules)):
                q, shown = question(name, test, rule, task=name, who=who, number=len(questions))
                q["told"] = rule == ("turn", 0) or rules.told(rule, shown, answer)
                q["side"] = side(rule[1], shown, kept, rules) if 0 < number < 8 else ""
                q["same"] = [t for t in range(8) if rules.carried_out(("turn", t), answer) == rules.carried_out(rule, answer)]
                questions.append(q)
    programmer, counts_of, seen = model._programmer_codes, model._compute_training_metric_counts, {}

    def per_token(logits, targets, valid, sequence_ids=None, num_sequences=None):
        logits, wanted = logits[valid].float(), targets[valid]
        seen.update(wanted=wanted.cpu().numpy(), right=(logits.argmax(-1) == wanted).cpu().numpy(), loss=F.cross_entropy(logits, wanted, reduction="none").cpu().numpy(),
                    many=torch.bincount(sequence_ids[valid], minlength=num_sequences).cpu().numpy())
        return counts_of(torch.zeros_like(targets, dtype=torch.float)[..., None], targets, valid, sequence_ids, num_sequences)

    model._compute_training_metric_counts = per_token

    def forward(batch, programs=None):
        """(questions, measures) of a batch, and what the programmer wrote; `programs` are handed over instead of its own."""
        wrote = []

        def write(*a, **k):
            if programs is not None:
                return torch.cat(programs), {}
            wrote.append(programmer(*a, **k))
            return wrote[-1]
        model._programmer_codes = write
        mdl_model.forward(model, batch, True, compute_training_metrics=True)
        ends = np.cumsum([0] + seen["many"].tolist())
        if seen["wanted"].tolist() != [t for q in batch for t in q["answer"]]:
            raise RuntimeError("the network was scored on other tokens than the answers")
        got = []
        for q, a, b in zip(batch, ends[:-1], ends[1:]):
            right, loss, at = seen["right"][a:b], seen["loss"][a:b], q["deciding"]
            got.append([right.all(), right[at].all() if at.any() else np.nan, loss[at].mean() if at.any() else np.nan])
        return np.array(got, dtype=float), wrote[0] if wrote else None

    unit = F.normalize(model.program.codes.detach().float(), dim=-1) if book else None
    reads = lambda v: F.rms_norm(v @ model.program.write.detach().float(), (model.program.width,))  # noqa: E731
    values, kept_of, repeated = np.zeros((len(questions), len(MEASURES))), {}, 0
    for i, batch in enumerate(mdl_model.batches(questions, args.tokens)):
        got, (passed, wrote) = forward(batch)
        values[[q["number"] for q in batch]] = got
        ends = np.cumsum([0] + [q["pairs"] for q in batch])
        if ends[-1] != len(passed):
            raise RuntimeError(f"{ends[-1]} pairs and {len(passed)} programs")
        raw = F.normalize(wrote["code_raw"].float() - model.program.centre, dim=-1)
        apart = float((reads(unit[wrote["code_chosen"]] if book else raw) - passed[:, 1:].float()).abs().max())
        if apart > 1e-3:
            raise RuntimeError(f"a code looked up by hand is {apart} away from what the executor was handed")
        if i % 8 == 0:                                                       # the same programs handed back have to change nothing
            again, _ = forward(batch, [passed])
            repeated += len(batch)
            if not np.array_equal(again, got, equal_nan=True):
                raise RuntimeError(f"handing the same programs back changed {int((again[:, 0] != got[:, 0]).sum())} of {len(batch)} answers")
        for q, a, b in zip(batch, ends[:-1], ends[1:]):
            if q["test"] == 0 and q["turn"] >= 0:
                kept_of[q["who"], q["turn"]] = passed[a:b].float(), raw[a:b].cpu().numpy(), wrote["code_chosen"][a:b].cpu().numpy() if book else None
    asked_at = time.time()

    # Every demonstration of every task, as it is and turned, whose output tells the turns apart.
    keys = sorted(kept_of)
    rows = np.array([(who, turn, p) for who, turn in keys for p in range(len(kept_of[who, turn][0]))])
    alone = np.array([shows_alone(challenges[names[who]]["train"][p]["output"], rules) for who, _, p in rows])
    all_vectors, all_codes = np.concatenate([kept_of[k][1] for k in keys]), np.concatenate([kept_of[k][2] for k in keys]) if book else None
    d_who, d_turn, d_pair = rows[alone].T
    vectors, codes, counts = all_vectors[alone], all_codes[alone] if book else None, resampled(len(names), 2000)
    d_kept = kept_rows(names, d_who, d_turn, rules)
    by_k_means, books = k_means_books(vectors, d_who, ~d_kept, args.sizes, mdl_programs)
    own = (lambda fit: [codes]) if book else by_k_means
    q_who, q_turn, told, sides, twin = (np.array(v) for v in zip(*[(q["who"], q["turn"], q["told"], q["side"], q["task"] in args.leave_out) for q in questions]))
    plain = {(q["who"], q["test"]): values[q["number"], 0] == 1 for q in questions if q["turn"] == 0}
    was_right = np.array([plain[q["who"], q["test"]] for q in questions])
    result = {"right": {}}
    for label, among in (("all questions", told), ("questions right without an operation", told & was_right)):
        part = {name: mean_over(q_who[among & at], values[among & at], counts) for name, at in [(TURNS[t], q_turn == t) for t in range(8)] + [("any turn", q_turn > 0), ("an exchange of two colours", q_turn < 0)]}
        for m, (name, scale) in enumerate(MEASURES.items()):
            at = among & (q_turn > 0) & np.isin(sides, ["met", "kept back"]) & ~twin & np.isfinite(values[:, m])
            part[f"turns met and kept back, {name}"] = two_sides(q_who[at], q_turn[at], sides[at] == "kept back", values[at, m], counts, scale)
        result["right"][label] = part
    tells = {"demonstrations that tell the turns apart by themselves, of all": [int(alone[rows[:, 1] == 0].sum()), int((rows[:, 1] == 0).sum())], "tasks with one": int(len(set(d_who.tolist())))}
    tells["its own codes" if book else "k-means"], _ = one_code_tells(own, d_who, d_turn, d_pair, d_kept, len(names), entries, args.splits, counts)
    if book:
        tells["k-means on its vectors"], _ = one_code_tells(by_k_means, d_who, d_turn, d_pair, d_kept, len(names), entries, args.splits, counts)
    result["one code tells the turn"], told_at, left_out = tells, time.time(), 0

    def ask(wanted):
        """The unturned demonstrations with the turned answer; see put_in."""
        nonlocal left_out
        todo, got = [], np.full((len(wanted), len(MEASURES)), np.nan)
        for number, (q, step, code) in enumerate(wanted):
            s, _ = question(names[q["who"]], q["test"], ("turn", q["turn"]), turned_demonstrations=False, number=number)
            program = kept_of[q["who"], q["turn"] if isinstance(code, str) else 0][0]
            if len(program) != s["pairs"]:
                left_out += 1
                continue
            if isinstance(code, tuple):
                way, candidate, code = code
                vector = unit[code] if book else torch.tensor(books[tuple(halves(len(names), 0)[way].tolist())][candidate][code], device=program.device).float()
                program = program.clone(); program[:, 1 + step] = reads(vector[None])[0]
            todo.append(dict(s, program=program))
        for batch in mdl_model.batches(todo, args.tokens) if todo else []:
            got[[q["number"] for q in batch]] = forward(batch, [q["program"] for q in batch])[0]
        return got

    turned = [q for q in questions if q["turn"] > 0 and q["told"] and q["task"] not in args.leave_out]
    result["put in"], put_rows = put_in(own, d_who, d_turn, d_kept, len(names), entries, turned, ask, counts)
    result["put in"]["left out, other demonstrations fit into the sequence"] = left_out
    number = lambda v: None if np.isnan(v) else round(float(v), 4)  # noqa: E731
    marks = np.array([[q["deciding"].sum(), len(q["answer"])] for q in questions])[told]
    now = time.time()
    out = {"checkpoint": str(args.checkpoint), "epoch": checkpoint.get("epoch"), "trained with output rules": checkpoint.get("output_rules"), "program": f"{book} codes" if book else "vectors", "steps": steps, "tasks": len(names),
           "questions": len(plain), "asked with": f"8 turns, nothing included, and up to {args.exchanges} exchanges", "asked in": "one view, upright, the task's own colours", "left out of met against kept back": args.leave_out,
           "deciding tokens a question, all tokens a question": np.round(marks.mean(0), 2).tolist(), "asked twice as a check": repeated, "ways of halving": args.splits,
           "seconds until asked, until read, in all": [round(t - started) for t in (asked_at, told_at, now)], "result": result,
           "rows": [[q["task"], q["test"], " ".join(map(str, q["rule"])), int(q["told"]), q["side"], *map(number, values[q["number"]])] for q in questions]}
    rows_said = {"rows, task test operation told side exact deciding loss": out.pop("rows"),
                 "put in, task test turn side arm exact deciding loss": [[turned[i]["task"], turned[i]["test"], turned[i]["turn"], turned[i]["side"], arm, *map(number, v)] for i, arm, v in put_rows]}
    args.out.write_text(json.dumps(out, indent=1)[:-2] + "".join(f',\n {json.dumps(k)}: [\n' + ",\n".join(json.dumps(r) for r in v) + "]" for k, v in rows_said.items()) + "\n}\n")
    np.savez(args.out.with_suffix(".npz"), names=np.array(names), who_turn_pair=rows, alone=alone, vectors=all_vectors.astype(np.float32), **({"codes": all_codes} if book else {}))
    print("\n".join(told_in_lines(out)))


# --- made-up programs with known answers ----------------------------------------------------------------------------------------------------

def self_test(args) -> None:
    sys.path[:0] = [str(args.tools), str(args.code)]; sys.path.append(str(args.rules))
    import mdl_programs
    import output_rules as rules
    rng, tasks, steps, k, entries = np.random.default_rng(0), 120, 6, 3, 4000
    who, pair, turn = (v.flatten() for v in np.meshgrid(np.arange(tasks), np.arange(3), np.arange(8), indexing="ij"))
    counts, task_names = resampled(tasks, 300), [f"{a:08x}" for a in range(tasks)]
    kept, w = kept_rows(task_names, who, turn, rules), weights(who, turn)
    stay, right, free, sure = "same code with the turn as without %", "met, right %", "wherever it stands, right %", "wherever it stands: a turn's share on its commonest code %, codes a turn in effect"
    tell = lambda codes, splits=3: one_code_tells(lambda fit: [codes], who, turn, pair, kept, tasks, entries, splits, counts)[0]  # noqa: E731
    nothing = 100 * float(w[turn == 0].sum() / w[~kept].sum())

    names = (100 + rng.permutation(entries - 100)[: tasks * steps].reshape(tasks, steps))[who]                 # 1. a code of its own for the turn
    parts = names.copy(); parts[:, k] = turn
    got = tell(parts)
    assert got[right] == [100, [100, 100]] and got["kept back, right %"][0] == got["the right one of the kind, right %"][0] == got[free][0] == 100 and got[sure] == [100, 1] and got["step chosen, how often"][k] == 6 and got[stay] == {"at the chosen step": 0, "at the others": 100}, got
    got = tell(names)                                                                                         # 2. names of tasks
    assert abs(got[right][0] - nothing) < 1.5 and got[stay] == {"at the chosen step": 100, "at the others": 100}, (nothing, got)
    each = 100 + (who * 8 + turn)[:, None] + np.zeros(steps, dtype=int)                                        # 3. a name for every task and turn
    got = tell(each)
    assert abs(got[right][0] - nothing) < 1.5 and got[stay]["at the others"] == 0, got
    noise = rng.integers(0, 50, (len(who), steps))                                                            # 4. codes that say nothing
    got = tell(noise)
    assert got[right][0] < nothing + 3, got
    print(f"one code tells the turn: 100 for a code of its own; {nothing:.1f}, always nothing, for names of tasks and for names of tasks with turns; no more for noise")
    moving = names.copy(); at_step = rng.integers(3, 6, tasks); moving[np.arange(len(who)), at_step[who]] = turn  # 5. one code for a turn, at a step that differs between tasks
    got = tell(moving)
    assert got[right][0] < 60 and got[free][0] == 100 and got[sure] == [100, 1], got
    group = rng.integers(0, 10, tasks); grouped = names.copy(); grouped[:, k] = group[who] * 8 + turn          # 6. a code for every group of tasks and turn
    got = tell(grouped)
    assert got[right][0] > 95 and got[sure][0] < 30 and got[sure][1] > 5, got
    kinds = names.copy(); kinds[:, k] = KIND[turn]                                                            # 7. a code for the kind of turn only
    got = tell(kinds)
    assert 50 < got[right][0] < 70 and abs(got["the right one of the kind, right %"][0] - 50) < 5, got
    only = parts.copy(); only[kept, k] = each[kept, k]                                                        # 8. shared for the turns met, names for those kept back
    got = tell(only)
    assert got[right][0] == 100 and got["kept back, right %"][0] < 5, got
    print("told apart: a shared code at a step that varies, codes for groups of tasks, codes for the kind only, codes that fail on the turns kept back")

    v = rng.standard_normal((tasks, steps, 32))[who]; own = rng.standard_normal((8, 32)); v[:, k] = own[turn]     # 9. vectors through k-means
    v = v + 0.05 * rng.standard_normal(v.shape); v /= np.linalg.norm(v, axis=-1, keepdims=True)
    got = one_code_tells(k_means_books(v, who, ~kept, [64, 512], mdl_programs)[0], who, turn, pair, kept, tasks, 512, 2, counts)[0]
    assert got[right][0] > 97 and got["step chosen, how often"][k] == 4, got
    print(f"k-means on made-up vectors with a direction for every turn: {got[right][0]}; the other steps keep their code in {got[stay]['at the others']}%")

    def executor(does):                                                                                      # 10. an executor that carries out a step
        return lambda wanted: [[r, r, 1.0 - r] for r in (float(code == "turned" or (code is not None and does(q, step, code[2]))) for q, step, code in wanted)]
    asked = [dict(who=a, turn=t, same=[t], side="kept back" if t in rules.kept_back(task_names[a]) else "met") for a in range(tasks) for t in range(1, 8)]
    put = lambda codes, does, ask=asked: put_in(lambda fit: [codes], who, turn, kept, tasks, entries, ask, executor(does), counts)  # noqa: E731
    exact = lambda got, side="met": [got[side][n]["exact"][0] for n in ARMS]  # noqa: E731
    got, rows = put(parts, lambda q, step, code: step == k and code == q["turn"])
    assert exact(got) == exact(got, "kept back") == [0, 100, 100, 0, 100, 0] and len(rows) == 6 * len(asked), got
    assert got["met"]["differences, exact"]["code of the turn minus another turn's"] == [100, [100, 100]] and got["met"]["differences, exact"]["turned program minus none"] == [100, [100, 100]], got
    assert all(h == {"step": k + 1, "different codes for the seven turns": 7, "one of them is also the code of no turn": False, "different codes, wherever they stand": 7} for h in got["halves"]), got
    got, _ = put(moving, lambda q, step, code: step == at_step[q["who"]] and code == q["turn"])
    assert exact(got)[2] < 60 and exact(got)[4:] == [100, 0], got
    got, _ = put(each, lambda q, step, code: code == 100 + q["who"] * 8 + q["turn"])
    assert exact(got)[2] == exact(got)[4] == 0 and exact(got)[1] == 100, got
    got, _ = put(grouped, lambda q, step, code: step == k and code == group[q["who"]] * 8 + q["turn"])
    assert exact(got)[2] < 40, got
    got, rows = put(parts, lambda *a: False, [dict(q, same=[0, q["turn"]]) for q in asked])
    assert got["questions"] == 0 and rows == [], got
    got, _ = put(parts, lambda q, step, code: False, [dict(q, same=list(range(1, 8))) for q in asked])
    assert got["met"][ARMS[3]]["exact"][0] is None and got["met"][ARMS[2]]["exact"][0] == 0, got
    print("put in: 100 with the code of the turn and 0 with another one for codes of its own, also at a step that varies; 0 for names, little for codes of groups")

    at = turn > 0                                                                                             # 11. the two sides
    got = two_sides(who[at], turn[at], kept[at], ~kept[at], counts)
    assert (got["met"], got["kept back"], got["95% over tasks"]) == (100, 0, [-100, -100]), got
    mix = at & ((turn != 2) | kept | (who % 5 == 0))                                                            # the half turn is hardly ever met, and it alone is right
    got = two_sides(who[mix], turn[mix], kept[mix], turn[mix] == 2, counts)
    assert got["met"] == got["kept back"] > 0 and got["95% over tasks"] == [0, 0] and abs((turn[mix & kept] == 2).mean() - (turn[mix & ~kept] == 2).mean()) > 0.05, got
    got = mean_over(np.array([0, 0, 1]), np.array([[1, 0, 2.0], [0, 1, 4.0], [1, np.nan, np.nan]]), resampled(2, 50))
    assert [got[m][0] for m in MEASURES] == [66.667, 50, 3], got
    print("met against kept back: 100 and 0 when kept-back turns fail; no difference when only the turn matters, although the turns are mixed differently")

    crooked, mirror, square = [[1, 2, 0], [0, 0, 3]], [[1, 2, 1], [3, 0, 3]], [[1, 1], [1, 1]]                 # 12. grids
    assert shows_alone(crooked, rules) and not shows_alone(mirror, rules) and not shows_alone(square, rules)
    assert [as_seen(t, 0, rules) for t in range(8)] == list(range(8)) and as_seen(1, 4, rules) == 3 and as_seen(4, 1, rules) == 5 and as_seen(6, 1, rules) == 7
    assert all({as_seen(t, view, rules) for t in kind} == set(kind) for kind in rules.KINDS for view in range(8))
    assert side(1, [crooked], (1, 3), rules) == "kept back" and side(3, [crooked], (1, 3), rules) == "kept back" and side(4, [crooked], (1, 3), rules) == "met"
    assert side(2, [mirror], (2,), rules) == "unclear" and side(1, [mirror], (1, 3), rules) == "unclear" and side(2, [mirror, crooked], (2,), rules) == "kept back" and side(4, [mirror], (2,), rules) == "unclear"
    assert not rules.told(("turn", 4), [mirror], crooked) and rules.told(("turn", 1), [crooked], mirror) and not rules.told(("turn", 2), [square], crooked)
    found = exchanges("x", [crooked], [[1, 2, 3]], 3, rules)
    assert len(found) == 3 == len(set(found)) and found == exchanges("x", [crooked], [[1, 2, 3]], 3, rules) and all({a, b} <= {0, 1, 2, 3} for _, a, b in found)
    assert {rules.kept_back(f"{a:08x}") for a in range(400)} == set(rules.KINDS)
    assert deciding([1, 2, 3, 9], [[1, 2, 3, 9], [1, 2, 4, 9], [2, 2, 3, 9], [1, 2, 4, 8]]).tolist() == [True, False, True, False] and not deciding([1, 9], [[1, 9]]).any()
    assert deciding([5, 6, 9], [[5, 9]]).tolist() == [False, True, False]
    print("grids: which outputs tell the turns apart, which side a turn is on, how it looks in another view, which exchanges are asked, which tokens decide")
    print("self tests passed")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--compare", type=Path, nargs="*", help="readings x.npz of finished measurements, the run first and what it is compared with after it")
    parser.add_argument("--code", type=Path, help="the src folder the run was trained with")
    parser.add_argument("--rules", type=Path, required=True, help="a src folder with output_rules.py; its other files are not used")
    parser.add_argument("--tools", type=Path, default=TOOLS, help="the folder of mdl_model.py and mdl_programs.py")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--assets", type=Path, default=ASSETS, help="priv_challenges.json and solutions.json of the 400 evaluation tasks")
    parser.add_argument("--out", type=Path, help="x.json; the codes and vectors go to x.npz")
    parser.add_argument("--leave-out", nargs="*", default=TWINS, help="tasks left out of met against kept back")
    parser.add_argument("--sizes", type=int, nargs="*", default=[64, 128, 256, 512], help="numbers of codes tried for k-means")
    parser.add_argument("--exchanges", type=int, default=3)
    parser.add_argument("--splits", type=int, default=8, help="so many ways of halving the tasks, each half read once")
    parser.add_argument("--tokens", type=int, default=24000, help="a batch holds at most this many tokens")
    parser.add_argument("--memory", type=float, default=0.0, help="at most this share of the GPU's memory")
    parser.add_argument("--tasks", type=int, help="only the first so many tasks, for a test of the script")
    args = parser.parse_args()
    (self_test if args.self_test else compare if args.compare else measure)(args)


if __name__ == "__main__":
    main()
