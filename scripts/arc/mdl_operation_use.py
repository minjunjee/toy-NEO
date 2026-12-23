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
                   half. Eight answers, equally often, so guessing is right in 12.5%. The step is chosen inside the first half. Only
                   demonstrations whose output has eight different orientations count, each task with the same weight.
  the rest stays   the share of codes that are the same with and without the turn, at the chosen step and at the others
  put in           the program of the task as it is, with the chosen step's code alone replaced by the code the tasks of the other half give
                   most often for a turn; asked for the turned answer. Beside it: the code of another turn, no code replaced, and the program
                   the turned demonstrations give. The demonstrations in the sequence stay unturned throughout, since the executor sees where
                   their ends stand. Once on questions the model answers right both as they are and turned, once on every question.

A run whose program has no codebook gets codes by k-means on its vectors (mdl_programs.py), as many as --entries, fitted on the first half. The
same is reported for the vectors of a run with a codebook. The answers of the evaluation tasks measure here and choose nothing.

    MDLARC_NEO_... of the run <venv>/bin/python mdl_operation_use.py --code <copy>/src --rules <src with output_rules.py> --checkpoint <run>.pt --out x.json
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


def told_by(code, who, turn, w, fit, read, entries: int):
    """(right or not, weight, task) of every demonstration of the tasks `read`, its turn guessed by the table of the tasks `fit`."""
    a, b = np.isin(who, fit), np.isin(who, read)
    table = table_of(code[a], turn[a], w[a], entries)
    guess = np.where(table.sum(1) > 0, table.argmax(1), table.sum(0).argmax())
    return guess[code[b]] == turn[b], w[b], who[b]


def mean_of(got) -> float:
    return float(np.average(got[0], weights=got[1])) if len(got[0]) else float("nan")


def best_step(codes, who, turn, w, fit, entries: int, seed: int) -> int:
    """The step whose code tells the turn best, by reading one half of the tasks `fit` with the table of the other."""
    one, two = halves(0, seed, fit)
    return int(np.argmax([mean_of(told_by(codes[:, s], who, turn, w, one, two, entries)) + mean_of(told_by(codes[:, s], who, turn, w, two, one, entries)) for s in range(codes.shape[1])]))


def one_code_tells(codes_for, who, turn, pair, tasks: int, entries: int, splits: int, counts) -> dict:
    """codes_for(fit) -> (demonstrations, steps); the demonstrations given here all show the turn by themselves."""
    w, steps = weights(who, turn), 0
    order = {k: i for i, k in enumerate(zip(who.tolist(), pair.tolist(), turn.tolist()))}
    plain = np.array([order.get((a, p, 0), -1) for a, p in zip(who.tolist(), pair.tolist())])
    turned = (turn > 0) & (plain >= 0)
    chosen, at_best, by_step, by_turn, stays, total = [], [], [], [], [], np.zeros((2, tasks))
    for split in range(splits):
        for way in (0, 1):
            fit, read = halves(tasks, split)[:: 1 - 2 * way]
            codes = codes_for(fit); steps = codes.shape[1]
            s = best_step(codes, who, turn, w, fit, entries, split)
            got = [told_by(codes[:, k], who, turn, w, fit, read, entries) for k in range(steps)]
            chosen.append(s); at_best.append(mean_of(got[s])); by_step.append([mean_of(g) for g in got])
            t = turn[np.isin(who, read)]
            by_turn.append([mean_of([v[t == k] for v in got[s]]) for k in range(8)])
            np.add.at(total[0], got[s][2], got[s][0] * got[s][1]); np.add.at(total[1], got[s][2], got[s][1])
            b = turned & np.isin(who, read)
            same = np.average(codes[b] == codes[plain[b]], axis=0, weights=w[b])
            stays.append([same[s], np.delete(same, s).mean()])
    with np.errstate(invalid="ignore", divide="ignore"):
        spread = (counts @ total[0]) / (counts @ total[1])
    pct = lambda v: np.round(100 * np.nanmean(np.array(v, dtype=float), axis=0), 2).tolist()  # noqa: E731
    return {"right %": pct(at_best), "95% over tasks": interval(spread), "lowest and highest half": [round(100 * float(f(at_best)), 2) for f in (min, max)], "guessing": 12.5, "halves read": len(at_best),
            "step chosen, how often": np.bincount(np.array(chosen), minlength=steps).tolist(), "by step": pct(by_step), "at the chosen step by turn": dict(zip(TURNS, pct(by_turn))),
            "same code with the turn as without %": dict(zip(("at the chosen step", "at the others"), pct(stays)))}


def put_in(codes_for, who, turn, tasks: int, entries: int, questions: list, ask, counts, seed: int = 0) -> dict:
    """questions: dicts with the number of the task `who` and the `turn`. ask(list of (question, step, code)) -> (questions, measures). A code is
    None, which leaves the program of the task as it is, "turned", the program that the turned demonstrations give, or (which half, number)."""
    w, asked, about, donors = weights(who, turn), [], [], []
    for way in (0, 1):
        fit, read = halves(tasks, seed)[:: 1 - 2 * way]
        codes = codes_for(fit); s = best_step(codes, who, turn, w, fit, entries, seed)
        a = np.isin(who, fit)
        given = table_of(codes[a, s], turn[a], w[a], entries).argmax(0)
        donors.append({"step": s + 1, "different codes for the seven turns": len(set(given[1:].tolist())), "one of them is also the code of no turn": bool(given[0] in given[1:])})
        for q in questions:
            if q["who"] in read:
                others = [t for t in range(1, 8) if given[t] != given[q["turn"]]]
                wrong = given[random.Random(f"{q['who']} {q['turn']}").choice(others)] if others else None
                for name, code in (("the code of the turn", given[q["turn"]]), ("the code of another turn", wrong), ("no code replaced", None), ("the program of the turned demonstrations", "turned")):
                    if name != "the code of another turn" or wrong is not None:
                        about.append((name, q["who"], wrong is not None)); asked.append((q, s, code if code is None or isinstance(code, str) else (way, int(code))))
    out = {"halves": donors, "questions": len(questions)}
    if asked:
        got = np.asarray(ask(asked), dtype=float)
        names, tasks_of, differ = (np.array(v) for v in zip(*about))
        for name in dict.fromkeys(names.tolist()):
            out[name] = mean_over(tasks_of[names == name], got[names == name], counts)
        both = (names == "the code of the turn") & differ                            # the questions "the code of another turn" could be asked on
        out["the code of the turn, where another turn has another code"] = mean_over(tasks_of[both], got[both], counts)
    return out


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
    entries, longest = book or args.entries, model.config.max_seq_len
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
    vectors, codes, counts, books = all_vectors[alone], all_codes[alone] if book else None, resampled(len(names), 2000), {}

    def by_k_means(fit):
        key = tuple(fit.tolist())
        if key not in books:
            mine = vectors[np.isin(d_who, fit)].reshape(-1, vectors.shape[-1])
            books[key] = mdl_programs.k_means(mine, min(entries, len(mine)), 0)
        return (vectors @ books[key].T).argmax(-1)

    own = (lambda fit: codes) if book else by_k_means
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
    tells["its own codes" if book else f"k-means, {entries} codes"] = one_code_tells(own, d_who, d_turn, d_pair, len(names), entries, args.splits, counts)
    if book:
        tells[f"k-means on its vectors, {entries} codes"] = one_code_tells(by_k_means, d_who, d_turn, d_pair, len(names), entries, args.splits, counts)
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
                half = halves(len(names), 0)[code[0]]
                vector = unit[code[1]] if book else torch.tensor(books[tuple(half.tolist())][code[1]], device=program.device).float()
                program = program.clone(); program[:, 1 + step] = reads(vector[None])[0]
            todo.append(dict(s, program=program))
        for batch in mdl_model.batches(todo, args.tokens) if todo else []:
            got[[q["number"] for q in batch]] = forward(batch, [q["program"] for q in batch])[0]
        return got

    turned = [q for q in questions if q["turn"] > 0 and q["told"]]
    result["put in"] = {"questions right as they are and turned": put_in(own, d_who, d_turn, len(names), entries, [q for q in turned if values[q["number"], 0] == 1 and plain[q["who"], q["test"]]], ask, counts),
                        "every question that tells the turn": put_in(own, d_who, d_turn, len(names), entries, turned, ask, counts)}
    result["put in"]["left out, other demonstrations fit into the sequence"] = left_out
    marks = np.array([[q["deciding"].sum(), len(q["answer"])] for q in questions])[told]
    now = time.time()
    out = {"checkpoint": str(args.checkpoint), "epoch": checkpoint.get("epoch"), "trained with output rules": checkpoint.get("output_rules"), "program": f"{book} codes" if book else "vectors", "steps": steps, "tasks": len(names),
           "questions": len(plain), "asked with": f"8 turns, nothing included, and up to {args.exchanges} exchanges", "asked in": "one view, upright, the task's own colours", "left out of met against kept back": args.leave_out,
           "deciding tokens a question, all tokens a question": np.round(marks.mean(0), 2).tolist(), "asked twice as a check": repeated, "ways of halving": args.splits,
           "seconds until asked, until read, in all": [round(t - started) for t in (asked_at, told_at, now)], "result": result,
           "rows": [[q["task"], q["test"], " ".join(map(str, q["rule"])), int(q["told"]), q["side"], *[None if np.isnan(v) else round(float(v), 4) for v in values[q["number"]]]] for q in questions]}
    rows_said = out.pop("rows")
    args.out.write_text(json.dumps(out, indent=1)[:-2] + ',\n "rows, task test operation told side exact deciding loss": [\n' + ",\n".join(json.dumps(r) for r in rows_said) + "]\n}\n")
    np.savez(args.out.with_suffix(".npz"), names=np.array(names), who_turn_pair=rows, alone=alone, vectors=all_vectors.astype(np.float32), **({"codes": all_codes} if book else {}))
    print("\n".join(told_in_lines(out)))


# --- made-up programs with known answers ----------------------------------------------------------------------------------------------------

def self_test(args) -> None:
    sys.path[:0] = [str(args.tools), str(args.code)]; sys.path.append(str(args.rules))
    import mdl_programs
    import output_rules as rules
    rng, tasks, steps, k, entries = np.random.default_rng(0), 120, 6, 3, 2000
    who, pair, turn = (v.flatten() for v in np.meshgrid(np.arange(tasks), np.arange(3), np.arange(8), indexing="ij"))
    counts = resampled(tasks, 300)
    stay = "same code with the turn as without %"

    names = (10 + rng.permutation(entries - 10)[: tasks * steps].reshape(tasks, steps))[who]                  # 1. a code of its own for the turn
    parts = names.copy(); parts[:, k] = turn
    got = one_code_tells(lambda fit: parts, who, turn, pair, tasks, entries, 4, counts)
    assert got["right %"] == 100 and got["step chosen, how often"][k] == 8 and got[stay] == {"at the chosen step": 0, "at the others": 100}, got
    got = one_code_tells(lambda fit: names, who, turn, pair, tasks, entries, 4, counts)                       # 2. names of tasks
    assert got["right %"] == 12.5 and got[stay] == {"at the chosen step": 100, "at the others": 100}, got
    each = (who * 8 + turn)[:, None] + np.zeros(steps, dtype=int)                                             # 3. a name for every task and turn
    got = one_code_tells(lambda fit: each, who, turn, pair, tasks, entries, 4, counts)
    assert got["right %"] == 12.5 and got[stay]["at the others"] == 0, got
    noise = rng.integers(0, 50, (len(who), steps))                                                           # 4. codes that say nothing
    got = one_code_tells(lambda fit: noise, who, turn, pair, tasks, entries, 4, counts)
    assert abs(got["right %"] - 12.5) < 3, got
    print("one code tells the turn: 100 for a code of its own; 12.5 for names of tasks and for names of tasks with turns; chance for noise")

    v = rng.standard_normal((tasks, steps, 32))[who]; own = rng.standard_normal((8, 32)); v[:, k] = own[turn]     # 5. vectors through k-means
    v = v + 0.05 * rng.standard_normal(v.shape); v /= np.linalg.norm(v, axis=-1, keepdims=True)
    fitted = {}

    def by_k_means(fit):
        if tuple(fit) not in fitted:
            fitted[tuple(fit)] = mdl_programs.k_means(v[np.isin(who, fit)].reshape(-1, 32), 512, 0)
        return (v @ fitted[tuple(fit)].T).argmax(-1)
    got = one_code_tells(by_k_means, who, turn, pair, tasks, 512, 2, counts)
    assert got["right %"] > 97 and got["step chosen, how often"][k] == 4, got
    print(f"k-means on made-up vectors with a direction for every turn: {got['right %']}; the other steps keep their code in {got[stay]['at the others']}%")

    def executor(right):                                                                                     # 6. an executor that carries out step k
        return lambda wanted: [[r, r, 1.0 - r] for r in (float(right(q, step, code)) for q, step, code in wanted)]
    asked, four = [dict(who=a, turn=t) for a in range(tasks) for t in range(1, 8)], ("the code of the turn", "the code of another turn", "no code replaced", "the program of the turned demonstrations")
    got = put_in(lambda fit: parts, who, turn, tasks, entries, asked, executor(lambda q, step, code: code == "turned" or (code is not None and step == k and code[1] == q["turn"])), counts)
    assert [[got[n][m][0] for m in MEASURES] for n in four] == [[100, 100, 0], [0, 0, 1], [0, 0, 1], [100, 100, 0]] and all(got[n]["questions"] == len(asked) for n in four), got
    assert all(h == {"step": k + 1, "different codes for the seven turns": 7, "one of them is also the code of no turn": False} for h in got["halves"]), got
    got = put_in(lambda fit: each, who, turn, tasks, entries, asked, executor(lambda q, step, code: code == "turned" or (code is not None and code[1] == q["who"] * 8 + q["turn"])), counts)
    assert got[four[0]]["exact"][0] == 0 and got[four[3]]["exact"][0] == 100, got
    assert set(put_in(lambda fit: names, who, turn, tasks, entries, asked, executor(lambda *a: False), counts)["halves"][0].values()) >= {1, True} and put_in(lambda fit: parts, who, turn, tasks, entries, [], None, counts)["questions"] == 0
    print("put in: 100 with the code of the turn and 0 with another one for codes of its own; 0 for names of tasks with turns")

    kept = np.array([t in rules.kept_back(f"{a:08x}") for a, t in zip(who, turn)]); at = turn > 0              # 7. the two sides
    got = two_sides(who[at], turn[at], kept[at], ~kept[at], counts)
    assert (got["met"], got["kept back"], got["95% over tasks"]) == (100, 0, [-100, -100]), got
    mix = at & ((turn != 2) | kept | (who % 5 == 0))                                                            # the half turn is hardly ever met, and it alone is right
    got = two_sides(who[mix], turn[mix], kept[mix], turn[mix] == 2, counts)
    assert got["met"] == got["kept back"] > 0 and got["95% over tasks"] == [0, 0] and abs((turn[mix & kept] == 2).mean() - (turn[mix & ~kept] == 2).mean()) > 0.05, got
    got = mean_over(np.array([0, 0, 1]), np.array([[1, 0, 2.0], [0, 1, 4.0], [1, np.nan, np.nan]]), resampled(2, 50))
    assert [got[m][0] for m in MEASURES] == [66.667, 50, 3], got
    print("met against kept back: 100 and 0 when kept-back turns fail; no difference when only the turn matters, although the turns are mixed differently")

    crooked, mirror, square = [[1, 2, 0], [0, 0, 3]], [[1, 2, 1], [3, 0, 3]], [[1, 1], [1, 1]]                 # 8. grids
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
    parser.add_argument("--code", type=Path, required=True, help="the src folder the run was trained with")
    parser.add_argument("--rules", type=Path, required=True, help="a src folder with output_rules.py; its other files are not used")
    parser.add_argument("--tools", type=Path, default=TOOLS, help="the folder of mdl_model.py and mdl_programs.py")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--assets", type=Path, default=ASSETS, help="priv_challenges.json and solutions.json of the 400 evaluation tasks")
    parser.add_argument("--out", type=Path, help="x.json; the codes and vectors go to x.npz")
    parser.add_argument("--leave-out", nargs="*", default=TWINS, help="tasks left out of met against kept back")
    parser.add_argument("--entries", type=int, default=512, help="codes of the k-means book for a run without a codebook")
    parser.add_argument("--exchanges", type=int, default=3)
    parser.add_argument("--splits", type=int, default=8, help="so many ways of halving the tasks, each half read once")
    parser.add_argument("--tokens", type=int, default=24000, help="a batch holds at most this many tokens")
    parser.add_argument("--memory", type=float, default=0.0, help="at most this share of the GPU's memory")
    parser.add_argument("--tasks", type=int, help="only the first so many tasks, for a test of the script")
    args = parser.parse_args()
    self_test(args) if args.self_test else measure(args)


if __name__ == "__main__":
    main()
