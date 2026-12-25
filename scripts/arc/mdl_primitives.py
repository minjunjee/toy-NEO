#!/usr/bin/env python3
"""Is a code of a trained NEO on ARC one primitive that tasks share? Two tests that a codebook of task names cannot pass.
(docs/reports/2026-12-23-neo-on-arc-design.md, section 11, which also holds the criteria; this script gives the numbers and judges nothing.)

An operation is one of the 7 turns and 45 exchanges of two colours of output_rules.py. An answer is right when every token is the most likely one given
the true ones before it, which is when greedy decoding would have written it. One view: upright and in the task's own colours, so that an operation is
the same in the task and in what the model sees. Nothing is said about other views.

  the fixed code   Every operation is shown alone, three pairs a sequence, on small grids of ARC training tasks, apart for the two halves of the tasks.
                   Its code at place t is the one most of these pairs have there. A task is only given codes that were read on grids of the other half.
                   A run without a codebook has the mean vector instead.

  put in           Grids of RE-ARC the run was not trained on, each task shown by all its own pairs. Only questions whose plain answer is right count. They
                   are asked for the answer after one more operation, which no demonstration shows, with programs put together by hand:

      its code first                    iteration 1 reads the operation's fixed code 1, iterations 2.. the task's codes 1, 2, .. (what spliced_programs.py
                                        trains). One more pair of single cells hands it over; the executor does not read that pair's grids, but it sees
                                        where the pair ends. "by a pair that shows it" is the same with a pair that shows the operation in its place
      code 1 of one pair that shows it  the same with code 1 of one pair as it comes
      its last code last, 2 codes       the last codes of the task's program replaced by the operation's
      its codes beside                  the whole program of the operation on one more pair, beside the task's own: what SPLICED_PLACE=off trains
      another operation's ..            the same with the codes of another operation of the kind, whose answer would be another one. Two operations can have
                                        the very same fixed code; "where it is another code" leaves those questions out
      no code                           the task's codes one iteration later and nothing first
      the changed task's own program    nothing is put in, but the demonstrations show the operation too

                   "never met" are the operations kept back from the task in training (output_rules.kept_back, spliced_programs.without_exchanges). For
                   which of them this is true of the run is said beside it. "never met, strictly" leaves out the questions whose changed answer was met
                   all the same: an operation the task did meet gives it too (the half turn of a grid with mirror symmetry is a flip); training shows it
                   when it turns and recolours the sequence (an exchange of two colours no input has); or another training task has the same rule and
                   did meet the operation (mdl_edit_list.SAME_RULE).

  edit             ARC training tasks whose hand-written program ends in a turn or an exchange (mdl_edit_list.py), on their own pairs. One code of the
                   task's program is replaced by the fixed code of another operation; right is what the hand-written program gives with its last step
                   changed. The place, and whether code 1 or the code of the same place goes there, is chosen on one half of the tasks and counted on
                   the other. "added behind it" asks for the operation after the finished answer instead; "wrong code" puts in a third operation. A
                   network that carried it out besides the last step, not in its stead, would be right with some of these (a half turn and a flip are
                   the other flip); "never right by two steps" leaves them out. The asked pair is never among the demonstrations. "strictly" leaves out
                   changed answers that were met in training as above.

Several codes an iteration (MDLARC_NEO_PROGRAM_CODES=n): "code 1" is the n codes of iteration 1, what one code is to a run with one. "Its code first" puts the n
fixed codes of the operation's iteration 1 there, "its last code last" replaces those of the last iteration, and the edit replaces the codes of a whole iteration.
The edit is asked besides with the code of one slot alone replaced, by the operation's code of the same slot: these answers stand under "one slot alone", take
n times as many questions, and the slot is chosen on the other half of the tasks like the place. The operations alone are also counted slot by slot.

All intervals draw the tasks again. A run whose copy has no output_rules.py or spliced_programs.py gets them from --rules. Compare runs with the same
--tokens: on a GPU the answers are rounded to 16 bits, and with other batches about 1 in 100 plain answers changes.

    MDLARC_NEO_... of the run <venv>/bin/python scripts/arc/mdl_primitives.py --code <copy>/src --rules <src with spliced_programs.py> \\
        --checkpoint <run>.pt --assets <run>/assets --out x.json
    ... --cpu --tasks 60 --grids 5 --task-tokens 1100 --grid-tokens 350 --edit-tokens 450 --edit-grids 4 --tokens 6000      a quarter of an hour
"""
from __future__ import annotations

import argparse
import collections
import itertools
import json
import random
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import mdl_edit_list  # noqa: E402
import mdl_model  # noqa: E402
import mdl_programs  # noqa: E402
from mdl_edit_list import OPERATIONS, tokens  # noqa: E402

KINDS = ("turn", "exchange")
SHOWN_CELLS = 100                                          # an operation is shown alone on grids of at most so many cells; training has up to 150


# --- counting ---------------------------------------------------------------------------------------------------------------------------------

def half(task: str) -> bool:
    return random.Random(f"half {task}").random() < 0.5


def share_right(answers: dict, draws: int = 1000) -> dict:
    """{(task, ...): right or not} -> the share over questions, and its interval when the tasks are drawn again."""
    by_task = collections.defaultdict(list)
    for key, right in answers.items():
        by_task[key[0]].append(right)
    groups, rng = list(by_task.values()), np.random.default_rng(0)
    if not groups:
        return {"right %": None, "95% over tasks": None, "questions": 0, "tasks": 0}
    again = [np.mean(np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])) for _ in range(draws)]
    return {"right %": round(100 * float(np.mean(list(answers.values()))), 1), "95% over tasks": [round(100 * float(v), 1) for v in np.percentile(again, (2.5, 97.5))],
            "questions": len(answers), "tasks": len(groups)}


def chosen_on_the_other_half(answers: dict, form) -> dict:
    """answers: {key: right}, form(key) -> the way the code was put in. For the tasks of each half the way that is right most often on the other half; the rest is not counted."""
    kept = {}
    for side in (False, True):
        seen = collections.defaultdict(list)
        for key, right in answers.items():
            if half(key[0]) != side:
                seen[form(key)].append(right)
        if seen:
            best = max(sorted(seen), key=lambda f: np.mean(seen[f]))
            kept |= {key: right for key, right in answers.items() if half(key[0]) == side and form(key) == best}
    return share_right(kept)


# --- operations and what training has shown -------------------------------------------------------------------------------------------------------

def colour_pairs(*grids) -> list:
    return [("exchange", a, b) for a, b in itertools.combinations(sorted({cell for grid in grids for row in grid for cell in row}), 2)]


def a_view(inputs: list, answer: list, changed: list, carried_out) -> bool:
    """Does training show `changed` as the answer to these very inputs when it turns and recolours the whole sequence? Then a turn takes every input to
    itself and `answer` to `changed`, up to colours that change places the same way everywhere. For an exchange: no input has either colour."""
    pairs = [*((g, g) for g in inputs), (answer, changed)]
    for turn in range(8):
        there, back, seen = {}, {}, [carried_out(("turn", turn), before) for before, _ in pairs]
        if any(len(g) != len(after) or len(g[0]) != len(after[0]) for g, (_, after) in zip(seen, pairs)):
            continue
        cells = {(a, b) for g, (_, after) in zip(seen, pairs) for row, other in zip(g, after) for a, b in zip(row, other)}
        if all(there.setdefault(a, b) == b and back.setdefault(b, a) == a for a, b in cells):
            return True
    return False


def met_operations(task: str, answer: list, rules, spliced) -> list:
    """The operations that a run with added operations may have asked after this task, as far as they can change this answer."""
    turns = [("turn", t) for t in range(1, 8) if t not in rules.kept_back(task)]
    return turns + ([] if spliced.without_exchanges(task) else colour_pairs(answer))


def met_all_the_same(task: str, inputs: list, answer: list, changed: list, rules, spliced) -> str:
    """Why `changed` is not new to training although the operation was kept back from the task; "" when it is new."""
    def met(name):
        return any(rules.carried_out(o, answer) == changed for o in met_operations(name, answer, rules, spliced))
    if met(task):
        return "by another operation"
    if a_view(inputs, answer, changed, rules.carried_out):
        return "as another view of the task"
    return "by a task with the same rule" if any(met(other) for other in mdl_edit_list.same_rule(task)) else ""


# --- programs put together by hand -----------------------------------------------------------------------------------------------------------------

def one_later(own):
    """What the executor reads of a task's pairs (pairs, 1 + iterations, width): the blank in iteration 1 and code t in iteration t + 1; the last one falls out."""
    import torch
    return torch.cat([own[:, :1], own[:, :1], own[:, 1:-1]], 1)


def first(own, code):
    """`one_later`, and one more pair that hands over `code` (width) in iteration 1 and the blank everywhere else; None: only blanks. The rows of spliced_programs.spliced."""
    import torch
    more = own[:1, :1].repeat(1, own.shape[1], 1)
    if code is not None:
        more[0, 1] = code
    return torch.cat([one_later(own), more])


def beside(own, program):
    """The task's own programs and one more pair with `program` (1 + iterations, width)."""
    import torch
    return torch.cat([own, program[None]])


def replaced(values, places: list, codes):
    """values (pairs, steps, size) with the codes (steps, size) at the 0-based places."""
    values = values.clone()
    for place, code in zip(places, codes):
        values[:, place] = code
    return values


class Network:
    """The trained network as this script uses it: questions in, which answers are right out. A question may bring the programs of its pairs instead of letting the programmer write them."""

    def __init__(self, common, model, most: int, gpu: bool):
        import torch
        import torch.nn.functional as F
        program = model.program
        if program is None:
            raise SystemExit("this run passes no program from the demonstrations, so there is no code to put in")
        if getattr(common, "CROSS_TAIL", 1) != 1:
            raise SystemExit(f"every pair of this run hands over {common.CROSS_TAIL} programs; this script puts in one")
        self.common, self.model, self.most, self.gpu, self.batches, self.run = common, model, most, gpu, mdl_model.batches, mdl_model.forward
        self.sequence, self.book, self.steps, self.size = mdl_model.sequence, program.entries, program.steps, program.size
        self.at_once = getattr(program, "at_once", 0)                                                         # the older copies always read step by step
        self.slots = getattr(program, "slots", 1)                                                             # codes an iteration; `steps` counts all codes, those of an iteration side by side
        self.iterations = self.steps // self.slots
        self.write, self.blank, self.width = program.write.detach().float().cpu(), program.blank.detach().float().cpu(), program.width
        self.codes = F.normalize(program.codes.detach().float(), dim=-1).cpu() if self.book else None
        self.centre = program.centre.detach().float().cpu()
        self.programmer, counts, self.right, self.asked_twice = model._programmer_codes, model._compute_training_metric_counts, None, 0

        def per_question(logits, targets, valid, sequence_ids=None, num_sequences=None):
            wrong = torch.zeros(num_sequences, device=logits.device).index_add(0, sequence_ids[valid], (logits[valid].argmax(-1) != targets[valid]).float())
            self.right = (wrong == 0).tolist()
            return counts(logits, targets, valid, sequence_ids, num_sequences)

        model._compute_training_metric_counts = per_question

    def question(self, pairs: list, x: list, y: list, **about) -> dict:
        return self.sequence(self.common, pairs, {"input": x, "output": y}, self.model.config.max_seq_len, 0, None, **about)

    def reads(self, values):
        """values (programs, steps, size), codes or vectors -> what the executor's lookup reads (programs, 1 + iterations, width), as in Program.forward:
        the blank, then a row for every iteration."""
        import torch
        import torch.nn.functional as F
        if self.slots > 1:
            rows = torch.einsum("ptkc,kcw->ptw", values.unflatten(1, (-1, self.slots)), self.write)
        else:
            rows = torch.einsum("psc,scw->pw", values, self.write)[:, None].expand(-1, self.at_once, -1) if self.at_once else values @ self.write
        return F.rms_norm(torch.cat([self.blank.expand(len(values), 1, -1), rows], 1), (self.width,))

    def forward(self, batch: list, programs=None) -> tuple:
        import torch
        kept = []

        def write(*a, **k):
            if programs is not None:
                return torch.cat(programs).to(next(self.model.parameters()).device), {}
            kept.append(self.programmer(*a, **k))
            return kept[-1]
        self.model._programmer_codes = write
        self.run(self.model, batch, self.gpu, compute_training_metrics=True)
        return self.right, kept[0] if kept else None

    def answers(self, questions: list) -> list:
        """[(question, right, written)] in the order they are read, short ones first. written: the programs of the question's pairs, "reads", "values" and
        "chosen" (None without a codebook); None for a question that brought its "program"."""
        import torch.nn.functional as F
        out = []
        for given in (False, True):
            these = [q for q in questions if ("program" in q) == given]
            for number, batch in enumerate(self.batches(these, self.most) if these else []):
                right, wrote = self.forward(batch, [q["program"] for q in batch] if given else None)
                if given:
                    out += [(q, ok, None) for q, ok in zip(batch, right)]
                    continue
                passed, wrote = wrote
                passed, ends = passed.float().cpu(), np.cumsum([0] + [q["pairs"] for q in batch])
                if self.book:
                    chosen = wrote["code_chosen"].cpu()
                    values = self.codes[chosen]
                else:
                    chosen, values = None, F.normalize(wrote["code_raw"].float().cpu() - self.centre, dim=-1)
                if len(passed) != ends[-1] or passed.shape != (ends[-1], 1 + (self.at_once or self.iterations), self.width) or float((self.reads(values) - passed).abs().max()) > 1e-3:
                    raise SystemExit("the programs of this run are not put together the way this script does it (Program.forward); it cannot replace a code in them")
                if number % 16 == 0:                                         # the same programs handed back have to change nothing
                    self.asked_twice += len(batch)
                    if self.forward(batch, [passed])[0] != right:
                        raise SystemExit("handing the same programs back changed an answer")
                for q, ok, a, b in zip(batch, right, ends[:-1], ends[1:]):
                    out.append((q, ok, {"reads": passed[a:b], "values": values[a:b], "chosen": None if chosen is None else chosen[a:b].numpy()}))
        return out


# --- the operations alone ----------------------------------------------------------------------------------------------------------------------

def small_grids(pairs_of: dict) -> dict:
    """half of the tasks -> [(task, the small grids of one pair)]"""
    out = {side: [] for side in (False, True)}
    for task in sorted(pairs_of):
        for p in pairs_of[task]:
            small = [g for g in (p["input"], p["output"]) if len(g) * len(g[0]) <= SHOWN_CELLS]
            if small:
                out[half(task)].append((task, small))
    return out


class Alone:
    """Every operation shown alone, and asked alone on a grid of the tasks' own pairs, which training holds, and on an unseen one.
    answered: (operation, half its grids are from, number) -> the programs of the three pairs, the pairs, and whether the answer was right."""

    def __init__(self, net, own: dict, unseen: dict, spliced, many: dict):
        self.net, pools, new, questions = net, small_grids(own), small_grids(unseen), []
        for o in OPERATIONS:
            for side in pools:
                rng, other = random.Random(f"{o} {side}"), random.Random(f"{o} {side} unseen")
                for number in range(many[o[0]]):
                    pairs = spliced.shown_alone(o, pools[side], rng, 4, "")
                    if len(pairs) < 4:
                        continue
                    last = [(pairs[3], False)] + [(p, True) for p in (spliced.shown_alone(o, new[side], other, 1, "") if new[side] else [])]
                    questions += [net.question(pairs[:3], p["input"], p["output"], key=(o, side, number), shown=pairs[:3], unseen=is_new) for p, is_new in last]
        got = net.answers(questions)
        self.answered = {q["key"]: dict(written, right=right, shown=q["shown"]) for q, right, written in got if not q["unseen"]}
        self.on_unseen = {q["key"]: right for q, right, _ in got if q["unseen"]}
        self.table = {(o, side): self.fixed(o, side) for o in OPERATIONS for side in pools if self.of(o, side)}

    def of(self, operation: tuple, side: bool) -> list:
        """What was read of an operation for the tasks of a half: on grids of the other half."""
        return [v for (o, s, _), v in self.answered.items() if o == operation and s != side]

    def fixed(self, operation: tuple, side: bool):
        """(steps, size) at every place the code most pairs have there, the smallest number winning a tie; without a codebook the mean vector."""
        import torch
        rows = self.of(operation, side)
        if self.net.book:
            return self.net.codes[torch.from_numpy(mdl_programs.most_given(np.concatenate([v["chosen"] for v in rows])))]
        return torch.nn.functional.normalize(torch.cat([v["values"] for v in rows]).mean(0), dim=-1)

    def report(self) -> dict:
        mean = lambda v: round(100 * float(np.mean(v)), 1) if len(v) else None  # noqa: E731
        out = {}
        for kind in KINDS:
            out[kind] = {"asked on a grid of the tasks' own pairs, right %": mean([v["right"] for (o, *_), v in self.answered.items() if o[0] == kind]),
                         "asked on an unseen grid, right %": mean([right for (o, *_), right in self.on_unseen.items() if o[0] == kind]),
                         "questions": sum(o[0] == kind for o, *_ in self.answered)}
            if self.net.book:
                asked = sorted({o for o, *_ in self.answered if o[0] == kind})
                firsts = [np.concatenate([v["chosen"][:, :self.net.slots] for (p, *_), v in self.answered.items() if p == o]) for o in asked]

                def commonest(columns):
                    """(the share of the pairs whose code 1 is the operation's commonest, how many different commonest there are); columns: the slots that count"""
                    found = [np.unique(codes[:, columns], axis=0, return_counts=True) for codes in firsts]
                    return mean([n.max() / n.sum() for _, n in found]), len({tuple(codes[n.argmax()]) for codes, n in found})
                whole, each = commonest(slice(None)), [commonest([slot]) for slot in range(self.net.slots)]
                out[kind] |= {"an operation's share on its commonest code 1 %": whole[0], "different commonest codes 1": whole[1], "operations": len(firsts)}
                if self.net.slots > 1:
                    out[kind] |= {"the same slot by slot, share %": [share for share, _ in each], "the same slot by slot, different ones": [different for _, different in each]}
        return out


# --- the two tests ----------------------------------------------------------------------------------------------------------------------------

def asked_after(task: str, shown: list, answer: list, rng, rules, spliced) -> tuple:
    """(operations never met, operations met) that are asked after a question: they change the answer and the demonstrations' outputs `shown` would tell them."""
    turns, exchanges = [("turn", t) for t in range(1, 8)], colour_pairs(*shown)
    rng.shuffle(turns)
    rng.shuffle(exchanges)
    good = lambda o: rules.told(o, shown, answer) and rules.carried_out(o, answer) != answer  # noqa: E731
    kept, bare = rules.kept_back(task), spliced.without_exchanges(task)
    first_turn = lambda among: [o for o in turns if (o[1] in kept) == among and good(o)][:1]  # noqa: E731
    return first_turn(True) + ([o for o in exchanges if good(o)][:2] if bare else []), first_turn(False) + ([] if bare else [o for o in exchanges if good(o)][:1])


def put_in(net, alone, own: dict, unseen: dict, tasks: list, rules, spliced) -> tuple:
    """See the top. Returns the result and a row for every question and program."""
    do, todo, about, same_code, left_out = rules.carried_out, [], {}, {}, 0
    plain = net.answers([net.question(own[task], p["input"], p["output"], key=(task, number), asked=p) for task in tasks for number, p in enumerate(unseen[task])])
    for q, right, written in plain:
        if not right:
            continue
        (task, number), x, y, side, reads = q["key"], q["asked"]["input"], q["asked"]["output"], half(q["key"][0]), written["reads"]
        pairs, one_more = own[task], own[task] + [{"input": [[0]], "output": [[1]]}]                          # the last one stands for the pair that hands over the operation
        rng = random.Random(f"ops {task} {number}")
        never, met = asked_after(task, [p["output"] for p in pairs], y, rng, rules, spliced)

        def ask(shown, z, o, name, program=None):
            given = {} if program is None else {"program": program}
            todo.append(net.question(shown, x, z, key=(task, number, o, name), **given))                      # noqa: B023
        ask(one_more, y, None, "", first(reads, None))
        for o in never + met:
            z = do(o, y)
            other = rng.choice([p for p in OPERATIONS if p[0] == o[0] and p != o and do(p, y) not in (y, z)] or [None])
            code, wrong, one = alone.table.get((o, side)), alone.table.get((other, side)), rng.choice(alone.of(o, side) or [None])
            if code is None:
                left_out += 1
                continue
            about[task, number, o] = o in never, met_all_the_same(task, [p["input"] for p in pairs] + [x], y, z, rules, spliced)
            program = net.reads(code[None])[0]
            ask(one_more, z, o, "no code", first(reads, None))
            ask(one_more, z, o, "its code first", first(reads, program[1]))
            ask(pairs + one["shown"][:1], z, o, "its code first, by a pair that shows it", first(reads, program[1]))
            ask(one_more, z, o, "code 1 of one pair that shows it, first", first(reads, one["reads"][0, 1]))
            ask(one_more, z, o, "its codes beside", beside(reads, program))
            ask(one_more, z, o, "the codes of one pair that shows it, beside", beside(reads, one["reads"][0]))
            if wrong is not None:
                another = net.reads(wrong[None])[0]
                same_code[task, number, o] = bool((another[1] == program[1]).all())
                ask(one_more, z, o, "another operation's code first", first(reads, another[1]))
                ask(one_more, z, o, "another operation's codes beside", beside(reads, another))
            for name, k in (("its last code last", 1), ("its last 2 codes last", 2)):
                if k < net.iterations:
                    places = list(range(net.steps - k * net.slots, net.steps))
                    ask(pairs, z, o, name, net.reads(replaced(written["values"], places, code[places])))
            ask([dict(p, output=do(o, p["output"])) for p in pairs], z, o, "the changed task's own program")
    fits = [q for q in todo if "program" not in q or len(q["program"]) == q["pairs"]]                         # a sequence that is too long loses its last pairs
    answers, rows = collections.defaultdict(dict), []
    for q, right, _ in net.answers(fits):
        task, number, o, name = q["key"]
        if o is None:
            answers["plain"][task, number] = right
            continue
        never, before = about[task, number, o]
        for group in ("never met", *(() if before else ("never met, strictly",))) if never else ("met",):
            answers[group, o[0], name][task, number, o] = right
            if name == "another operation's code first" and not same_code[task, number, o]:
                answers[group, o[0], name + ", where it is another code"][task, number, o] = right
        rows.append([task, number, " ".join(map(str, o)), "never met" if never else "met", before, name, int(right)])
    alike = {kind: [same for (_, _, o), same in same_code.items() if o[0] == kind] for kind in KINDS}
    out = {"the plain answer": share_right({q["key"]: right for q, right, _ in plain}),
           "the plain answer, where it is right, with its codes one iteration later": share_right(answers.pop("plain", {})),
           "left out, without a code or too long": left_out + len(todo) - len(fits),
           "the other operation has the very same code 1, % of the questions": {kind: round(100 * float(np.mean(v)), 1) if v else None for kind, v in alike.items()}}
    for group in ("never met", "never met, strictly", "met"):
        out[group] = {kind: {name: share_right(v) for (g, k, name), v in sorted(answers.items()) if (g, k) == (group, kind)} for kind in KINDS}
    return out, rows


def ways_to_edit(iterations: int, slots: int) -> list:
    """[(the place by name, the codes of the task's program that are replaced, which of the operation's codes go there by name, and by number)]: the codes of a whole
    iteration, by those of iteration 1 and of the same iteration, and with several codes an iteration the code of each slot alone in the same two ways."""
    out = []
    for t in range(iterations):
        for source in sorted({0, t}):
            name = "code of the same place" if source else "code 1"
            out.append((t + 1 if slots == 1 else str(t + 1), [t * slots + k for k in range(slots)], name, [source * slots + k for k in range(slots)]))
            out += [(f"{t + 1}, slot {k + 1}", [t * slots + k], name, [source * slots + k]) for k in range(slots) if slots > 1]
    return out


def edit(net, alone, own: dict, edits: dict, many: int, most: int, rules, spliced) -> tuple:
    """See the top. edits: task -> {"op", "from_input", "own", "new"} of mdl_edit_list.py. Returns the result and a row for every question and program."""
    do, questions, todo, met = rules.carried_out, [], [], {}
    for task, found in edits.items():
        for grids in ("own", "new"):
            for number, (x, before, y) in enumerate(found[grids][:many]):
                shown = [p for p in own[task] if p["input"] != x]
                if shown and tokens(x) + tokens(y) <= most:
                    questions.append(net.question(shown, x, y, key=(task, grids, number), shown=shown, before=before, asked={"input": x, "output": y}))
    plain = net.answers(questions)
    for q, right, written in plain:
        if not right or len(written["values"]) != len(q["shown"]):
            continue
        (task, grids, number), x, y, before = q["key"], q["asked"]["input"], q["asked"]["output"], q["before"]
        last, side, rng = tuple(edits[task]["op"]), half(task), random.Random(f"edit {task} {grids} {number}")
        others = [("turn", t) for t in range(1, 8)] if last[0] == "turn" else colour_pairs(before)
        others = [o for o in others if o != last and do(o, before) not in (y, before) and (o, side) in alone.table]
        rng.shuffle(others)
        for o in others[:2]:
            changed, third = do(o, before), next((p for p in others if do(p, before) != do(o, before)), None)
            met[task, grids, number, o] = met_all_the_same(task, [p["input"] for p in q["shown"]] + [x], y, changed, rules, spliced)
            for name, put, goal in (("its last step changed", o, changed), ("added behind it", o, do(o, y)), ("wrong code, last step changed", third, changed)):
                for where, places, source, sources in ways_to_edit(net.iterations, net.slots) if put else ():
                    key = task, grids, number, o, source, where
                    program = net.reads(replaced(written["values"], places, alone.table[put, side][sources]))
                    by_luck = put != o and goal in (do(put, y), do(last, do(put, before)))                    # behind or before the last step the wrong operation gives the right answer
                    alone_in = ", one slot alone" if len(places) < net.slots else ""
                    todo.append(net.question(q["shown"], x, goal, key=key, name=name + alone_in, by_luck=by_luck, program=program))
    answers, rows, by_place = collections.defaultdict(dict), [], collections.defaultdict(lambda: collections.defaultdict(list))
    for q, right, _ in net.answers(todo):
        task, grids, number, o, source, place = q["key"]
        group, before = "the last step is the whole task" if edits[task]["from_input"] else "ends in it", met[task, grids, number, o]
        for g in (group, *(() if before else (f"{group}, strictly",))):
            answers[grids, g, q["name"]][q["key"]] = right
            if q["name"].startswith("wrong code") and not q["by_luck"]:
                answers[grids, g, q["name"] + ", never right by two steps"][q["key"]] = right
        by_place[q["name"]][f"{source}, place {place}"].append(right)
        rows.append([task, grids, number, " ".join(map(str, o)), before, q["name"], source, place, int(right)])
    names = {"own": "the tasks' own pairs, the asked one taken out", "new": "unseen grids"}
    out = {names[g]: {"the plain answer": share_right({q["key"]: right for q, right, _ in plain if q["key"][1] == g})} for g in names}
    for (grids, group, name), v in sorted(answers.items()):
        out[names[grids]].setdefault(group, {})[name] = chosen_on_the_other_half(v, form=lambda key: key[4:])
    out["by place, all tasks and grids, right %"] = {name: {where: round(100 * float(np.mean(v)), 1) for where, v in sorted(places.items())} for name, places in by_place.items()}
    return out, rows


# --- the run -------------------------------------------------------------------------------------------------------------------------------------------

def without_a_gpu(threads: int) -> None:
    """The network on the CPU, in 32 bits: the varlen attention kernel, which needs a GPU, becomes one call of torch's own attention a segment. After the run's code is on the path."""
    import torch
    import torch.nn.functional as F
    import tinytransformer
    torch.set_num_threads(threads)
    torch.Tensor.cuda = torch.nn.Module.cuda = lambda self, *a, **k: self

    def attention(self, queries, keys, values, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, dropout_p, is_causal):
        out, q_ends, k_ends = [], cu_seqlens_q.tolist(), cu_seqlens_k.tolist()
        for a, b, c, d in zip(q_ends[:-1], q_ends[1:], k_ends[:-1], k_ends[1:]):
            mask = torch.arange(d - c)[None] <= torch.arange(b - a)[:, None] + (d - c) - (b - a) if is_causal else None
            q, k, v = (part.transpose(0, 1)[None] for part in (queries[a:b], keys[c:d], values[c:d]))
            out.append(F.scaled_dot_product_attention(q, k, v, attn_mask=mask)[0].transpose(0, 1))
        return torch.cat(out)
    tinytransformer.MultiHeadSelfAttention._apply_varlen_flash_attention = attention
    tinytransformer.MultiHeadSelfAttention._has_selected_varlen_flash_attention = lambda self: True
    tinytransformer.TinyTransformer._has_varlen_flash_attention = lambda self: True


def listed(args) -> dict:
    """The tasks' own pairs, pairs the run was not trained on, and the list for the edit, from mdl_edit_list.py."""
    trained = args.assets / "rearc_challenges.json"
    with tempfile.TemporaryDirectory() as folder:
        out = Path(folder) / "list.json"
        more = ["--trained", str(trained)] if trained.exists() else []
        subprocess.run([sys.executable, "-B", str(HERE / "mdl_edit_list.py"), "--out", str(out), "--grids", str(args.grids), "--most", str(args.grid_tokens), *more], check=True)
        return json.loads(out.read_text())


def never_met_holds_for(checkpoint: dict) -> str:
    if checkpoint.get("spliced"):
        return "turns and exchanges"
    return "turns only: this run asked exchanges after every task" if checkpoint.get("output_rules") else "every operation, also those under met: this run was trained without operations"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--code", type=Path, required=True, help="the src folder the run was trained with")
    parser.add_argument("--rules", type=Path, required=True, help="a src folder with output_rules.py and spliced_programs.py, for a run whose own has none; its other files are not used")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--assets", type=Path, required=True, help="the run's assets; pairs of its rearc_challenges.json, if it has one, are not asked")
    parser.add_argument("--out", type=Path, required=True, help="x.json; its keys that begin with \"rows\" hold every single answer")
    parser.add_argument("--tests", nargs="*", choices=("put-in", "edit"), default=["put-in", "edit"])
    parser.add_argument("--tasks", type=int, default=400, help="at most so many tasks are put in, drawn from those that --task-tokens allows")
    parser.add_argument("--grids", type=int, default=16, help="unseen grids of each")
    parser.add_argument("--task-tokens", type=int, default=3600, help="no task whose own pairs take more")
    parser.add_argument("--grid-tokens", type=int, default=900, help="no unseen pair that takes more")
    parser.add_argument("--edit-grids", type=int, default=16)
    parser.add_argument("--edit-tokens", type=int, default=1800, help="no asked pair of the edit that takes more")
    parser.add_argument("--shown", type=int, nargs=2, default=(16, 8), help="sequences that show a turn, an exchange alone, from each half of the tasks")
    parser.add_argument("--tokens", type=int, default=60000, help="a batch holds at most this many tokens")
    parser.add_argument("--memory", type=float, default=0.2, help="at most this share of the GPU's memory")
    parser.add_argument("--cpu", action="store_true", help="without a GPU, in 32-bit arithmetic")
    parser.add_argument("--threads", type=int, default=4, help="with --cpu")
    args = parser.parse_args()
    started, lists = time.time(), listed(args)
    import torch
    if args.cpu:
        sys.path.insert(0, str(args.code))
        without_a_gpu(args.threads)
    else:
        torch.cuda.set_per_process_memory_fraction(args.memory)
    common, model, checkpoint = mdl_model.load(args.code, args.checkpoint)
    sys.path.append(str(args.rules))                                                                         # behind the run's own code
    import output_rules as rules
    import spliced_programs as spliced
    net, own, unseen = Network(common, model, args.tokens, not args.cpu), lists["own"], lists["unseen"]
    alone = Alone(net, own, unseen, spliced, dict(zip(KINDS, args.shown)))
    tasks = [task for task in sorted(own) if len(own[task]) >= 2 and sum(tokens(p[k]) for p in own[task] for k in ("input", "output")) <= args.task_tokens]
    random.Random(0).shuffle(tasks)
    form = "every iteration reads all codes at once, so a code has no place of its own and the operation's code first is the sum of its codes" if net.at_once else "iteration t reads code t" if net.slots == 1 else f"iteration t reads the {net.slots} codes of iteration t"
    out = {"checkpoint": str(args.checkpoint), "epoch": checkpoint.get("epoch"), "program": f"{net.steps} {'codes out of ' + str(net.book) if net.book else 'free vectors'}; {form}",
           "trained with": {"output rules": checkpoint.get("output_rules"), "spliced programs": checkpoint.get("spliced")}, "never met holds for": never_met_holds_for(checkpoint),
           "unseen pairs made with the generators": lists["made with the generators"], "asked in": "one view, upright, the task's own colours", "the operations alone": alone.report()}
    rows = {}
    if "put-in" in args.tests:
        out["put in"], these = put_in(net, alone, own, unseen, sorted(tasks[: args.tasks]), rules, spliced)
        rows["rows, put in: task grid operation group met-all-the-same program right"] = these
    if "edit" in args.tests:
        out["edit"], these = edit(net, alone, own, lists["edits"], args.edit_grids, args.edit_tokens, rules, spliced)
        rows["rows, edit: task grids number operation met-all-the-same program code place right"] = these
    out |= {"asked twice as a check": net.asked_twice, "seconds": round(time.time() - started)}
    out["GiB of the GPU at most"] = None if args.cpu else round(torch.cuda.max_memory_reserved() / 2 ** 30, 1)
    args.out.write_text(json.dumps(out, indent=1)[:-2] + "".join(f",\n {json.dumps(name)}: [\n" + ",\n".join(map(json.dumps, these)) + "]" for name, these in rows.items()) + "\n}\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
