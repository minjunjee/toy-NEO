"""Steps that read TWO grids and answer with a third, beside every training batch (toy-NEO, 2026-12-24).

A rule is often a choice and then an act: take the largest thing out of the grid. Let the choice be written down as a grid, in which the largest thing stands alone. The act cannot be done from
that grid by itself, because what lay around the thing is gone, and not from the task's own input by itself, because the choice is not in it. So the second step reads both:

    pair = {"beside": the task's own input, "input": the grid written by the step before, "output": the answer}         read as  beside SEP input SEP output END

MDLARC_NEO_TWO_GRIDS=<n>, 0 unless set: n such questions are added to every training batch, as bank_practice.py adds its own. Demonstration pairs are of the same form and are read one by one, as
ever; nothing says that two questions share a step. The sequences of the batch itself stay the same token for token.

The questions here are the simplest that need both grids; they exist so that the reading can be trained and tested. The first step is "keep a selection" of the bank (ops.py), the second one of
TAKE AWAY, PAINT in one of ten colours, CUT OUT what the written grid shows. The selection changes from pair to pair, so what the pairs of a question share is the second step alone. A question
is asked only when no other second step explains a shown pair and answers differently. Operations, selections and their joining are ours: knowledge the model is given.
One in eight joinings of a kind of selection with a second step is never practised (`apart`), for the test of joinings never met.

Steps cut from real rules can take their place: `steps` has to give an object whose draw(seed) is {"shown": [pairs], "asked": pair}.
"""
from __future__ import annotations

import random

import numpy as np

import kinds
from bank import mark, result
from ops import View
from pair_identity import schedule_seed

FORMAT, CELLS_A_SEQUENCE = "two-grids-v1", 1500
SECOND = ("erase",), ("crop",), *(("paint", c) for c in range(10))


def recorded(many: int):
    """What a checkpoint says about it; None without."""
    return {"a batch": int(many), "form": FORMAT} if many else None


def apart(selection: str, second: tuple) -> bool:
    """Is this selection never practised with this second step? The same in every run, and the same for all turns and colours of both."""
    return random.Random(f"two grids {kinds.selection(selection)} {second[0]} v1").random() < 0.125


class Steps:
    def __init__(self, bank=None, task_ok=lambda task: True):
        from bank_practice import practice
        b = self.bank = bank or practice().bank; number = {op: i for i, op in enumerate(b.ops)}
        op = lambda s, second: ("paint", s, "self", "over", second[1]) if second[0] == "paint" else (second[0], s)  # noqa: E731
        self.selections = [s for s in dict.fromkeys(o[1] for o in b.ops if o[0] == "keep") if ("crop alone", s) in number and all(op(s, second) in number for second in SECOND)]
        self.keep = np.array([number["keep", s] for s in self.selections])
        self.ops = np.array([[number[op(s, second)] for second in SECOND] for s in self.selections])
        self.after = b.table[:, self.ops]                                                                   # [grid, selection, second step]: the answer as one number, 0 if there is none
        written, own, alone = b.table[:, self.keep], b.same[:, None], b.table[:, [number["crop alone", s] for s in self.selections]]
        blank = np.array([mark(np.full_like(g, np.bincount(g.ravel(), minlength=10).argmax())) for _, g in b.grids], np.uint32)[:, None]           # a choice of background cells leaves no trace in the written grid
        ok = (self.after != 0) & (self.after != own[..., None]) & (self.after != written[..., None]) & (self.after != alone[..., None]) & ((written != 0) & (written != own) & (written != blank))[..., None]
        ok &= np.array([task_ok(t) for t in b.task])[:, None, None]
        kept = np.array([[apart(s, second) for second in SECOND] for s in self.selections])
        self.where = {k: [np.argwhere(ok[:, :, i] & (kept[:, i] == k)) for i in range(len(SECOND))] for k in (False, True)}         # (grid, selection) on which second step i can be asked

    def draw_numbers(self, seed: int, kept: bool = False) -> dict:
        """{"second", "shown": [(grid, selection)], "asked": (grid, selection)}; kept: the asked joining is one that is never practised, the shown ones are not."""
        rng, b = random.Random(seed), self.bank
        for turn in range(4000):
            if turn % 200 == 0: act = rng.choice(("erase", "crop", "paint"))
            i = rng.choice([n for n, s in enumerate(SECOND) if s[0] == act]); asked_from, shown_from = self.where[kept][i], self.where[False][i]
            if not len(asked_from) or not len(shown_from): continue
            g, s = asked_from[rng.randrange(len(asked_from))]; goal = self.after[g, s]; many, shown, tasks = rng.choice((1, 2, 3)), [], {b.task[g]}
            for _ in range(20):
                h, t = shown_from[rng.randrange(len(shown_from))]
                same = self.after[h, t] == self.after[h, t, i]
                if b.task[h] in tasks or not ((goal[same] == goal[i]) | (goal[same] == 0)).all(): continue
                shown.append((int(h), int(t))); tasks.add(b.task[h])
                if len(shown) == many: break
            if len(shown) == many and sum(x.size for at in (*shown, (g, s)) for x in self.grids(at, i)) <= CELLS_A_SEQUENCE:
                return {"second": i, "shown": shown, "asked": (int(g), int(s))}
        raise RuntimeError("no question in 4000 tries")

    def grids(self, at, i: int) -> tuple:
        """The task's own grid, the grid that the first step wrote, the answer."""
        g, s = at; own = self.bank.grids[g][1]; v = View(own)
        return own, result(v, self.bank.ops[self.keep[s]]), result(v, self.bank.ops[self.ops[s, i]])

    def pair(self, at, i: int) -> dict:
        own, written, answer = self.grids(at, i); return {"beside": own.tolist(), "input": written.tolist(), "output": answer.tolist()}

    def draw(self, seed: int, kept: bool = False) -> dict:
        q = self.draw_numbers(seed, kept); return {"shown": [self.pair(at, q["second"]) for at in q["shown"]], "asked": self.pair(q["asked"], q["second"])}


_made: list = []


def steps() -> Steps:
    if not _made: _made.append(Steps())                     # build.py calls it once before the loader's processes start, so that they share it
    return _made[0]


def sequence(dataset, example, transform_index, mapping):
    """(tokens, separator) of one question, in the orientation and the colours of `example`, a sequence of the same batch. From a private seed of (task, pair, visit)."""
    visit = example.demo_visit_override
    if visit is None: visit = int(example.augment_epoch_override or 0)
    q = steps().draw(schedule_seed(dataset.seed, example.task_id, example.split, example.pair_index, FORMAT, int(visit)))
    return dataset.build_context_sequence(example, q["asked"], int(transform_index or 0), mapping, visit=visit, demos=q["shown"])
