"""Short questions about ONE operation beside every training batch (toy-NEO, 2026-12-25; the first form is of 2026-12-24).

MDLARC_NEO_BANK=<n>, 0 unless set: n sequences are added to every training batch. Each shows one operation on one to three grids of other tasks and asks for it on one more grid. It is an
ordinary sequence: no name, no mark that it is practice, no place for its codes, and nothing says that two sequences share an operation. The sequences of the batch itself stay the same token
for token, and so do the number of batches and of updates; a run with n = 0 is therefore the control for a run with n > 0. The loss of the added ones stands beside the loss of the batch
(common.BANK_WEIGHT) and never takes a part of it.

The operations are ours (bank.py, ops.py). KINDS are the kinds of operation that two or more of the 400 training tasks can use, counted on hand-found lists that are also right on new grids; that
choice is knowledge the model is given. SIMPLE are the turns and the exchange of two numbered colours, in the first form practised by spliced_programs.py in the place of ordinary sequences. HELD_OUT are
five more such kinds, drawn at random before any run, that are NEVER practised: they are for the test whether what one ARC task teaches works in another.

A kind is drawn first and then one of its operations. A kind's share follows how hard it still is: FLOOR + the share of its own questions that were answered wrong lately, in training. The model
is told nothing of it. Three things are held out, and no pair, shown or asked, is what another operation held out from it would make as well ("repeat the grid beside itself" on a grid that is its own mirror image
is also "put the mirrored copy beside it", which is never practised):
  one task in four never meets a kind, neither shown nor asked (`never`); for a turn it is the kind of turn output_rules.py keeps back from the task, for the exchange the tasks of
      spliced_programs.without_exchanges. So an operation can be asked where it was never seen
  HELD_OUT
  HELD_COLOURS: these four kinds never paint in these two of the ten colours, in the colours the network SEES. The eight colours are painted by the kind itself, the two only by other kinds: for the test whether an act
      and its colour are learned as parts. Ordinary tasks may still show them: two ARC tasks are "paint the holes" and show it in all colours, none of the 400 is "paint around a colour"
"""
from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch

import kinds
from bank import Bank, mark
from common import BANK_WEIGHT
from output_rules import kept_back
from pair_identity import schedule_seed
from spliced_programs import without_exchanges

FORMAT, CELLS_A_SEQUENCE, FLOOR, FADE = "bank-practice-v3", 1500, 0.1, 0.5
MOST = 3          # no operation gets more than MOST times the mean share, however hard it is
_figure = "cells|*|figure"
KINDS = (("crop", _figure), ("paint", _figure, "holes", "over", "#"), ("paint", _figure, "self", "over", "#"), ("shrink", "repeated lines"), ("paint", "cells|*|=#", "out4", "over", "#"),
         ("paint", "cells|*|=#", "self", "over", "#"), ("paint", _figure, "between:hv", "under", "#"), ("paint", _figure, "out8", "over", "#"), ("paint", "cells|*|not solid 2x2", "self", "over", "#"),
         ("enlarge", "colours"), ("enlarge", 2), ("half",), ("join four", "quarters"), ("move", "m8|*|any", "one way", 1), ("paint", "cells|*|=#", "out8", "over", "#"),
         ("paint", _figure, "between:hv", "under", "own"), ("paint", "m8|*|any", "rest", "over", "#"), ("paint", "o4|*|with hole", "self", "over", "#"), ("panels to cells", "lines", "fullest"),
         ("repeat", 1, 2), ("repeat", 2, 2), ("tile itself", "common"))
SIMPLE = (("turn", "quarter"), ("turn", "half turn"), ("turn", "flip"), ("turn", "diagonal flip"), ("exchange", "#", "#"))
# The list of this run is not ours. cut_list.json (final_list.py) was made by a program: it cut the verifiers of the 400 training tasks at every grid they compute and kept what lists of two or more tasks can use.
# "found": those of our 27 kinds that the cut finds by itself (their own code is used, it exists in all ten colours). "pieces": columns of pieces.npz, only on grids where the piece leaves no choice open (told.py). Our other kinds are never practised; KINDS and SIMPLE stay whole for the measuring tools.
import json
_list = json.loads((Path(__file__).resolve().parent / "cut_list.json").read_text()); _deep = lambda x: tuple(map(_deep, x)) if isinstance(x, list) else x
_cut = np.load(Path(__file__).resolve().parent / "pieces.npz"); HOME = [set(h.split()) for h in _cut["home"].tolist()]
FOUND, WIDE, WIDE_HELD = tuple(k for k in KINDS + SIMPLE if k in set(map(_deep, _list["found"]))), tuple(("piece", n) for n in _list["pieces"]), tuple(("piece", n) for n in _list["held"]); assert len(FOUND) == len(_list["found"])
DRAWN = FOUND + WIDE
HELD_OUT = tuple(map(_deep, _list["held kinds"]))          # those of our kinds that are kept back; the measuring tools run them by our own code, so the pieces stand apart
KEPT_BACK = HELD_OUT + WIDE_HELD          # never practised, and no question shows what one of them would make as well
_eight = random.Random("held colours v1").sample(range(10), 8)
HELD_COLOURS = {k: tuple(sorted(_eight[2 * i: 2 * i + 2])) for i, k in enumerate((KINDS[1], KINDS[4], KINDS[6], KINDS[8]))}


def recorded(many: int):
    """What a checkpoint says about it; None without."""
    return {"a batch": int(many), "weight": BANK_WEIGHT, "form": FORMAT} if many else None


def never(kind, task: str) -> bool:
    """Does this task never meet this kind in practice? The same in every run."""
    if kind[0] == "turn": return kind[1] in {kinds.TURN[t] for t in kept_back(task)}
    if kind[0] == "exchange": return without_exchanges(task)
    if kind[0] == "piece" and task in HOME[kind[1]]: return True          # never on the tasks it was cut from or can write
    return random.Random(f"never {kind} {task} v1").random() < 0.25


# --- the shares of the kinds ------------------------------------------------------------------------------------------------------------------------------

def counts(checkpoint=None) -> torch.Tensor:
    """(right, asked) of every kind, in memory that the loader's processes share: they read the shares of an epoch from it, train.py writes it between two epochs."""
    kept = torch.zeros(2, len(DRAWN), dtype=torch.double).share_memory_()
    return kept if checkpoint is None else kept.copy_(checkpoint["bank_counts"])


def shares(kept: torch.Tensor) -> list:
    w = FLOOR + 1 - kept[0] / kept[1].clamp(min=1); w = w / w.sum()
    for _ in range(4): w = w.clamp(max=MOST / len(w)); w = w / w.sum()
    return w.tolist()


def learned(kept: torch.Tensor, epoch: torch.Tensor) -> str:
    """Takes in what an epoch counted, an epoch before it at FADE, and says it for the log: right/asked of every kind in the order of DRAWN."""
    kept.mul_(FADE).add_(epoch); return "right_by_kind=" + ",".join(f"{int(r)}/{int(n)}" for r, n in epoch.T.tolist())


# --- the questions ----------------------------------------------------------------------------------------------------------------------------------------

class Practice:
    """grown: on the grids of bank_pool.py, for training beside RE-ARC data. Without it on those of the bank alone, for training without RE-ARC and for the measuring tools."""

    def __init__(self, grown: bool = False):
        b = self.bank = Bank(); every = tuple(dict.fromkeys(DRAWN + KEPT_BACK + KINDS + SIMPLE)); works = self.every = {k: [] for k in every}
        for i, op in enumerate(b.ops):
            if (k := kinds.general(op)) in works and len({b.task[g] for g in b.where[i]}) >= 4: works[k].append(i)
        self.simple = np.array([i for i, o in enumerate(b.ops) if o[0] in ("turn", "exchange") and isinstance(o[1], int)])
        self.members = {k: [i for i in v if b.ops[i][-1] not in HELD_COLOURS.get(k, ())] for k, v in works.items()}       # as the network sees them: what is practised, for the measuring tools
        self.held = {k: [i for i in works[k] if b.ops[i][-1] in HELD_COLOURS[k]] for k in HELD_COLOURS}                    # and what is not
        self._ids = np.array([i for k in HELD_COLOURS for i in works[k]]); self._paint = np.array([b.ops[i][-1] for i in self._ids]); self._row = np.array([n for n, k in enumerate(HELD_COLOURS) for _ in works[k]])
        self._out = np.zeros((len(HELD_COLOURS), 10), bool); self._out[np.arange(len(HELD_COLOURS))[:, None], list(HELD_COLOURS.values())] = True
        self.drawable = [i for k in KINDS + SIMPLE for i in works[k]]          # the rows of bank_pool.npz, as in the finished run
        if grown:
            import bank_pool
            more = bank_pool.read(b.grids); b.grids, b.table = more["grids"], more["table"]; steady = dict(zip(more["which"].tolist(), more["steady"].T)); assert sorted(steady) == sorted(self.drawable)
            b.task = [t for t, _ in b.grids]; b.where = [np.flatnonzero(steady[i]) if i in steady else None for i in range(len(b.ops))]
        m, first = len(b.grids), len(b.ops); assert grown or m == 1738; same, table, steady = np.array([mark(g) for _, g in b.grids], np.uint32), _cut["table"][:m], _cut["steady"][:m]; b.ops = b.ops + [("piece", n) for n in range(table.shape[1])]
        assert (table[steady] != 0).all() and (table != same[:, None])[steady].all() and len(_cut["table"]) == 14044; b.table = np.hstack([b.table, np.where(np.isin(np.arange(table.shape[1]), _list["pieces"] + _list["held"]), table, 0)]); b.where = list(b.where) + [np.flatnonzero(s) for s in steady.T]
        for n in (*_list["pieces"], *_list["held"]): works["piece", n] = self.members["piece", n] = [first + n]
        self.drawable = [i for k in DRAWN for i in works[k]]; at = _cut["at"]; ends = np.cumsum(_cut["shape"].astype(int).prod(1)); cells = _cut["cells"]
        self._made = {(int(g), first + int(n)): cells[e - h * w: e].reshape(h, w) for (g, n), (h, w), e in zip(at, _cut["shape"].astype(int), ends) if g < m}; self.first = first
        self._readings = {first + n: (np.flatnonzero(steady[:, n]), _cut[f"readings{n}"]) for n in _list["pieces"]}          # what else its pairs could mean: any practised piece from any side, in other colours. 1 the same answer, 0 another, 2 none
        self.task = b.task; met = {k: np.array([not never(k, t) for t in b.task]) for k in every}
        self.where = {i: b.where[i][met[k][b.where[i]]] for k in every for i in works[k] if b.where[i] is not None}                   # the grids an operation may be practised on
        self.new = {i: b.where[i][~met[k][b.where[i]]] for k in every for i in works[k] if b.where[i] is not None}                    # the grids of tasks that never meet it, for measuring
        self.not_here = {t: np.array([i for k in DRAWN + KEPT_BACK if k in KEPT_BACK or never(k, t) for i in works[k]], int) for t in set(b.task)}    # the operations a task never meets
        self.kind = np.full(len(b.ops), -1)
        for n, k in enumerate(every): self.kind[works[k]] = n

    def _leaks(self, grid: int, op: int, unseen) -> bool:
        """Does an operation of another kind that the grid's task never meets, or one in a colour held out from its kind, make the same grid of it? (Of its own kind only a measuring tool asks on such a task.)"""
        row, away = self.bank.table[grid], self.not_here[self.task[grid]]; return bool((row[away[self.kind[away] != self.kind[op]]] == row[op]).any() or (row[unseen] == row[op]).any())

    def _told(self, op: int, shown: list, asked: int) -> bool:
        """Of a piece: is there no practised piece, seen from any side or in other colours, that explains every shown pair and answers otherwise? (Our own kinds stand in the table in all colours and directions, there `rivals` sees to it.)"""
        if op not in self._readings: return True
        at, code = self._readings[op]; i = np.searchsorted(at, [*shown, asked]); return not ((code[i[:-1]] == 1).all(0) & (code[i[-1]] == 0)).any()

    def draw(self, seed: int, which=DRAWN, where=None, weights=None, colours=None) -> dict:
        """{"kind", "op", "shown": [grid numbers], "asked": grid number}. Every other operation of the bank that explains a shown pair gives the same answer on the asked grid.
        colours: what the network will see in place of the colours 0 to 9."""
        rng, b, where = random.Random(seed), self.bank, where or self.where
        unseen = self._ids[self._out[self._row, self._paint if colours is None else np.asarray(colours)[self._paint]]]    # the operations whose colour is held out from their kind
        for turn in range(4000):
            if turn % 400 == 0: kind = rng.choices(which, weights)[0]                                      # the kind stays while its operations and grids are tried, so that every kind gets its share
            op = rng.choice(self.every.get(kind) or self.members[kind])
            if not len(where[op]) or op in unseen: continue
            asked = int(rng.choice(where[op])); goal = b.table[asked]
            if self._leaks(asked, op, unseen) or kind not in SIMPLE and (goal[self.simple] == goal[op]).any(): continue
            many, shown, tasks = rng.choice((1, 2, 3)), [], {self.task[asked]}
            for g in rng.choices(self.where.get(op, b.where[op]), k=20):
                r = b.rivals(g, op)
                if self.task[g] in tasks or not ((goal[r] == goal[op]) | (goal[r] == 0)).all() or self._leaks(g, op, unseen): continue
                shown.append(int(g)); tasks.add(self.task[g])
                if len(shown) == many: break
            if len(shown) == many and self._told(op, shown, asked) and sum(x.size for g in (*shown, asked) for x in self.grids_of(g, op)) <= CELLS_A_SEQUENCE:
                return {"kind": kind, "op": op, "shown": shown, "asked": asked}
        raise RuntimeError("no question in 4000 tries")

    def grids_of(self, grid: int, op: int): return (self.bank.grids[grid][1], self._made[grid, op]) if op >= self.first else self.bank.pair(grid, op)

    def pair(self, grid: int, op: int) -> dict:
        x, y = self.grids_of(int(grid), int(op)); return {"input": x.tolist(), "output": y.tolist()}


_made: list = []


def practice(grown: bool = False) -> Practice:
    if not _made: _made.append(Practice(grown))             # build.py calls it once before the loader's processes start, so that they share it
    return _made[0]


def sequence(dataset, example, transform_index, mapping):
    """(tokens, separator, number of its kind) of one question, in the orientation and the colours of `example`, a sequence of the same batch. From a private seed of (task, RE-ARC or not, pair, visit)."""
    visit = example.demo_visit_override
    if visit is None: visit = int(example.augment_epoch_override or 0)
    p = practice(); q = p.draw(schedule_seed(dataset.seed, example.task_id, example.split, example.pair_index, FORMAT, bool(example.is_rearc), int(visit)),
                               weights=shares(dataset.bank_counts), colours=None if mapping is None else mapping[:10].tolist())
    tokens, separator = dataset.build_context_sequence(example, p.pair(q["asked"], q["op"]), int(transform_index or 0), mapping, visit=visit, demos=[p.pair(g, q["op"]) for g in q["shown"]])
    return tokens, separator, DRAWN.index(q["kind"])
