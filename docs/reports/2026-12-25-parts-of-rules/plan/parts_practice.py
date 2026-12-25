"""Halves of the ARC training tasks' programs as steps, beside every training batch (toy-NEO, 2026-12-25).

A rule is a choice (which cells) and an act (what is done with them). The chosen cells are written down as a marking: the cells in their own colours, every other cell the token "empty" (14).
MDLARC_NEO_PARTS=list, a third of the questions each, never two steps in one question:
    choice     shown 1 to 3 pairs  picture -> marking  of one choice                                                 asked  picture -> marking
    act        shown 1 to 3 pairs  picture, marking -> answer  of one act after different choices                    asked  picture, marking -> answer
    between    shown one pair  picture, answer -> marking  of an unrelated rule                                      asked  picture, answer -> marking
MDLARC_NEO_PARTS=told, the control: the same rules in one go, picture -> answer; half of the questions show three pairs of the rule itself, half show two pairs of its choice alone and two of its act
alone, as the list does. So this control is told as much as the list; only the marking is never written on the way to an answer.
Every question can be answered from what it shows: every other half (for `told` every other joining) that explains all shown pairs gives the same answer on the asked picture.
Halves, pictures, markings and answers come from parts_table.npz (make_parts.py, make_lists.py), made with hand-written programs of the training tasks: knowledge the model is given. Halves are
drawn by class, so that ten halves that differ in a colour or a direction alone are not practised ten times as often. What is kept back is not in the table's lists at all.
"""
from __future__ import annotations

import hashlib
import random
from pathlib import Path

import numpy as np

from common import EMPTY_TOKEN_ID, PARTS, PARTS_SHARE
from pair_identity import schedule_seed

FORMAT, CELLS_A_SEQUENCE, TABLE = "parts-practice-v1", 1500, Path(__file__).with_name("parts_table.npz")


def recorded(many: int):
    """What a checkpoint says about it; None without."""
    return {"a batch": int(many), "form": FORMAT, "arm": PARTS, "share": PARTS_SHARE, "table": hashlib.sha256(TABLE.read_bytes()).hexdigest()[:16]} if many else None


class Parts:
    def __init__(self, table=TABLE):
        t = np.load(table); self.t = {k: t[k] for k in t.files}; t = self.t
        cells = t["picture_size"].astype(np.int64).prod(1); self.picture_at = np.concatenate(([0], np.cumsum(cells))); self.first = t["first"]
        owner = np.repeat(np.arange(len(cells)), np.diff(self.first)); self.owner = owner; self.mark_at = np.concatenate(([0], np.cumsum(cells[owner])))
        self.answer_at = np.concatenate(([0], np.cumsum(t["answer_size"].astype(np.int64).prod(1)))); self.answer_no = {(int(p), int(i)): n for n, (p, i) in enumerate(t["answer_key"])}
        self.of, self.ids, self.task, self.joined = t["marks_of"], t["answer"], t["picture_task"], t["joined"]
        self.cc, self.cb = t["choice_class"], t["act_class"]
        self.choices = {}                                                                                # class -> [(choice, the pictures it can be asked on)]
        for c in np.flatnonzero(t["choice_asked"]):
            at = np.flatnonzero((self.of[:, c] >= 0) & ~t["part_of_task"][c][self.task])
            if len(at): self.choices.setdefault(int(self.cc[c]), []).append((int(c), at))
        self.after, self.rule = {}, {}                                                                   # act -> its (picture, marking, choices that give the marking); joining -> its (picture, marking)
        for p, w, b in t["entry"].tolist():
            cs = [int(c) for c in np.flatnonzero((self.of[p] == w) & self.joined[:, b]) if not t["part_of_task"][c][self.task[p]]]
            if cs:
                self.after.setdefault(b, []).append((p, w, cs))
                for c in cs: self.rule.setdefault((c, b), []).append((p, w))
        self.acts = {}
        for b in sorted(self.after): self.acts.setdefault(int(self.cb[b]), []).append(b)
        self.rules = {}
        for (c, b), v in sorted(self.rule.items()):
            if len({self.task[p] for p, _ in v}) >= 4: self.rules.setdefault(int(self.cb[b]), []).append((c, b))

    # grids -------------------------------------------------------------------------------------------------------------------------------------------------
    def _grid(self, flat, at, size): return flat[at: at + int(size[0]) * int(size[1])].reshape(int(size[0]), int(size[1])).tolist()
    def picture(self, p): return self._grid(self.t["pictures"], self.picture_at[p], self.t["picture_size"][p])
    def marking(self, p, w): return self._grid(self.t["marks"], self.mark_at[self.first[p] + w], self.t["picture_size"][p])
    def answer(self, p, w, b):
        n = self.answer_no[p, int(self.ids[self.first[p] + w, b])]; return self._grid(self.t["answers"], self.answer_at[n], self.t["answer_size"][n])

    def _all(self, p):
        """[choice, act]: the answer of every joining on picture p as a number, 0 where there is none."""
        of = self.of[p]; return np.where(of[:, None] >= 0, self.ids[self.first[p] + np.maximum(of, 0)], 0)

    def _apart(self, rng, entries, many, tasks, tries=30):
        got = []
        for _ in range(tries):
            e = entries[rng.randrange(len(entries))]
            if self.task[e[0]] in tasks: continue
            got.append(e); tasks.add(self.task[e[0]])
            if len(got) == many: return got
        return None

    # questions: numbers first ------------------------------------------------------------------------------------------------------------------------------
    def choice(self, rng):
        c, at = rng.choice(self.choices[rng.choice(self._cc)]); many = rng.choice((1, 2, 3)); e = self._apart(rng, [(int(p),) for p in rng.choices(at, k=12)], many + 1, set())
        if e is None: return None
        *shown, (x,) = e; fits = np.logical_and.reduce([self.of[p] == self.of[p, c] for p, in shown]); there = self.of[x][fits]
        return dict(form="choice", part=c, shown=[p for p, in shown], asked=x) if (there[there >= 0] == self.of[x, c]).all() else None

    def _acts_shown(self, rng, b, many, tasks, but=None):
        """Markings of different choices before act b, as far as it has that many partners."""
        entries, got, seen = self.after[b], [], set() if but is None else {but}; few = len({int(self.cc[c]) for c in np.flatnonzero(self.joined[:, b])}) <= many + 1
        for _ in range(60):
            p, w, cs = entries[rng.randrange(len(entries))]; c = rng.choice(cs); k = int(self.cc[c])
            if self.task[p] in tasks or k == but or (k in seen and not few): continue
            got.append((p, w, c)); tasks.add(self.task[p]); seen.add(k)
            if len(got) == many: return got
        return None

    def act(self, rng):
        b = rng.choice(self.acts[rng.choice(self._cb)]); e = self._acts_shown(rng, b, rng.choice((1, 2, 3)) + 1, set())
        if e is None: return None
        row = lambda q: self.ids[self.first[q[0]] + q[1]]  # noqa: E731
        fits = np.logical_and.reduce([row(q) == row(q)[b] for q in e[:-1]]); there = row(e[-1])[fits]
        return dict(form="act", part=b, shown=e[:-1], asked=e[-1]) if (there[there > 0] == row(e[-1])[b]).all() else None

    def between(self, rng):
        b, o = (rng.choice(self.acts[k]) for k in rng.sample(self._cb, 2)); p, w, cs = rng.choice(self.after[b]); q, v, ds = rng.choice(self.after[o]); mine = self.ids[self.first[p]: self.first[p + 1], b]
        if self.task[p] == self.task[q] or {int(self.cc[c]) for c in cs} & {int(self.cc[c]) for c in ds} or (mine == mine[w]).sum() > 1: return None        # another marking before the same act gives this answer
        return dict(form="between", part=b, shown=[(q, v, o)], asked=(p, w, b))

    def own(self, rng):
        c, b = rng.choice(self.rules[rng.choice(self._rb)]); e = self._apart(rng, self.rule[c, b], 4, set())
        if e is None: return None
        fits = np.logical_and.reduce([(t := self._all(p)) == t[c, b] for p, _ in e[:-1]]); there = self._all(e[-1][0]); goal = there[c, b]; there = there[fits]
        return dict(form="own", part=(c, b), shown=e[:-1], asked=e[-1]) if (there[there > 0] == goal).all() else None

    def told(self, rng):
        c, b = rng.choice(self.rules[rng.choice(self._rb)]); x, w = rng.choice(self.rule[c, b]); tasks = {self.task[x]}; at = next(v for d, v in self.choices[int(self.cc[c])] if d == c)
        first = self._apart(rng, [(int(p),) for p in rng.choices(at, k=12)], 2, tasks); then = first and self._acts_shown(rng, b, 2, tasks, int(self.cc[c]))
        if not then: return None
        fc = np.logical_and.reduce([self.of[p] == self.of[p, c] for p, in first]); fb = np.logical_and.reduce([(r := self.ids[self.first[p] + v]) == r[b] for p, v, _ in then])
        there = self._all(x); goal = there[c, b]; there = there[np.ix_(fc, fb)]
        return dict(form="told", part=(c, b), choice=[p for p, in first], act=then, asked=(x, w)) if (there[there > 0] == goal).all() else None

    # and as grids ------------------------------------------------------------------------------------------------------------------------------------------
    def pairs(self, q):
        """(shown pairs, asked pair) of the numbers of a question"""
        X, W, Y = self.picture, self.marking, self.answer; form, b = q["form"], q["part"]
        if form == "choice": *shown, asked = ({"input": X(p), "output": W(p, self.of[p, b])} for p in (*q["shown"], q["asked"]))
        elif form == "act": *shown, asked = ({"beside": X(p), "input": W(p, w), "output": Y(p, w, b)} for p, w, _ in (*q["shown"], q["asked"]))
        elif form == "between": *shown, asked = ({"beside": X(p), "input": Y(p, w, a), "output": W(p, w)} for p, w, a in (*q["shown"], q["asked"]))
        elif form == "own": *shown, asked = ({"input": X(p), "output": Y(p, w, b[1])} for p, w in (*q["shown"], q["asked"]))
        else:
            c, b = b; p, w = q["asked"]; asked = {"input": X(p), "output": Y(p, w, b)}
            shown = [{"input": X(p), "output": W(p, self.of[p, c])} for p in q["choice"]] + [{"beside": X(p), "input": W(p, w), "output": Y(p, w, b)} for p, w, _ in q["act"]]
        return shown, asked

    def draw_numbers(self, seed: int, arm: str = PARTS, form: str | None = None) -> dict:
        rng = random.Random(seed); self._cc, self._cb, self._rb = sorted(self.choices), sorted(self.acts), sorted(self.rules); form = form or rng.choice(("choice", "act", "between") if arm == "list" else ("own", "told"))
        for _ in range(4000):
            q = getattr(self, form)(rng)
            if q is None: continue
            shown, asked = self.pairs(q)
            if sum(len(g) * len(g[0]) for p in (*shown, asked) for g in p.values()) <= CELLS_A_SEQUENCE: return q
        raise RuntimeError("no question in 4000 tries")

    def draw(self, seed: int) -> dict:
        shown, asked = self.pairs(self.draw_numbers(seed)); return {"shown": shown, "asked": asked}


_made: list = []


def steps() -> Parts:
    if not _made: _made.append(Parts())                     # build.py calls it once before the loader's processes start, so that they share it
    return _made[0]


def sequence(dataset, example, transform_index, mapping):
    """(tokens, separator) of one question, in the orientation and the colours of `example`, a sequence of the same batch. From a private seed of (task, pair, visit)."""
    visit = example.demo_visit_override
    if visit is None: visit = int(example.augment_epoch_override or 0)
    q = steps().draw(schedule_seed(dataset.seed, example.task_id, example.split, example.pair_index, FORMAT, int(visit)))
    return dataset.build_context_sequence(example, q["asked"], int(transform_index or 0), mapping, visit=visit, demos=q["shown"])


assert EMPTY_TOKEN_ID == 14                                  # the table writes an empty cell as 14
