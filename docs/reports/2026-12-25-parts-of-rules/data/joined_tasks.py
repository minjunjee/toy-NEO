#!/usr/bin/env python3
"""New ARC tasks put together from parts of known ones: what comes back is a part, seldom a task.

The solution programs of the 400 ARC-AGI-1 training tasks (RE-ARC's verifiers.py, Hodel 2024) are straight-line code. Cut at one value it computes on the
way, a program falls in two. The FRONT computes the value from the input: which cells, which object, which colour, how many. The BACK takes the input and
the value to the output: what is done with it. A new task is the front of one program and the back of another, cut at values of one kind, on RE-ARC
inputs of one of the two. Outputs are computed, so every pair is exact.

  library    the parts the stream is made of: 283 fronts and 247 backs of at most 8 lines, so that each is asked more than 4,000 times in the run on average; a RE-ARC task is asked
             3,300 times in the run it is compared with. A part that joins with few others is left out; of the parts of one kind that a single program alone has, one is taken
  usable     every pair gives a legal grid; the input comes back in at most a fifth of the pairs; at least half of the outputs are different; at most a fifth
             has a single colour; at least four in five outputs differ from what each parent program gives there
  settled    no output hangs on the order in which Python walks a set. The largest object is taken whichever comes first when two are equally large, and no demonstration could tell
             which; so every output is made again with the sets walked backwards, and a pair that changes is not taken. Without this one pair in five was
             of that kind; of those taken about one in a hundred still changes in some other order
  telling    a pair is taken when none of eight other fronts of that kind, and none of eight other backs, gives its output as well. The programmer reads one pair alone, so a pair that
             does not tell its parts could only give a wrong code. This is a sieve and no proof: with both parts free about every second pair fits more than one front or back
             (joined_tasks_limits.py names)
  family     five tasks of ten pairs. ASKED: front b and back a. FRONT SOURCES: front b and two other backs. BACK SOURCES: two other fronts and back a. So the
             asked rule can be told from one pair of each source: what the first two have in common, then what the last two have in common. In two families of five the first
             front source shows the value of b itself, drawn on an empty grid. Of two tasks that share a part, the rule of the one gives at most a fifth of the
             other's outputs: no source shows the asked rule
  kept out   20 training tasks: no part of theirs is in the stream, and neither the stream's run nor the run it is compared with is trained on them
  reserved   one pairing in ten, told by a hash of its two parts: never in the stream, for the test of pairings never met. Parts that differ in a colour or a direction alone
             count as one here, because training turns and recolours every question. A test task whose answers any other pairing gives as well, one that the stream may hold, is dropped
  dropped    a task whose program gives every demonstration of an ARC-AGI-1 evaluation task, up to a change of the colours of its answers, or is too slow to tell; their test
             pairs are not read for this

Two fronts that give the same values on the probe inputs count as one part, and so do two backs with the same text, whichever programs they come from.

    python scripts/arc/joined_tasks.py parts --out <dir> --procs 32          cuts the programs, names the parts, splits them, draws the library: parts.json, rearc_*
                                                                             --table <parts.json> takes all of that from there: which values a program can be cut at hangs
                                                                             on the grids it is tried on, and the runs use docs/reports/neo-on-arc/joined-parts.json
    python scripts/arc/joined_tasks.py make  --out <dir> --procs 32          the stream, one file an epoch (330 of 152 families); goes on where it stopped
    python scripts/arc/joined_tasks.py again --out <dir> --procs 32          the stream for the control: the families of the first epoch in every epoch, with new pairs
    python scripts/arc/joined_tasks.py test  --out <dir> --procs 32          the test families, a group each: GROUPS below
    python scripts/arc/joined_tasks.py pack  --out <dir>                     files -> stream_packed/, stream_again_packed/, test_packed/: arrays which the loader maps
    python scripts/arc/joined_tasks.py assets --out <dir>                    the training files of the runs: assets_rearc/ without the kept-out tasks, assets_stream/ without all 400

Weak supervision, to be said wherever a result is: the tasks come from programs a person wrote, and some show a value those programs compute on the way. A model is shown pairs of
grids only, never a program, a part's name or where a program was cut.
"""
from __future__ import annotations

import argparse
import ast
import collections
import json
import multiprocessing
import random
import re
import signal
import time
import zlib
from pathlib import Path

import numpy as np

RE_ARC = Path("/data/minjun_dev/toy-NEO/arc/re-arc")                           # dsl.py and verifiers.py
ASSETS = Path("/data/minjun_dev/toy-NEO/arc/external/mdl_work/twostage_rearc/assets")     # of the two-stage setting; its rearc_challenges.json holds the pairs, 400 tasks x about 1,000
EVALUATION = Path("/data/minjun_dev/toy-NEO/arc/ARC-AGI/data/evaluation")
KINDS = ("cells", "object", "objects", "place", "number", "colour", "grid")
COLOUR_ARGUMENTS = {"fill": (1,), "underfill": (1,), "recolor": (0,), "replace": (1, 2), "switch": (1, 2), "canvas": (0,), "ofcolor": (1,), "colorfilter": (1,),
                    "colorcount": (1,), "cellwise": (2,)}
COLOUR_MAKERS = {"mostcolor", "leastcolor", "color", "index"}
ROLES = ("asked", "front source", "front source", "back source", "back source")  # of the stream; "many sources" has more
PAIRS = 10                                                                     # a task has so many pairs, all with different inputs
KEPT_OUT = set("0a938d79 178fcbfb 1caeab9d 253bf280 28e73c20 29623171 4347f46a 6cf79266 8a004b2b 8d5021e8 928ad970 9565186b aedd82e4 b94a9452 ce22a75a d406998b d631b094 e8593010 "
               "ef135b50 f5b8619d".split())                                     # drawn once among the 75 training tasks that have no twin (mdl_edit_list.SAME_RULE) and whose program
#                                                                                holds a front and a back of at most ONE_STEP lines that no other program has: 40 such fronts, 41 such backs
EPOCHS, FAMILIES = 330, 152                                                    # 152 families x 25 questions = 380 training tasks x 10, the RE-ARC questions of an epoch
SHORT = 8                                                                      # lines at most of a part of the library
ONE_STEP = 5                                                                   # lines at most of a new part in the test: about one step
JOINS = 12, 3                                                                  # a part of the library was tried with so many others and gave a usable task with at least so many
DRAWN = 0.5                                                                    # of the families are to have a front source that shows the value itself; about two in five get one
OTHERS = 8                                                                     # other fronts, and other backs, that must not give the output of a pair as well
SLOW = 0.25                                                                    # seconds: a program that needs longer for a grid is taken to fail there
GROUPS = {"as trained": 200,                                                    # of the test, families in each. Drawn as the stream is: was the form of question learned at all?
          "pairing never met": 400,
          "new front": 200, "new back": 200,                                    # exactly one part is new and about one step long: it comes from a program that was kept out
          "whole new task": 100,                                                # a kept-out training task as it is
          "three parts": 200,                                                   # the stream joins two at most; no sources
          "many sources": 100,                                                  # pairings never met, with MANY sources a part instead of two: what is a part's code across tasks?
          "met again": 100,                                                     # families of the first epoch, which the control stream has in every epoch, with new pairs
          "evaluation": 0}                                                      # evaluation tasks that a front and a back of training programs solve exactly (--evaluation-parts)
MANY = 8


# --- programs and their parts ---------------------------------------------------------------------------------------------------------------------

class Backwards(frozenset):
    """A set that gives its members in the opposite order: a program that takes the first of a set, or the largest of equals, takes another one."""
    __slots__ = ()

    def __iter__(self):
        return iter(list(frozenset.__iter__(self))[::-1])


class BackwardsSet(set):
    """The same for a set that changes."""

    def __iter__(self):
        return iter(list(set.__iter__(self))[::-1])


for _name in ("__or__", "__and__", "__sub__", "__xor__", "__ror__", "__rand__", "__rsub__", "__rxor__", "union", "intersection", "difference"):    # these would give a plain frozenset
    setattr(Backwards, _name, (lambda usual: lambda self, *others: Backwards(usual(self, *others)))(getattr(frozenset, _name)))


class Language:
    """The functions of the language and the programs as lines (name, expression)."""

    def __init__(self, functions: str, programs: str, backwards: bool = False) -> None:
        self.names: dict = {"frozenset": Backwards, "set": BackwardsSet} if backwards else {}
        exec(compile(functions, "dsl.py", "exec"), self.names)
        self.lines, self.made = {}, {}
        for f in ast.parse(programs).body:
            if isinstance(f, ast.FunctionDef) and f.name.startswith("verify_"):
                self.lines[f.name[len("verify_"):]] = [(s.targets[0].id, s.value) for s in f.body if isinstance(s, ast.Assign)] + [("RETURN", f.body[-1].value)]

    def needed(self, task: str, wanted: str, given: tuple = ()) -> list:
        """The lines that `wanted` needs when the values `given` are handed in."""
        want, out = {wanted}, []
        for name, line in reversed(self.lines[task]):
            if name in want and name not in given:
                out.append((name, line))
                want |= names_in(line)
        return out[::-1]

    def text(self, task: str, wanted: str, given: tuple = ()) -> str:
        """The same with the names of the program taken out, so that two programs with one text are one part."""
        lines = self.needed(task, wanted, given)
        new = {name: f"v{i}" for i, name in enumerate([*given, *(name for name, _ in lines)])}
        renamed = [ast.unparse(line) for _, line in lines]
        out = []
        for (name, _), line in zip(lines, renamed):
            tree = ast.parse(line, mode="eval")
            for n in ast.walk(tree):
                if isinstance(n, ast.Name) and n.id in new:
                    n.id = new[n.id]
            out.append(f"{new[name]} = {ast.unparse(tree)}")
        return "\n".join(out)

    def part(self, task: str, wanted: str, given: tuple = ()):
        """(grid, *given) -> wanted"""
        key = task, wanted, given
        if key not in self.made:
            lines = [f"    {name} = {ast.unparse(line)}" for name, line in self.needed(task, wanted, given)]
            scope = dict(self.names)
            exec(f"def part({', '.join(('I', *given))}):\n" + "\n".join([*lines, f"    return {wanted}"]), scope)
            self.made[key] = scope["part"]
        return self.made[key]


ALIKE = {name: group[0] for group in (("hmirror", "vmirror", "dmirror", "cmirror"), ("rot90", "rot270"), ("tophalf", "bottomhalf", "lefthalf", "righthalf"), ("hconcat", "vconcat"),
                                      ("hsplit", "vsplit"), ("uppermost", "lowermost", "leftmost", "rightmost"), ("ulcorner", "urcorner", "llcorner", "lrcorner"), ("hline", "vline"),
                                      ("hfrontier", "vfrontier"), ("hupscale", "vupscale"), ("height", "width"), ("vperiod", "hperiod"), ("hmatching", "vmatching")) for name in group}


def but_for_view(text: str) -> str:
    """The text of a part without its constants and with one name for the functions that a turn of the grid turns into each other. Training turns and recolours every question, so two
    parts that differ in a colour or a direction alone are one thing to the network."""
    return re.sub(r"\w+", lambda m: ALIKE.get(m[0], "N" if m[0].isupper() and len(m[0]) > 1 else m[0]), text)


def alike(cuts: list, side: str, texts: list) -> list:
    """For every cut the name of the class of its part: parts whose texts are the same but for the view, or that share a name with one of these, are of one class."""
    root: dict = {}

    def find(x):
        while root.setdefault(x, x) != x:
            root[x] = x = root[root[x]]
        return x
    for c, text in zip(cuts, texts):
        a, b = sorted((find(c[side]), find(f"~{c['kind']} {but_for_view(text)}")))
        root[b] = a                                                             # names of parts come before "~", so a class has the name of one of its parts
    return [find(c[side]) for c in cuts]


def names_in(line) -> set:
    return {n.id for n in ast.walk(line) if isinstance(n, ast.Name)}


def legal(grid) -> bool:
    return (isinstance(grid, tuple) and 0 < len(grid) <= 30 and all(isinstance(row, tuple) and len(row) == len(grid[0]) for row in grid) and 0 < len(grid[0]) <= 30
            and all(type(cell) is int and 0 <= cell <= 9 for row in grid for cell in row))


def kind_of(value) -> str | None:
    """The kind of a value a program holds; None for a function, a truth value alone or anything a cut is not made at."""
    if type(value) is int:
        return "number"
    if isinstance(value, tuple):
        if legal(value) and max(len(value), len(value[0])) > 2:
            return "grid"
        return "place" if len(value) == 2 and all(type(v) is int for v in value) else None
    if isinstance(value, frozenset) and value:
        if all(isinstance(v, frozenset) for v in value):
            return "objects"
        if all(isinstance(v, tuple) and len(v) == 2 and isinstance(v[1], tuple) for v in value):
            return "object"
        if all(isinstance(v, tuple) and len(v) == 2 and all(type(c) is int for c in v) for v in value):
            return "cells"
    return None


def is_colour(lines: list, name: str) -> bool:
    """Is this number made as a colour, or handed on as one?"""
    for made, line in lines:
        if made == name and isinstance(line, ast.Call) and isinstance(line.func, ast.Name) and line.func.id in COLOUR_MAKERS:
            return True
        for n in ast.walk(line):
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name):
                if any(isinstance(a, ast.Name) and a.id == name and i in COLOUR_ARGUMENTS.get(n.func.id, ()) for i, a in enumerate(n.args)):
                    return True
    return False


class Late(Exception):
    pass


def ring(*_) -> None:
    raise Late


def run(function, *values, seconds: float = 0.5, late=None):
    """What the function gives, None when it fails and `late` when it takes too long. The time is the processor's, so that the load of the machine does not change what is made. The
    alarm may still ring while it is being switched off."""
    try:
        signal.setitimer(signal.ITIMER_PROF, seconds)
        try:
            out = function(*values)
        except Late:
            raise
        except Exception:
            out = None
        signal.setitimer(signal.ITIMER_PROF, 0)
        return out
    except Late:
        signal.setitimer(signal.ITIMER_PROF, 0)
        return late


def digest(value) -> int:
    def flat(v) -> str:
        if isinstance(v, frozenset):
            return "{" + ",".join(sorted(map(flat, v))) + "}"
        return "(" + ",".join(map(flat, v)) + ")" if isinstance(v, tuple) else repr(v)
    return zlib.crc32(flat(value).encode())


def cuts_of(language: Language, task: str, grids: list) -> list:
    """The values at which a program is cut: of one kind on all grids, not the same everywhere, computed from the input, needed by the output, not the output itself."""
    lines, main = language.lines[task], {name for name, _ in language.needed(task, "RETURN")}
    if isinstance(lines[-1][1], ast.Name):
        main -= {lines[-1][1].id}
    held = []
    for grid in grids:
        names = dict(language.names, I=grid)
        def whole():
            for name, line in lines:
                names[name] = eval(compile(ast.Expression(line), task, "eval"), names)
            return True
        if run(whole, seconds=4.0) is None:
            return []
        held.append(names)
    out = []
    for name, _ in lines[:-1]:
        kinds = {kind_of(names[name]) for names in held}
        if name not in main or len(kinds) != 1 or None in kinds or len({digest(names[name]) for names in held}) == 1:
            continue
        front, back = language.needed(task, name), language.needed(task, "RETURN", (name,))
        if not any("I" in names_in(line) for _, line in front):
            continue
        kind = kinds.pop()
        out.append({"task": task, "value": name, "kind": "colour" if kind == "number" and is_colour(lines, name) else kind, "front steps": len(front), "back steps": len(back) - 1})
    return out


def picture(kind: str, grid: tuple, value) -> tuple | None:
    """A value drawn: cells or a place in grey on black, objects as they are on the grid's most common colour, a grid as it is, a colour as a cross, a number as so many grey cells."""
    if kind == "grid":
        return value
    if kind == "colour":
        return (0, value, 0), (value,) * 3, (0, value, 0)
    if kind == "number":
        return tuple(tuple(5 if 10 * r + c < value else 0 for c in range(10)) for r in range(3)) if 0 <= value <= 30 else None
    if kind in ("cells", "place"):
        on, rest = dict.fromkeys(value if kind == "cells" else (value,), 5), 0
    else:
        on = {at: cell for thing in (value if kind == "objects" else (value,)) for cell, at in thing}
        rest = collections.Counter(cell for row in grid for cell in row).most_common(1)[0][0]
    return tuple(tuple(on.get((r, c), rest) for c in range(len(grid[0]))) for r in range(len(grid)))


def drawing(kind: str) -> dict:
    """The back that draws the value. It belongs to no program."""
    return {"task": "drawn", "value": kind, "kind": kind, "back": f"drawn {kind}", "back class": f"drawn {kind}", "back steps": 1}


# --- inputs of RE-ARC, all processes read one file -------------------------------------------------------------------------------------------------

class Inputs:
    """The pairs of RE-ARC: inputs for new tasks, outputs because a training task as it is needs no program."""

    def __init__(self, folder: Path) -> None:
        self.cells = np.load(folder / "rearc_cells.npy", mmap_mode="r")
        self.index = np.load(folder / "rearc_index.npy")                      # offset, rows, columns of the input, then of the output
        self.first = json.loads((folder / "rearc_tasks.json").read_text())   # task -> [first row, count]

    def many(self, task: str) -> int:
        return self.first[task][1]

    def grid(self, task: str, i: int, side: int = 0) -> tuple:
        at, rows, columns = (int(v) for v in self.index[self.first[task][0] + i][3 * side: 3 * side + 3])
        flat = self.cells[at: at + rows * columns].tolist()
        return tuple(tuple(flat[r * columns: (r + 1) * columns]) for r in range(rows))


def pairs_of(source: Path):
    """(task, its pairs) from a file of the training code, {task: {"train": pairs}}, or from a folder of RE-ARC's <task>.json."""
    if source.is_dir():
        for path in sorted(source.glob("*.json")):
            yield path.stem, json.loads(path.read_text())
    else:
        for task, value in sorted(json.loads(source.read_text()).items()):
            yield task, value["train"]


def write_inputs(folder: Path, source: Path) -> None:
    cells, index, first, at = [], [], {}, 0
    for task, pairs in pairs_of(source):
        first[task] = [len(index), len(pairs)]
        for p in pairs:
            row = []
            for side in ("input", "output"):
                grid = np.array(p[side], dtype=np.uint8)
                cells.append(grid.ravel())
                row += [at, *grid.shape]
                at += grid.size
            index.append(row)
    np.save(folder / "rearc_cells.npy", np.concatenate(cells))
    np.save(folder / "rearc_index.npy", np.array(index, dtype=np.int64))
    (folder / "rearc_tasks.json").write_text(json.dumps(first))


# --- one new task ---------------------------------------------------------------------------------------------------------------------------------

def why_not(pairs: list, parents: list) -> str:
    """Why a list of (input, output) is no usable task; "" when it is one. parents: for each parent a function from the number of a pair to its output there."""
    n, outputs = len(pairs), [y for _, y in pairs]
    if sum(x == y for x, y in pairs) > n // 5:
        return "the input comes back"
    if len(set(outputs)) < max(2, n // 2):
        return "few different answers"
    if sum(len({c for row in y for c in row}) == 1 for y in outputs) > n // 5:
        return "one colour"
    for parent in parents:
        same = 0
        for i, y in enumerate(outputs):
            same += parent(i) == y
            if same > n // 5:
                return "a parent does the same"
            if i + 1 - same >= n - n // 5:
                break
    return ""


def keeps_size(pairs: list) -> bool:
    return all(len(x) == len(y) and len(x[0]) == len(y[0]) for x, y in pairs)


def recolouring(made: tuple, wanted: tuple, known: dict) -> dict | None:
    """The one-to-one change of colours that turns one grid into the other and goes on from `known`; None when there is none."""
    if not legal(made) or len(made) != len(wanted) or len(made[0]) != len(wanted[0]):
        return None
    change = dict(known)
    for a, b in zip(sum(made, ()), sum(wanted, ())):
        if change.setdefault(a, b) != b:
            return None
    return change if len(set(change.values())) == len(change) else None


def reproduces(task, own: list, evaluation: list, most: float = 2.0) -> str:
    """The name of an evaluation task whose demonstrations the function gives, all of them, as they are or after one change of colours of its answers: a run permutes colours, so a rule
    that writes red practises the same rule in yellow. "" without; "not told" when one demonstration takes the function longer than half a second or all together `most` seconds.
    own: pairs of the function. One that never changes the size of a grid is not tried on tasks that do."""
    same, start = keeps_size(own), time.process_time()
    for name, demonstrations, evaluation_same in evaluation:
        if evaluation_same or not same:
            change: dict | None = {}
            for x, y in demonstrations:
                made = run(task, x, late=Late)
                if made is Late:
                    return "not told"
                change = recolouring(made, y, change)
                if change is None:
                    break
            else:
                return name
        if time.process_time() - start > most:
            return "not told"
    return ""


class Maker:
    """Draws parts and joins them. One a process."""

    def __init__(self, folder: Path, source: Path, evaluation: Path | None) -> None:
        text = (source / "dsl.py").read_text(), (source / "verifiers.py").read_text()
        self.language, self.backwards = Language(*text), Language(*text, backwards=True)
        self.inputs, table = Inputs(folder), json.loads((folder / "parts.json").read_text())
        self.cuts, self.split = table["cuts"], table["split"]                 # split: task -> known or kept out
        self.library = {side: by_part([self.cuts[i] for i in table["library"][side]], side) for side in SIDES}
        self.evaluation = read_demonstrations(evaluation) if evaluation else []
        self.why: collections.Counter = collections.Counter()

    def whole(self, task: str):
        return self.language.part(task, "RETURN")

    def joined(self, b: dict, a: dict, middle: dict | None = None, language: Language | None = None):
        """grid -> grid: front of b, then back of a; with `middle` the lines of a third program between its values "value" and "to"."""
        part = (language or self.language).part
        front = part(b["task"], b["value"])
        if a["task"] == "drawn":
            return lambda grid: picture(a["kind"], grid, front(grid))
        back = part(a["task"], "RETURN", (a["value"],))
        if middle is None:
            return lambda grid: back(grid, front(grid))
        between = part(middle["task"], middle["to"], (middle["value"],))
        return lambda grid: back(grid, between(grid, front(grid)))

    def settled(self, *parts):
        """(input, output) -> does the output stay the same when the sets are walked backwards? parts: as `joined` takes them."""
        again = self.joined(*parts, language=self.backwards)
        return lambda x, y: run(again, x, seconds=2 * SLOW) == y

    def pairs(self, function, sources: list, parents: list, rng: random.Random, tells=None) -> tuple | None:
        """(PAIRS pairs, the task whose inputs they use) of a usable task, None when there is none on the inputs of `sources`. parents: training tasks, or functions.
        tells: may this pair (input, output) be taken? Asked of the pairs of a usable task alone, because it is slow; others come in the place of those that may not."""
        for source in sources:
            places = rng.sample(range(self.inputs.many(source)), min(self.inputs.many(source), 6 * PAIRS))
            out, taken, at = [], [], 0

            def outputs(parent):
                if parent == source:                                            # RE-ARC holds what this one gives
                    return lambda n: self.inputs.grid(source, taken[n], 1)
                call = self.whole(parent) if isinstance(parent, str) else parent
                return lambda n: run(call, out[n][0], seconds=SLOW)
            for wanted in (None, tells) if tells else (None,):                  # first any PAIRS pairs, then the telling ones among them and those after them
                if wanted:
                    kept = [n for n, pair in enumerate(out) if wanted(*pair)]
                    out, taken = [out[n] for n in kept], [taken[n] for n in kept]
                while len(out) < PAIRS and at < len(places) and not (at == 2 * PAIRS and len(out) < 3):    # colours and numbers coincide often: up to 60 inputs are tried
                    x = self.inputs.grid(source, places[at])
                    y = run(function, x, seconds=SLOW)
                    if not legal(y):
                        break
                    if not wanted or wanted(x, y):
                        out.append((x, y))
                        taken.append(places[at])
                    at += 1
                why = "no grid" if len(out) < PAIRS and not wanted else "pairs that do not tell" if len(out) < PAIRS else (
                    "the same input twice" if len({x for x, _ in out}) < PAIRS else why_not(out, [outputs(p) for p in parents]))
                if why:
                    break
            self.why[why or "usable"] += 1
            if not why:
                return out, source
        return None

    def telling(self, b: dict, a: dict, rng: random.Random):
        """(input, output) -> does the pair of front b, back a tell both by itself? OTHERS other fronts and as many other backs are tried in their places."""
        fronts = [self.language.part(c["task"], c["value"]) for c in self.others("front", b, rng)]
        backs = [] if a["task"] == "drawn" else [self.language.part(c["task"], "RETURN", (c["value"],)) for c in self.others("back", a, rng)]
        front = self.language.part(b["task"], b["value"])
        back = (lambda grid, value: picture(a["kind"], grid, value)) if a["task"] == "drawn" else self.language.part(a["task"], "RETURN", (a["value"],))

        def tells(x, y) -> bool:
            value = run(front, x, seconds=SLOW)
            return (all(run(other, x, value, seconds=SLOW) != y for other in backs)
                    and all(run(lambda grid, other=other: back(grid, other(grid)), x, seconds=SLOW) != y for other in fronts))
        return tells

    def others(self, side: str, part: dict, rng: random.Random) -> list:
        """Other parts of the library that could stand in the place of this one."""
        ids = sorted(i for i in self.library[side][part["kind"]] if i != part[side])
        return [rng.choice(self.library[side][part["kind"]][i]) for i in rng.sample(ids, min(OTHERS, len(ids)))]

    def met_as(self, task: dict, new: bool = False) -> bool:
        """Does any pairing of the library give every output of the task? Then a pairing never met was met under another name, for example as the same lines cut one line later, or a task
        with a new part needs none. A pairing that is kept back itself, the task's own among them, does not count for the first."""
        (x, y), *rest = task["pairs"]
        for kind in KINDS:
            by: dict = collections.defaultdict(list)                            # value handed over -> the fronts that give it on the first input
            for b, *_ in self.library["front"][kind].values():
                value = run(self.language.part(b["task"], b["value"]), x, seconds=SLOW)
                if value is not None:
                    by[value].append(b)
            for a in (*(own[0] for own in self.library["back"][kind].values()), drawing(kind)):
                shown = a["task"] == "drawn"
                back = (lambda grid, value, kind=kind: picture(kind, grid, value)) if shown else self.language.part(a["task"], "RETURN", (a["value"],))
                for value, fronts in by.items():
                    if run(back, x, value, seconds=SLOW) == y and any((new or shown or not reserved(b, a)) and all(run(self.joined(b, a), p, seconds=SLOW) == q for p, q in rest)
                                                                      for b in fronts):
                        self.why["known under another name"] += 1
                        return True
        return False

    def of_evaluation(self, function, pairs: list) -> bool:
        """Is this a task of the evaluation set, or too slow a program to tell? The slowest question about a task, asked last: up to 400 grids."""
        found = reproduces(function, pairs, self.evaluation)
        if found:
            self.why["too slow to tell" if found == "not told" else "an evaluation task"] += 1
        return bool(found)

    def rule(self, task: dict):
        """grid -> grid of a made task."""
        return self.whole(task["back"]["task"]) if task["front"] is task["back"] else self.joined(task["front"], task["back"])

    def apart(self, one: dict, other: dict) -> bool:
        """Are these the rules of two different tasks? Neither gives more than a fifth of the other's outputs."""
        for task, rule in ((one, self.rule(other)), (other, self.rule(one))):
            n, same = len(task["pairs"]), 0
            for i, (x, y) in enumerate(task["pairs"]):
                same += run(rule, x, seconds=SLOW) == y
                if same > n // 5:
                    self.why["the rule of another task of the family"] += 1
                    return False
                if i + 1 - same >= n - n // 5:
                    break
        return True

    def new_task(self, b: dict, a: dict, rng: random.Random, inputs: list | None = None, tell: bool = True) -> dict | None:
        """The task front b, back a; with a is b the training task as it is. The inputs are those of one of the two programs, drawn; the other's are tried when the first do not work.
        inputs: the programs whose inputs are tried, in this order. tell: every pair has to tell its two parts. Every output has to be settled."""
        if a is b:
            pairs = [(self.inputs.grid(a["task"], i), self.inputs.grid(a["task"], i, 1)) for i in rng.sample(range(self.inputs.many(a["task"])), PAIRS)]
            got = pairs, a["task"]
        else:
            two, settled, telling = sorted({a["task"], b["task"]} - {"drawn"}), self.settled(b, a), self.telling(b, a, rng) if tell else lambda x, y: True
            got = self.pairs(self.joined(b, a), inputs or rng.sample(two, len(two)), two, rng, lambda x, y: settled(x, y) and telling(x, y))
        return got and {"front": b, "back": a, "inputs of": got[1], "pairs": got[0]}


def read_demonstrations(folder: Path) -> list:
    """[(task, [(input, output)], does no output change size)], smallest demonstration first. The test pairs of the evaluation tasks are not read."""
    out = []
    for path in sorted(folder.glob("*.json")):
        shown = [tuple(tuple(map(tuple, p[side])) for side in ("input", "output")) for p in json.loads(path.read_text())["train"]]
        out.append((path.stem, sorted(shown, key=lambda p: len(p[0]) * len(p[0][0])), keeps_size(shown)))
    return out


# --- families --------------------------------------------------------------------------------------------------------------------------------------

SIDES = ("front", "back")


def by_part(cuts: list, side: str) -> dict:
    """kind -> name of the part -> the cuts that give it"""
    out: dict = {kind: {} for kind in KINDS}
    for c in cuts:
        out[c["kind"]].setdefault(c[side], []).append(c)
    return out


def reserved(b: dict, a: dict) -> bool:
    """Is this pairing kept for the test? Told by the classes of the two parts alone (alike), so that every process says the same, and a pairing kept back is not met in another colour or
    direction either."""
    return a is not b and zlib.crc32(f"{b['front class']} {a['back class']}".encode()) % 10 == 0


def drawn(parts: dict, rng: random.Random, kind: str | None = None, but: tuple = ()) -> dict | None:
    """A cut of a part, every part as likely as any other of that kind, or of any kind, that has a cut in a program not in `but`. parts: as by_part gives them."""
    from_ = [[c for c in cuts if c["task"] not in but] for k in (KINDS if kind is None else (kind,)) for _, cuts in sorted(parts[k].items())]
    from_ = [cuts for cuts in from_ if cuts]
    return rng.choice(rng.choice(from_)) if from_ else None


def sources(maker: Maker, one: dict, rng: random.Random, many: int = 2, tries: int = 24) -> list | None:
    """For the asked task `one`, front b and back a, `many` tasks with front b and as many with back a, whose other halves are parts of the library of different classes, none of b's or
    a's; None when they are not found. DRAWN of the first front sources show the value of b."""
    out, b, a = [], one["front"], one["back"]
    for part, side in ((b, "back"), (a, "front")):
        taken, here = {(a if side == "back" else b)[f"{side} class"]}, []
        for number in range(many):
            show = side == "back" and number == 0 and rng.random() < DRAWN
            for _ in range(tries):
                other = drawing(b["kind"]) if show else drawn(maker.library[side], rng, a["kind"], (a["task"], b["task"]))
                if other is None:
                    return None
                two = (part, other) if side == "back" else (other, part)
                if other[f"{side} class"] in taken or reserved(*two) and not show:
                    continue
                got = maker.new_task(*two, rng, rng.sample([b["task"], a["task"]], 2) if show and b["task"] != a["task"] else None)
                show = False                                                    # a value that cannot be drawn: a front source like the others
                if got is not None and all(maker.apart(met, got) for met in (one, *here)):
                    here.append(got)
                    taken.add(other[f"{side} class"])
                    break
            else:
                return None
        out += here
    return out


def family(maker: Maker, rng: random.Random, asked, many: int = 2, known=lambda task: False, tries: int = 400) -> list | None:
    """[asked, front sources, back sources], or None. asked: a function that draws one part and gives pairings (b, a) with it, one after the other, so that a part that joins with few
    others is practised as much as one that joins with many. known: of a test task, was it met under another name?"""
    for _ in range(tries):
        for b, a in asked(rng):
            one = maker.new_task(b, a, rng)
            shown = one and not known(one) and sources(maker, one, rng, many)
            if shown and not any(maker.of_evaluation(maker.rule(t), t["pairs"]) for t in (one, *shown) if t["front"] is not t["back"]):
                return [one, *shown]
    return None


def families_of(files: list) -> list:
    """[(notes, tasks)] of files of families, a task being its list of pairs."""
    out = []
    for file in files:
        with np.load(file) as z:
            cells, pairs, tasks, notes = z["cells"], z["pairs"].tolist(), z["tasks"].tolist(), json.loads(str(z["notes"]))
        grid = lambda at, rows, columns, cells=cells: tuple(map(tuple, cells[at: at + rows * columns].reshape(rows, columns).tolist()))  # noqa: E731
        for (first, many, _, role), note in zip(tasks, notes):
            if role == 0:
                out.append(([], []))
            out[-1][0].append(note)
            out[-1][1].append([(grid(*p[:3]), grid(*p[3:])) for p in pairs[first: first + many]])
    return out


def met_again(maker: Maker, notes: list, old: list | None, rng: random.Random, tries: int = 60) -> list | None:
    """The tasks of a family of the stream with new pairs, on inputs of the same program. One that has no second set of usable pairs keeps its old ones; without `old` the family is None."""
    by, out = {(c["task"], c["value"]): c for c in maker.cuts}, []
    for place, note in enumerate(notes):
        b, a = by[tuple(note["front"])], drawing(note["kind"]) if note["back"][0] == "drawn" else by[tuple(note["back"])]
        got = next((t for t in (maker.new_task(b, a, rng, [note["inputs of"]]) for _ in range(tries)) if t), None)
        if got is None:
            if old is None:
                return None
            maker.why["the old pairs again"] += 1
            got = {"front": b, "back": a, "inputs of": note["inputs of"], "pairs": old[place]}
        out.append(got)
    return out


def three_joined(maker: Maker, rng: random.Random, tries: int = 400) -> list | None:
    """One task of three programs: a front, the stretch between two values of a second program, a back. Training joins two at most."""
    for _ in range(tries):
        inner = drawn(maker.library["front"], rng)
        after = [c for c in maker.cuts if c["task"] == inner["task"] and 0 < c["front steps"] - inner["front steps"] <= SHORT]
        after = [c for c in after if inner["value"] in {n for _, line in maker.language.needed(inner["task"], c["value"]) for n in names_in(line)}]
        if not after:
            continue
        end = rng.choice(after)
        b, a = drawn(maker.library["front"], rng, inner["kind"], (inner["task"],)), drawn(maker.library["back"], rng, end["kind"], (inner["task"],))
        if b is None or a is None or a["task"] == b["task"]:
            continue
        middle = dict(inner, to=end["value"])
        parents = [a["task"], b["task"], inner["task"], maker.joined(b, inner), maker.joined(end, a)]    # with one of the three parts left out it must be another task
        got = maker.pairs(maker.joined(b, a, middle), rng.sample([a["task"], b["task"], inner["task"]], 3), parents, rng, maker.settled(b, a, middle))
        if got is not None and not maker.of_evaluation(maker.joined(b, a, middle), got[0]):
            return [{"front": b, "back": a, "middle": middle, "inputs of": got[1], "pairs": got[0]}]
    return None


# --- shards and arrays -----------------------------------------------------------------------------------------------------------------------------

MAKER = None


def start(folder: Path, source: Path, evaluation: Path | None) -> None:
    global MAKER
    signal.signal(signal.SIGPROF, ring)
    MAKER = Maker(folder, source, evaluation)


def name_of(cut: dict) -> list:
    return [cut["task"], cut["value"], *([cut["to"]] if "to" in cut else [])]


def ways(group: str) -> tuple:
    """The functions `asked` and `known` of family() for a group of the test; the stream's own by default."""
    cuts, library, hold = MAKER.cuts, MAKER.library, 12
    of_new = [c for c in cuts if MAKER.split[c["task"]] == "kept out"]
    classes = {c[f"{side} class"] for c in cuts if MAKER.split[c["task"]] == "known" for side in SIDES}
    fresh = {side: [c for c in of_new if c[f"{side} class"] not in classes and c[f"{side} steps"] <= ONE_STEP] for side in SIDES}
    turn: list = []                                                             # the kept-out programs one after the other, so that none fills the test

    def joined(rng):
        a, never_met = drawn(library["back"], rng), group in ("pairing never met", "many sources")
        fronts = [name for name, own in library["front"][a["kind"]].items() if reserved(own[0], a) == never_met]
        for name in rng.sample(sorted(fronts), min(hold, len(fronts))):
            own = [c for c in library["front"][a["kind"]][name] if c["task"] != a["task"]]
            if own:
                yield rng.choice(own), a

    def one_new(rng):
        side = group.split()[1]
        if not turn:
            turn.extend(sorted({c["task"] for c in fresh[side]}))
            rng.shuffle(turn)
        task = turn.pop()
        new = rng.choice([c for c in fresh[side] if c["task"] == task])
        for _ in range(hold):
            old = drawn(library["back" if side == "front" else "front"], rng, new["kind"])
            if old is not None:
                yield (new, old) if side == "front" else (old, new)

    def whole(rng):
        if not turn:
            turn.extend(sorted({c["task"] for c in of_new}))
            rng.shuffle(turn)
        task = turn.pop()
        a = rng.choice([c for c in of_new if c["task"] == task])
        yield a, a
    new = (one_new, lambda task: MAKER.met_as(task, new=True))
    return {"new front": new, "new back": new, "whole new task": (whole, lambda task: False), "pairing never met": (joined, MAKER.met_as),
            "many sources": (joined, MAKER.met_as)}.get(group, (joined, lambda task: False))


def evaluation_families(parts: dict, rng: random.Random) -> list:
    """For every evaluation task of the file one family: its own pairs, the test pairs last, and sources of the first front and back that have some.
    parts: task -> [[front's program, value, back's program, value], ..], all of which give its demonstrations and its test outputs."""
    by, out = {(c["task"], c["value"]): c for c in MAKER.cuts}, []
    for task, found in sorted(parts["tasks"].items()):
        for b_task, b_value, a_task, a_value in found:
            b, a = by.get((b_task, b_value)), by.get((a_task, a_value))
            if b is None or a is None or not "known" == MAKER.split[b_task] == MAKER.split[a_task]:
                continue
            own = json.loads((Path(parts["folder"]) / f"{task}.json").read_text())
            pairs = [tuple(tuple(map(tuple, p[side])) for side in ("input", "output")) for p in own["train"] + own["test"]]
            one = {"front": b, "back": a, "inputs of": task, "demonstrations": len(own["train"]), "pairs": pairs}
            shown = sources(MAKER, one, rng)
            if shown and not any(MAKER.of_evaluation(MAKER.rule(t), t["pairs"]) for t in shown):
                out.append([one, *shown])
                break
    return out


def shard(job: tuple) -> dict:
    """One file of families: the stream's families of one epoch, new or met before, or test families of one group."""
    path, group, families, seed, *more = job
    rng, t = random.Random(seed), time.time()
    MAKER.why.clear()
    all_of, (way, known) = evaluation_families(more[0], rng) if group == "evaluation" else [], ways(group)
    before = families_of(more[0]) if group in ("again", "met again") else []
    if group == "again":                                                        # the families of one earlier file, all of them and in their order
        all_of = [met_again(MAKER, notes, old, rng) for notes, old in before]
    while len(all_of) < families:
        if group == "met again":
            got = met_again(MAKER, before.pop(rng.randrange(len(before)))[0], None, rng)
        elif group == "three parts":
            got = three_joined(MAKER, rng)
        else:
            got = family(MAKER, rng, way, MANY if group == "many sources" else 2, known)
        if got is not None:
            all_of.append(got)
    cells, pairs, tasks, notes, at = [], [], [], [], 0
    for number, got in enumerate(all_of):
        for role, task in enumerate(got):
            tasks.append((len(pairs), len(task["pairs"]), number, role))
            for x, y in task["pairs"]:
                row = []
                for grid in (x, y):
                    flat = np.array(grid, dtype=np.uint8)
                    row += [at, *flat.shape]
                    cells.append(flat.ravel())
                    at += flat.size
                pairs.append(row)
            notes.append({"group": group, "family": number, "role": "asked" if role == 0 else "front source" if role <= len(got) // 2 else "back source", "kind": task["back"]["kind"],
                          "front": name_of(task["front"]), "back": name_of(task["back"]), "parts": [task["front"]["front"], task["back"]["back"]], "classes": [task["front"]["front class"], task["back"]["back class"]],
                          "lines": [task["front"]["front steps"], task["back"]["back steps"]], "inputs of": task["inputs of"],
                          **({"middle": name_of(task["middle"])} if "middle" in task else {}), **({"demonstrations": task["demonstrations"]} if "demonstrations" in task else {})})
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path.with_suffix(".tmp.npz"), cells=np.concatenate(cells) if cells else np.zeros(0, np.uint8), pairs=np.array(pairs, np.int64).reshape(-1, 6),
             tasks=np.array(tasks, np.int64).reshape(-1, 4), notes=np.array(json.dumps(notes)), why=np.array(json.dumps(MAKER.why)))
    path.with_suffix(".tmp.npz").rename(path)
    return {"file": path.name, "families": len(all_of), "seconds": round(time.time() - t, 1), **MAKER.why}


def written(jobs: list, args) -> None:
    jobs = [j for j in jobs if not j[0].exists()]
    total: collections.Counter = collections.Counter()
    with multiprocessing.Pool(args.procs, start, (args.out, args.re_arc, args.evaluation)) as pool:
        for i, row in enumerate(pool.imap_unordered(shard, jobs)):
            total.update({k: v for k, v in row.items() if k != "file"})
            if i % max(1, len(jobs) // 20) == 0 or i == len(jobs) - 1:
                print(json.dumps({"files": i + 1, "of": len(jobs), **total}), flush=True)


def packed(files: list, out: Path) -> dict:
    """The files of a folder as three arrays: cells; pairs (offset, rows, columns of the input and of the output); tasks (first pair, pairs, family, role, file)."""
    cells, pairs, tasks, notes, at, rows, families = [], [], [], [], 0, 0, 0
    for number, path in enumerate(files):
        with np.load(path) as z:
            c, p, t, n = z["cells"], z["pairs"].copy(), z["tasks"].copy(), json.loads(str(z["notes"]))
        p[:, [0, 3]] += at
        t[:, 0] += rows
        t[:, 2] += families
        for note in n:
            note.update(family=note["family"] + families, file=number)
        cells.append(c), pairs.append(p), notes.extend(n), tasks.append(np.concatenate((t, np.full((len(t), 1), number)), axis=1))
        at, rows, families = at + len(c), rows + len(p), int(t[:, 2].max()) + 1
    out.mkdir(parents=True, exist_ok=True)
    pairs, tasks = np.concatenate(pairs), np.concatenate(tasks)
    np.save(out / "cells.npy", np.concatenate(cells)), np.save(out / "pairs.npy", pairs), np.save(out / "tasks.npy", tasks)
    (out / "notes.json").write_text(json.dumps(notes))
    told = {"files": len(files), "families": families, "tasks": len(tasks), "pairs": len(pairs), "cells": at}
    if out.name.startswith("stream"):                                          # the loader counts on whole epochs of whole families
        told["families an epoch"] = families // len(files)
        assert families % len(files) == 0 and (tasks[:, 1] == PAIRS).all() and (tasks[:, 3] == np.arange(len(tasks)) % len(ROLES)).all()
        assert (tasks[:, 4] == tasks[:, 2] // told["families an epoch"]).all()
        practice = collections.Counter(part for note in notes for part in note["parts"])
        rules = collections.Counter(tuple(note["parts"]) for note in notes)     # how often a part comes, and how often a whole rule does
        (out / "practice.json").write_text(json.dumps(practice))
        told.update({"different rules": len(rules), "median tasks of a rule": int(np.median(list(rules.values()))), "different parts": len(practice),
                     "median tasks of a part": int(np.median(list(practice.values())))})
    (out / "about.json").write_text(json.dumps(told))
    return told


def make_assets(out: Path, base: Path, split: dict) -> None:
    """The training files of the two-stage setting for the two kinds of run. Neither holds a kept-out task. Beside the stream the other training tasks leave the regular
    questions too, as they do beside RE-ARC, because the stream brings their parts."""
    known, rearc = json.loads((base / "challenges.json").read_text()), json.loads((base / "rearc_challenges.json").read_text())
    out_of = {t for t, kind in split.items() if kind == "kept out"}
    assert set(split) == set(rearc) and out_of <= set(rearc)
    for name, left_out in (("assets_rearc", out_of), ("assets_stream", set(rearc))):
        folder = out / name
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "challenges.json").write_text(json.dumps({t: v for t, v in known.items() if t not in left_out}))
        for other in ("priv_challenges.json", "solutions.json"):
            (folder / other).write_bytes((base / other).read_bytes())
        print(name, json.dumps({"tasks before": len(known), "tasks": len(set(known) - left_out)}))
    (out / "assets_rearc/rearc_challenges.json").write_text(json.dumps({t: v for t, v in rearc.items() if t not in out_of}))
    if not (out / "assets_stream/rearc_challenges.json").exists():             # the launcher asks for the file, the loader does not read it
        (out / "assets_stream/rearc_challenges.json").symlink_to(out / "assets_rearc/rearc_challenges.json")


# --- steps -----------------------------------------------------------------------------------------------------------------------------------------

def values_on(language: Language, task: str, grid: tuple, seconds: float = 0.5) -> dict:
    """name -> value of every line of a program that runs on this grid; a line that fails, or needs one that failed, is left out, and so is what comes after the time."""
    names, compiled = dict(language.names, I=grid), language.made.setdefault(("lines", task), [
        (name, compile(ast.Expression(line), task, "eval")) for name, line in language.lines[task]])
    out: dict = {}

    def whole():
        for name, line in compiled:
            try:
                names[name] = out[name] = eval(line, names)
            except Late:
                raise
            except Exception:
                pass
    run(whole, seconds=seconds)
    return out


def signature(job: tuple) -> list:
    """The values of a program at its cuts on every probe grid, as digests."""
    task, names, probes = job
    held = [values_on(MAKER.language, task, MAKER.inputs.grid(*p)) for p in probes]
    return [(name, tuple(digest(h[name]) if name in h else None for h in held)) for name in names]


def cut_up(task: str) -> list:
    rng = random.Random(f"cut {task}")
    return cuts_of(MAKER.language, task, [MAKER.inputs.grid(task, i) for i in rng.sample(range(MAKER.inputs.many(task)), 6)])


def written_table(out: Path, table: dict) -> None:
    (out / "parts.json").write_text(json.dumps(table, separators=(",", ":")))
    cuts, split, library = table["cuts"], table["split"], table["library"]
    known = [i for i, c in enumerate(cuts) if split[c["task"]] == "known"]
    count = lambda side, at: len({cuts[i][side] for i in at})  # noqa: E731
    print(json.dumps({"programs": len({c["task"] for c in cuts}), "cuts": len(cuts), "split": collections.Counter(split.values()), "of known programs": {side: count(side, known) for side in SIDES},
                      f"of at most {SHORT} lines": {side: count(side, [i for i in known if cuts[i][f"{side} steps"] <= SHORT]) for side in SIDES},
                      "library": {side: count(side, library[side]) for side in SIDES}, "of so many programs": len({cuts[i]["task"] for side in SIDES for i in library[side]}),
                      "library by kind": {kind: [count(side, [i for i in library[side] if cuts[i]["kind"] == kind]) for side in SIDES] for kind in KINDS}}))


def make_parts(args) -> None:
    args.out.mkdir(parents=True, exist_ok=True)
    if not (args.out / "rearc_tasks.json").exists():
        write_inputs(args.out, args.pairs)
    if args.table:
        table = json.loads(args.table.read_text())
        missing = set(table["split"]) - set(json.loads((args.out / "rearc_tasks.json").read_text()))
        assert not missing, f"no pairs of {len(missing)} programs"
        return written_table(args.out, table)
    nothing = {"cuts": [], "split": {}, "library": {side: [] for side in SIDES}}
    (args.out / "parts.json").write_text(json.dumps(nothing))
    language = Language((args.re_arc / "dsl.py").read_text(), (args.re_arc / "verifiers.py").read_text())
    tasks = sorted(set(language.lines) & set(json.loads((args.out / "rearc_tasks.json").read_text())))
    split, rng = {t: "kept out" if t in KEPT_OUT else "known" for t in tasks}, random.Random("joined-split-v2")
    with multiprocessing.Pool(args.procs, start, (args.out, args.re_arc, None)) as pool:
        cuts = [c for part in pool.map(cut_up, tasks, chunksize=4) for c in part]
        inputs = Inputs(args.out)
        probes = [(t, random.Random(f"probe {t}").randrange(inputs.many(t))) for t in rng.sample(tasks, min(40, len(tasks)))]
        names = collections.defaultdict(list)
        for c in cuts:
            names[c["task"]].append(c["value"])
        jobs = [(t, n, probes + [(t, i) for i in range(3)]) for t, n in names.items()]
        signs = {(t, name): s for (t, _, _), part in zip(jobs, pool.map(signature, jobs, chunksize=2)) for name, s in part}
    fronts: dict = {}
    for c in cuts:
        sign, own = signs[c["task"], c["value"]][:40], signs[c["task"], c["value"]][40:]
        enough = sum(v is not None for v in sign) >= 12                         # a front that hardly runs on foreign grids is told apart by its own grids and name
        key = (c["kind"], sign) if enough else (c["task"], c["value"], own)
        c["front"] = fronts.setdefault(key, f"f{len(fronts)}")
        c["back"] = f"b{zlib.crc32((c['kind'] + chr(10) + language.text(c['task'], 'RETURN', (c['value'],))).encode()):08x}"
    for side, text in (("front", lambda c: language.text(c["task"], c["value"])), ("back", lambda c: language.text(c["task"], "RETURN", (c["value"],)))):
        for c, name in zip(cuts, alike(cuts, side, [text(c) for c in cuts])):
            c[f"{side} class"] = name
    known = [i for i, c in enumerate(cuts) if split[c["task"]] == "known"]
    short = {side: [i for i in known if cuts[i][f"{side} steps"] <= SHORT] for side in SIDES}
    (args.out / "parts.json").write_text(json.dumps({"cuts": cuts, "split": split, "library": short}))
    with multiprocessing.Pool(args.procs, start, (args.out, args.re_arc, None)) as pool:
        jobs = [(side, name) for side in SIDES for name in sorted({cuts[i][side] for i in short[side]})]
        joins = dict(zip(jobs, pool.map(joined_with, jobs, chunksize=4)))
    written_table(args.out, {"cuts": cuts, "split": split, "library": drawn_library(cuts, short, joins, rng), "probes": probes})


def joined_with(job: tuple) -> int:
    """With how many of JOINS[0] drawn parts does this one give a usable task?"""
    side, name = job
    rng, other = random.Random(f"joins {side} {name}"), SIDES[1 - SIDES.index(side)]
    cuts, good = next(by[name] for by in MAKER.library[side].values() if name in by), 0
    for _ in range(JOINS[0]):
        one = rng.choice(cuts)
        two = drawn(MAKER.library[other], rng, one["kind"], (one["task"],))
        good += two is not None and MAKER.new_task(*((one, two) if side == "front" else (two, one)), rng, tell=False) is not None
    return good


def drawn_library(cuts: list, short: dict, joins: dict, rng: random.Random) -> dict:
    """Of the parts that join well: every one that several programs have, and of those of a single program one a program and kind. Of the fronts of a kind no more than there are
    backs of it, those of several programs apart, so that the two sides are practised alike."""
    library: dict = {}
    for side in SIDES[::-1]:
        library[side] = []
        for kind, parts in by_part([cuts[i] for i in short[side]], side).items():
            parts = {name: own for name, own in parts.items() if joins[side, name] >= JOINS[1]}
            shared = {name for name, own in parts.items() if len({c["task"] for c in own}) > 1}
            single: dict = {}
            for name in sorted(set(parts) - shared):
                single.setdefault(parts[name][0]["task"], []).append(name)
            one = [rng.choice(names) for _, names in sorted(single.items())]
            if side == "front":
                backs = len({cuts[i]["back"] for i in library["back"] if cuts[i]["kind"] == kind})
                one = rng.sample(one, min(len(one), max(0, backs - len(shared))))
            library[side] += [i for i in short[side] if cuts[i]["kind"] == kind and cuts[i][side] in shared | set(one)]
    return {side: sorted(at) for side, at in library.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=("parts", "make", "again", "test", "pack", "assets"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--re-arc", type=Path, default=RE_ARC)
    parser.add_argument("--assets", type=Path, default=ASSETS)
    parser.add_argument("--pairs", type=Path, help="the pairs of the training tasks; the assets' rearc_challenges.json unless named")
    parser.add_argument("--evaluation", type=Path, default=EVALUATION)
    parser.add_argument("--table", type=Path, help="parts.json of an earlier `parts`: the same parts and the same library again")
    parser.add_argument("--procs", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--families", type=int, default=FAMILIES, help="families an epoch")
    parser.add_argument("--share", type=float, default=1.0, help="of the test families")
    parser.add_argument("--evaluation-parts", type=Path, help="evaluation task -> fronts and backs that solve it exactly")
    parser.add_argument("--seed", default="joined-v2")
    args = parser.parse_args()
    args.pairs = args.pairs or args.assets / "rearc_challenges.json"
    if args.step == "parts":
        make_parts(args)
    elif args.step == "make":
        written([(args.out / "stream" / f"{e:04d}.npz", "stream", args.families, f"{args.seed} stream {e}") for e in range(args.epochs)], args)
    elif args.step == "again":
        first = args.out / "stream/0000.npz"
        assert first.exists(), "the first file of the stream comes first: joined_tasks.py make"
        (args.out / "stream_again").mkdir(exist_ok=True)
        if not (args.out / "stream_again/0000.npz").exists():
            (args.out / "stream_again/0000.npz").symlink_to(first.resolve())
        written([(args.out / "stream_again" / f"{e:04d}.npz", "again", 0, f"{args.seed} again {e}", [first]) for e in range(1, args.epochs)], args)
    elif args.step == "assets":
        make_assets(args.out, args.assets, json.loads((args.out / "parts.json").read_text())["split"])
    elif args.step == "test":
        jobs = []
        for group, many in GROUPS.items():
            stem = args.out / "test" / group.replace(" ", "_")
            if group == "evaluation":
                if args.evaluation_parts is not None:
                    parts = {"folder": str(args.evaluation), "tasks": json.loads(args.evaluation_parts.read_text())}
                    jobs.append((Path(f"{stem}_00.npz"), group, 0, f"{args.seed} {group}", parts))
                continue
            files, more = 20, [[args.out / "stream/0000.npz"]] if group == "met again" else []
            jobs += [(Path(f"{stem}_{i:02d}.npz"), group, max(1, round(many * args.share / files)), f"{args.seed} {group} {i}", *more) for i in range(files)]
        written(jobs, args)
    else:
        for folder in ("stream", "stream_again", "test"):
            files = sorted((args.out / folder).glob("*[0-9].npz"))
            if files:
                print(folder, json.dumps(packed(files, args.out / f"{folder}_packed")))


if __name__ == "__main__":
    main()
