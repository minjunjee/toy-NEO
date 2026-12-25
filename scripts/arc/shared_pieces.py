#!/usr/bin/env python3
"""How many new ARC tasks can be written with pieces of known ones alone, and what does it take: more known tasks, smaller pieces, or more values handed from step to step?

The solutions a person wrote for the 400 ARC-AGI-1 TRAINING tasks are lines of code, each a function of the picture and of earlier lines. A solution is written here as a list of steps. A step is a PIECE of the
solution: at most LINES lines that take the picture and values found by earlier steps and give one value, for example "the objects that do not touch the border" or "fill these cells". Between the steps at most KEPT
values are kept beside the picture.

    halves    a solution is cut once, at one value: two pieces of any length. This is the choose-then-act form of docs/reports/2026-12-25-parts-of-rules/PLAN.md
    small     pieces of at most LINES lines, as many as it takes

A new task can be written with known pieces when some list gives its answer in which every piece also stands in the solution of a known task. Pieces that differ in a colour, a number or a direction alone are one
piece (joined_tasks.but_for_view). A function that a solution builds on the way (compose, fork) is no value: it stays inside a piece. One solution a task and pieces compared by their text: a lower bound, since another
way to write the same thing counts as different.

    general   RE-ARC's verifiers.py: right on every generated picture of the task
    short     arc-dsl's solvers.py: right on the task's own pictures

Only the training tasks' solutions are read. Nothing of an evaluation task is.

    python scripts/arc/shared_pieces.py --re-arc <dir> --arc-dsl <dir> --data <ARC-AGI/data/training> --out docs/reports/neo-on-arc/shared-pieces.json
    python scripts/arc/shared_pieces.py --re-arc <dir> --arc-dsl <dir> --data <ARC-AGI/data/training> --list docs/reports/neo-on-arc/shared-pieces-list.json

--list writes the pieces that can be practised one by one: functions (picture, at most ONE earlier value) -> value, where both values are cells, objects or a grid, so that they can be drawn beside the picture.

    choice                  picture -> cells or objects                         act     picture, cells or objects -> grid
    choice from a choice    picture, cells or objects -> cells or objects       step    picture -> grid. A choice or a step may start from an earlier grid instead of the picture alone ("takes": "grid")

    counted         a task counts for a piece when the piece does something on every picture of the task: what it gives can be drawn, is not empty, not the whole picture and not simply the value it took
    listed          pieces that count in two or more tasks, twins as one. Twins are tasks whose whole solutions, general or short, are the same but for colours, numbers and directions, or whose general solutions each give
                    every pair of the other (mdl_edit_list.SAME_RULE). Twins that are written in another way are not seen
    server's form   the questions of docs/reports/2026-12-25-parts-of-rules/plan/parts_practice.py show the chosen cells in the colours they have in the picture, and an act reads the cells or objects back from that. A piece
                    works so in a task when what it takes and gives there can be shown so and it gives the same from the drawing. The others, such as "paint the moved object on the picture", need a second grid that may
                    hold any colour at any place
    elsewhere       share of ELSEWHERE pictures, each of another training task that does not have the piece, on which it gives something of the same kind, a grid with more than one colour. The value it takes is made there
                    by a listed piece that needs the picture alone and works in the server's form in two tasks; a picture on which none gives one counts as no
    reach           training tasks whose solution can be written with the list that the OTHER 399 tasks make, one value kept. By joining: those that have no twin and are not one listed piece as a whole
    joined rules    of lists/joined_rules.json.gz: are front and back both listed, as they are or as lists of listed pieces, one value kept?

An entry holds {task: [value, takes, does it work in the server's form there]}; language(book, ..).part(task, value, tuple(takes))(picture, *values) runs it, the book being general or short.
"""
from __future__ import annotations

import argparse
import ast
import collections
import gzip
import itertools
import json
import multiprocessing
import random
import signal
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import joined_tasks as J                                                       # noqa: E402
import mdl_edit_list                                                           # noqa: E402

DRAWN = {"cells", "object", "objects", "grid", "place", "number"}              # what joined_tasks.picture can draw; a colour is a number here
KNOWN = (25, 50, 100, 200, 300, 399)
KEPT = (1, 2, 3, None)                                                         # None: every value found so far
FORM = {"cells", "object", "objects", "grid"}                                  # what a question can show as a second grid
ELSEWHERE = 60
STATES = 200_000                                                               # sets of kept values looked at for a task; more counts as not writable, and is reported


def language(which: str, re_arc: Path, arc_dsl: Path) -> J.Language:
    if which == "general":
        return J.Language((re_arc / "dsl.py").read_text(), (re_arc / "verifiers.py").read_text())
    functions = (arc_dsl / "constants.py").read_text() + "\n" + (arc_dsl / "dsl.py").read_text().replace("from arc_types import *", (arc_dsl / "arc_types.py").read_text())
    return J.Language(functions, (arc_dsl / "solvers.py").read_text().replace("def solve_", "def verify_"))


def values_on(lang: J.Language, task: str, grid: tuple) -> dict | None:
    """What every line of a solution holds on a picture; None when it fails there."""
    names = dict(lang.names, I=grid)

    def whole():
        for name, line in lang.lines[task]:
            names[name] = eval(compile(ast.Expression(line), task, "eval"), names)
        return True
    return names if J.run(whole, seconds=4.0) else None


def kinds_of(lang: J.Language, task: str, pairs: list) -> tuple[dict, bool]:
    """What every line of a solution holds on the task's own pictures, and whether the solution gives their answers."""
    seen, right = collections.defaultdict(set), True
    for pair in pairs:
        names = values_on(lang, task, tuple(map(tuple, pair["input"])))
        if names is None:
            right = False
            continue
        right &= names["RETURN"] == tuple(map(tuple, pair["output"]))
        for name, _ in lang.lines[task]:
            v = names[name]
            seen[name].add(J.kind_of(v) or ("function" if callable(v) else "nothing" if v == frozenset() else "other"))
    return {n: "function" if "function" in k else next(iter(k - {"nothing"}), "nothing") if len(k - {"nothing"}) <= 1 else "other" for n, k in seen.items()}, right


def pieces_of(lang: J.Language, task: str, kind: dict, most: int, kept_kinds: set | None) -> tuple[dict, str]:
    """{(value a piece gives, values it takes): name of the piece} and the name of the answer. `kept_kinds`: only values of these kinds may be handed on."""
    line, order = dict(lang.lines[task]), {n: i for i, (n, _) in enumerate(lang.lines[task])}
    last = line["RETURN"].id if isinstance(line["RETURN"], ast.Name) else "RETURN"

    def inside_only(n: str) -> bool:
        return kind.get(n) == "function" or kept_kinds is not None and kind.get(n) not in kept_kinds
    made: dict = {}
    for w in {n for n, _ in lang.needed(task, "RETURN")}:
        if w != last and (w == "RETURN" or inside_only(w)):
            continue
        todo = [frozenset([w])]
        seen = set(todo)
        while todo:
            inside = todo.pop()
            takes = {n for x in inside for n in J.names_in(line[x]) if n in line and n not in inside}
            must = sorted(n for n in takes if inside_only(n))
            if not must:
                made[w, frozenset(takes)] = inside
            if len(inside) < most:
                for more in (inside | {n} for n in (must[:1] or takes)):
                    if more not in seen:
                        seen.add(more)
                        todo.append(more)
    named = {}
    for (w, takes), inside in made.items():
        rows, first = sorted(inside, key=order.get), []
        for x in rows:
            first += [n.id for n in ast.walk(line[x]) if isinstance(n, ast.Name) and n.id in takes]
        first = list(dict.fromkeys(first))                                      # the values it takes, in the order in which it uses them
        new, text = {n: f"v{i}" for i, n in enumerate([*first, *rows])}, []
        for x in rows:
            tree = ast.parse(ast.unparse(line[x]), mode="eval")
            for n in ast.walk(tree):
                if isinstance(n, ast.Name) and n.id in new:
                    n.id = new[n.id]
            text.append(f"{new[x]} = {ast.unparse(tree)}")
        named[w, takes] = " ".join(kind.get(n, "?") for n in first) + " | " + J.but_for_view(" ; ".join(text))
    return named, last


def halves_of(lang: J.Language, task: str, kind: dict, kept_kinds: set) -> tuple[dict, str]:
    """The same for a solution that is cut once at most: the whole of it, or everything up to one value and everything after it."""
    lines = dict(lang.lines[task])
    last = lines["RETURN"].id if isinstance(lines["RETURN"], ast.Name) else "RETURN"
    named = {(last, frozenset()): " | " + J.but_for_view(lang.text(task, last).replace("\n", " ; "))}
    for w in {n for n, _ in lang.needed(task, last)} - {last}:
        if kind.get(w) in kept_kinds and any(w in J.names_in(x) for _, x in lang.needed(task, last, (w,))):
            named[w, frozenset()] = " | " + J.but_for_view(lang.text(task, w).replace("\n", " ; "))
            named[last, frozenset([w])] = kind[w] + " | " + J.but_for_view(lang.text(task, last, (w,)).replace("\n", " ; "))
    return named, last


def writable(pieces: dict, last: str, known, kept: int | None, start: frozenset = frozenset()) -> bool | None:
    """Is there a list of known pieces that gives the answer when at most `kept` values are kept? None: too many sets of kept values to tell. start: the values held at the beginning."""
    good = collections.defaultdict(list)
    for (w, takes), name in pieces.items():
        if name in known and (kept is None or len(takes) <= kept):
            good[w].append(takes)
    if last not in good:
        return False
    if kept is None:
        have, more = set(start), True
        while more:
            new = {w for w, options in good.items() if w not in have and any(takes <= have for takes in options)}
            have |= new
            more = bool(new)
        return last in have
    seen, todo = {start}, [start]
    while todo:
        held = todo.pop()
        for w, options in good.items():
            if w in held or not any(takes <= held for takes in options):
                continue
            if w == last:
                return True
            full = held | {w}
            for s in ([full] if len(full) <= kept else [full - {x} for x in held]):
                if s not in seen:
                    seen.add(s)
                    todo.append(s)
        if len(seen) > STATES:
            return None
    return False


def library(made: dict, users: dict) -> tuple[list, dict]:
    """A small set of shared pieces with which every task that can be written with shared pieces is written, every value kept: again and again the task that needs the fewest new ones. [pieces, tasks written so far]
    and the pieces of each task's list."""
    have, order, lists = set(), [], {}
    rows = {t: sorted(((w, takes, n) for (w, takes), n in P.items() if len(users[n]) > 1), key=lambda r: (r[2], r[0], sorted(r[1]))) for t, (P, _) in made.items()}
    left = {t for t, (P, last) in made.items() if writable(P, last, {n for n in P.values() if len(users[n]) > 1}, None)}

    def cheapest(t):
        last, cost, how, again = made[t][1], {}, {}, True
        while again:
            again = False
            for w, takes, n in rows[t]:
                if all(x in cost for x in takes):
                    c = (0 if n in have else 1000) + sum(cost[x] for x in takes) + 1    # few new pieces, then few steps
                    if w not in cost or c < cost[w]:
                        cost[w], how[w], again = c, (takes, n), True
        todo, done = [last], {}
        while todo:
            w = todo.pop()
            if w not in done:
                done[w] = how[w][1]
                todo += sorted(how[w][0])
        return len(set(done.values()) - have), list(done.values())
    while left:
        t, (_, used) = min(((t, cheapest(t)) for t in sorted(left)), key=lambda x: x[1][0])
        have |= set(used)
        lists[t] = used
        left -= {t}
        order.append((len(have), len(lists)))
    return order, lists


def curve(job: tuple) -> tuple:
    which, most, kept, many, rounds = job
    made = MADE[which, most]
    tasks = sorted(made)
    of = {t: set(P.values()) for t, (P, _) in made.items()}
    rng, right, asked, unsure = random.Random(f"known tasks {many}"), 0, 0, 0
    if many >= len(tasks) - 1:                                                  # every task in turn, all the others known
        count = collections.Counter(n for names in of.values() for n in names)
        draws = [([t], {n for n in of[t] if count[n] > 1}) for t in tasks]
    else:
        draws = []
        for _ in range(rounds):
            known = rng.sample(tasks, many)
            draws.append((rng.sample(sorted(set(tasks) - set(known)), 100), set().union(*(of[t] for t in known))))
    for new, known in draws:
        for t in new:
            w = writable(*made[t], known, kept)
            right, asked, unsure = right + (w is True), asked + 1, unsure + (w is None)
    return job, 100 * right / asked, unsure


MADE: dict = {}


# --- the pieces that can be practised one by one ----------------------------------------------------------------------------------------------------

def drawn(grid: tuple, value):
    """A value as the second grid of a question: a grid as it is; else {place: colour}, cells in the colours of the picture and objects in their own, without what lies off the picture. None: it cannot be drawn."""
    if J.legal(value):
        return value
    on = {}
    for thing in value if isinstance(value, frozenset) else (None,):
        for cell in thing if isinstance(thing, frozenset) else (thing,):
            colour, at = cell if isinstance(cell, tuple) and len(cell) == 2 and isinstance(cell[1], tuple) else (None, cell)
            if J.kind_of(at) != "place" or isinstance(colour, tuple):
                return None
            if 0 <= at[0] < len(grid) and 0 <= at[1] < len(grid[0]):
                on[at] = grid[at[0]][at[1]] if colour is None else colour
    return on


def something(grid: tuple, given, value) -> bool:
    """Can the value that a piece takes and the one it gives be drawn, and does the second say anything: is it neither empty, nor the whole picture, nor the first? given: None when it takes none."""
    on = given if J.legal(given) else grid                                      # a choice made on an earlier grid is drawn on that grid
    took, got, whole = drawn(on, given), drawn(on, value), [{(r, c): v for r, row in enumerate(g) for c, v in enumerate(row)} for g in (grid, on)]
    return bool(got) and got not in (grid, on, *whole) and (given is None or bool(took) and got != took)


def read_back(kind: str, value):
    """Cells, an object or objects from their drawing, as the server's across.value reads them: an object is what has one colour and touches by a side or a corner. A grid stays as it is."""
    if kind != "objects" or not isinstance(value, dict):
        return value if not isinstance(value, dict) else frozenset(value) if kind == "cells" else frozenset((colour, at) for at, colour in value.items())
    left, out = dict(value), []
    while left:
        todo, thing = [left.popitem()], set()
        while todo:
            (r, c), colour = todo.pop()
            thing.add((colour, (r, c)))
            todo += [(at, left.pop(at)) for at in itertools.product((r - 1, r, r + 1), (c - 1, c, c + 1)) if left.get(at) == colour]
        out.append(frozenset(thing))
    return frozenset(out)


def in_form(lang: J.Language, task: str, pairs: list, most: int) -> dict:
    """The pieces of a solution that a question can ask, {(value, takes): name}, the name of the answer, the kinds of the values, the pieces that do something on every picture of the task, and those of them that work in
    the server's form."""
    kind, held = kinds_of(lang, task, pairs)[0], [h for h in (values_on(lang, task, tuple(map(tuple, p["input"]))) for p in pairs) if h]
    made, last = pieces_of(lang, task, kind, most, DRAWN)
    kind, order = {**kind, last: "grid"}, {n: i for i, (n, _) in enumerate(lang.lines[task])}

    def asked(w, takes):
        looks = takes or any("I" in J.names_in(line) for _, line in lang.needed(task, w))    # a blank sheet of a fixed size looks at nothing
        return len(takes) < 2 and looks and {kind[w], *(kind[x] for x in takes)} <= FORM
    made = {k: made[k] for k in sorted(made, key=lambda k: (order[k[0]], sorted(k[1]))) if asked(*k)}

    def of_the_server(w, takes, h):
        given = [h[x] for x in takes]
        on = given[0] if given and J.legal(given[0]) else h["I"]
        shown = [drawn(on, v) for v in (*given, h[w])]
        if not all(isinstance(v, tuple) or all(on[r][c] == colour for (r, c), colour in v.items()) for v in shown):
            return False
        return drawn(on, J.run(lang.part(task, w, tuple(takes)), h["I"], *(read_back(kind[x], v) for x, v in zip(takes, shown)), seconds=1.0)) == shown[-1]
    does = [k for k in made if held and all(something(h["I"], next((h[x] for x in k[1]), None), h[k[0]]) for h in held)]
    return {"pieces": made, "last": last, "kind": kind, "does": does, "server": {k for k in does if all(of_the_server(*k, h) for h in held)}}


def twins_of(books: dict) -> dict:
    """task -> the first task of its group of twins, itself when it has none"""
    same = collections.defaultdict(set)
    for which, (lang, _) in books.items():
        for t in lang.lines:
            same[which, J.but_for_view(lang.text(t, "RETURN"))].add(t)
    solves, first = {t: others for t, *others in map(str.split, mdl_edit_list.SAME_RULE.split(","))}, {t: t for t in lang.lines}
    groups = [*same.values(), *({t, o} for t, others in solves.items() for o in others if t in solves.get(o, ()) and {t, o} <= set(first))]
    while True:
        before = dict(first)
        for group in groups:
            first.update(dict.fromkeys(group, min(first[t] for t in group)))
        if first == before:
            return first


def elsewhere(job: tuple) -> float:
    """The share of ELSEWHERE pictures of other training tasks on which a listed piece gives something."""
    which, name = job
    lang, made, pieces, grids = LISTED[which]
    rng, takes, good = random.Random(f"elsewhere {name}"), pieces[name]["takes"], 0
    first = sorted(n for n, p in pieces.items() if p["of these in the server's form"] > 1 and (p["takes"], p["gives"]) == ("", takes))

    def on(n, grid, *given):
        task = rng.choice(sorted(pieces[n]["tasks"]))
        w, x, _ = pieces[n]["tasks"][task]
        value = J.run(lang.part(task, w, tuple(x)), grid, *given, seconds=1.0)
        fine = something(grid, *(given or (None,)), value) and J.kind_of(value) == pieces[n]["gives"] and (not J.legal(value) or len(set().union(*value)) > 1)
        return value if fine else None
    for t in rng.sample([t for t in sorted(made) if name not in made[t]["pieces"].values()], ELSEWHERE):
        grid = rng.choice(grids[t])
        given = [next((v for v in (on(n, grid) for n in rng.sample(first, len(first))) if v is not None), None)] if takes else []
        good += None not in given and on(name, grid, *(read_back(takes, drawn(grid, v)) for v in given)) is not None
    return round(good / ELSEWHERE, 2)


def halves_listed(lang: J.Language, made: dict, known, rule: dict) -> str:
    """Are the front and the back of a joined rule in the list?"""
    b, v, a, x = (rule[k] for k in ("front of", "front ends at", "back of", "back starts from"))
    front, back, last = made[b]["pieces"], made[a]["pieces"], made[a]["last"]
    if front.get((v, frozenset())) in known and back.get((last, frozenset([x]))) in known:
        return "both as they are"
    back = {k: n for k, n in back.items() if x not in {line for line, _ in lang.needed(a, k[0], tuple(k[1]))}}    # not those that make the handed value themselves
    return "both as lists" if writable(front, v, known, 1) and writable(back, last, known, 1, frozenset([x])) else "not both"


LISTED: dict = {}


def write_list(a) -> None:
    pairs = {f.stem: (lambda d: d["train"] + d["test"])(json.loads(f.read_text())) for f in sorted(a.data.glob("*.json"))}
    books = {which: (lang := language(which, a.re_arc, a.arc_dsl), {t: in_form(lang, t, pairs[t], a.lines[0]) for t in sorted(lang.lines)}) for which in ("general", "short")}
    twin, grids = twins_of(books), {t: [tuple(map(tuple, p["input"])) for p in v] for t, v in pairs.items()}
    out: dict = {"what": "Written by scripts/arc/shared_pieces.py --list; its docstring says what the words mean", "twins": [g for f in sorted(set(twin.values())) if len(g := [t for t in twin if twin[t] == f]) > 1]}
    alone = {t for t in twin if list(twin.values()).count(twin[t]) == 1}
    for which, (lang, made) in books.items():
        users, ready = collections.defaultdict(dict), collections.defaultdict(dict)    # piece -> task -> where it stands there; ready: where it works in the server's form
        for t, m in made.items():
            for k in m["does"]:
                users[m["pieces"][k]].setdefault(t, k)
                if k in m["server"]:
                    ready[m["pieces"][k]].setdefault(t, k)
        many = lambda n, but=None, users=users: len({twin[t] for t in users.get(n, ()) if t != but})  # noqa: E731
        pieces = {}
        for n in (n for n in users if many(n) > 1):
            where = {**users[n], **ready.get(n, {})}
            t, (w, takes) = next(iter(where.items()))
            takes_, gives = next((made[t]["kind"][x] for x in takes), ""), made[t]["kind"][w]
            kind = ("act" if takes_ not in ("", "grid") else "step") if gives == "grid" else "choice from a choice" if takes_ not in ("", "grid") else "choice"
            pieces[n] = {"kind": kind, "takes": takes_, "gives": gives, "lines": n.count(" ; ") + 1, "tasks, twins once": many(n), "of these in the server's form": many(n, users=ready),
                         "text": lang.text(t, w, tuple(takes)), "but for colours, numbers and directions": n, "tasks": {t: [w, sorted(takes), t in ready.get(n, ())] for t, (w, takes) in where.items()}}
        LISTED[which], names = (lang, made, pieces, grids), sorted(pieces, key=lambda n: (pieces[n]["kind"], -many(n), n))
        with multiprocessing.get_context("fork").Pool(a.procs) as pool:
            share = pool.map(elsewhere, [(which, n) for n in names], chunksize=4)
        count = collections.defaultdict(collections.Counter)
        for n in names:
            count[pieces[n]["kind"]][next(s for s, most in (("2", 2), ("3", 3), ("4", 4), ("5 to 9", 9), ("10 or more", 400)) if many(n) <= most)] += 1
        reach = {}
        for least, having in itertools.product((2, 3, 4), (users, ready)):
            wrote, joined = [], []
            for t, m in made.items():
                P = {k: n for k, n in m["pieces"].items() if (having is users or k in m["server"]) and many(n, t, having) >= least}
                if writable(P, m["last"], set(P.values()), 1):
                    wrote.append(t)
                    if t in alone and (m["last"], frozenset()) not in P:
                        joined.append(t)
            reach[f"pieces that {least} or more other tasks have" + (", in the server's form" if having is ready else "")] = {"written": len(wrote), "of these by joining": len(joined), "tasks by joining": joined}
        counts = out[f"{which}: counts"] = {"pieces": len(pieces), "in the server's form": sum(p["of these in the server's form"] > 1 for p in pieces.values()), "by kind and number of tasks": count, "reach": reach}
        if which == "general":                                                  # the joined rules are cut from these solutions
            told = collections.defaultdict(list)
            for r in json.loads(gzip.decompress((Path(__file__).resolve().parent / "lists" / "joined_rules.json.gz").read_bytes())):
                told[halves_listed(lang, made, pieces, r)].append(r["task"])
            counts["joined rules by whether both halves are listed"] = told
        out[which] = [{"id": f"{which} {i}", "elsewhere": s, **pieces[n]} for i, (n, s) in enumerate(zip(names, share), 1)]
        print(which, json.dumps(counts))
    lines = lambda v: "[\n" + ",\n".join(map(json.dumps, v)) + "\n]" if isinstance(v, list) else json.dumps(v)  # noqa: E731
    a.list.write_text("{\n" + ",\n".join(f"{json.dumps(k)}: {lines(v)}" for k, v in out.items()) + "\n}\n")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("--re-arc", "--arc-dsl", "--data"):
        p.add_argument(name, type=Path, required=True)
    p.add_argument("--out", type=Path, help="write the shares of new tasks that can be written")
    p.add_argument("--list", type=Path, help="write the pieces that can be practised one by one")
    p.add_argument("--lines", type=int, nargs="*", default=[5], help="lines at most of a piece; the first is the one of the figure")
    p.add_argument("--rounds", type=int, default=20)
    p.add_argument("--procs", type=int, default=4)
    a = p.parse_args()
    if not (a.out or a.list):
        p.error("nothing to write: give --out, --list or both")
    signal.signal(signal.SIGPROF, J.ring)
    if a.list:
        write_list(a)
    if not a.out:
        return
    out: dict = {"known tasks": list(KNOWN), "values kept": ["one", "two", "three", "all"]}
    for which in ("general", "short"):
        lang = language(which, a.re_arc, a.arc_dsl)
        tasks = sorted(lang.lines)
        held = {t: kinds_of(lang, t, (lambda d: d["train"] + d["test"])(json.loads((a.data / f"{t}.json").read_text()))) for t in tasks}
        lengths = sorted(len(lang.needed(t, "RETURN")) - 1 for t in tasks)
        part = out[which] = {"tasks": len(tasks), "right on all pictures of the task": sum(r for _, r in held.values()), "median lines": lengths[len(lengths) // 2]}
        for most in a.lines:
            MADE[which, most] = {t: pieces_of(lang, t, held[t][0], most, DRAWN) for t in tasks}
        MADE[which, 0] = {t: halves_of(lang, t, held[t][0], DRAWN) for t in tasks}
        with multiprocessing.get_context("fork").Pool(a.procs) as pool:
            for (_, most, kept, many, _), share, unsure in pool.imap(curve, [(which, m, k, n, a.rounds) for m, k in [(0, 1), *((m, k) for m in a.lines for k in KEPT)] for n in KNOWN]):
                part.setdefault(f"pieces of at most {most} lines" if most else "halves", {}).setdefault("all" if kept is None else str(kept), {})[str(many)] = round(share, 1)
                if unsure:
                    print(which, most, kept, many, "could not tell for", unsure)
        whole = {t: P[last, frozenset()] for t, (P, last) in MADE[which, 0].items()}
        many = collections.Counter(whole.values())
        twins = {t for t, name in whole.items() if many[name] > 1}              # the same rule as another task, but for a colour, a number or a direction: nothing has to be joined
        part["the whole solution stands in another task"] = len(twins)
        part["written by joining, all other tasks known"] = {
            name: sum(t not in twins and bool(writable(P, last, {n for n in P.values() if count[n] > 1}, kept)) for t, (P, last) in m.items())
            for name, m, kept in (("halves", MADE[which, 0], 1), *((f"small, {k or 'all'} kept", MADE[which, a.lines[0]], k) for k in KEPT))
            for count in [collections.Counter(n for P, _ in m.values() for n in set(P.values()))]}
        made = MADE[which, a.lines[0]]
        users = collections.defaultdict(set)
        for t, (P, _) in made.items():
            for n in P.values():
                users[n].add(t)
        order, lists = library(made, users)
        steps = sorted(len(x) for x in lists.values())
        part["written with shared pieces, every value kept"] = {"tasks": len(lists), "different pieces in all": order[-1][0], "steps, median": steps[len(steps) // 2], "steps, nine in ten at most": steps[int(0.9 * len(steps))],
                                                                "in one step": sum(s == 1 for s in steps), "tasks by the number of pieces": {str(n): max(t for k, t in order if k <= n) for n in (25, 50, 100, 200) if order[0][0] <= n}}
        use = collections.Counter(n for x in lists.values() for n in sorted(set(x)))
        part["pieces used by most of these tasks"] = [[n, c] for n, c in use.most_common(40)]
        for name in ("halves", *(f"pieces of at most {most} lines" for most in a.lines)):
            for k, row in sorted(part[name].items()):
                print(f"{which:8s} {name}, {k:>3s} kept | % of new tasks written with pieces of {KNOWN} known tasks:", [row[str(n)] for n in KNOWN])
        print(which, json.dumps({k: v for k, v in part.items() if not k.startswith("pieces")}))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
