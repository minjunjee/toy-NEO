#!/usr/bin/env python3
"""What do the programs of a trained NEO on ARC say? (docs/reports/2026-12-23-neo-on-arc-design.md, section 4, second and fourth measure)

  read      runs the programmer alone over the demonstration pairs of every task, as they are and in other views (orientations and colours),
            and keeps what it passes on: codes, and the vectors the codes were chosen by. A run without a codebook has vectors only.
  compare   needs no GPU. A task's program is the code most of its pairs give at every step, the smallest number winning a tie. Two tasks
            are close when their programs hold the same code at --shared steps or more, one of them in the view that fits best. ARC-AGI-1
            training tasks have programs a person wrote (RE-ARC's verifiers.py); two tasks are as alike as the sets of functions of those
            programs overlap (shared functions over all functions of both). The written programs measure and never train. Reported:

              times          likeness of the close task pairs over that of any two tasks
              dealt anew     the same after the tasks' programs were dealt out anew (--deals times)
              without book   the same for codes put afterwards, by k-means, on the vectors of runs that never had a codebook, for several
                             numbers of codes and --seeds seeds, and read off at as many close pairs as the run itself has. A codebook
                             that means something has to beat this.

            and the same with codes nearer to each other than --copies in cosine taken as one, besides how many codes are used, how evenly,
            by how many steps, and how often the pairs of one task agree.

  steps     needs no GPU. Whether the steps of a program say different things or repeat one name: how much of the later vectors and codes the
            first one tells on tasks left out of the fit, how many bits a program holds step by step, and whether later codes shared under
            another first code still mean likeness.

  ranked    needs no GPU. The same question as `compare` for programs of any number of codes, one code included: task pairs are ranked by
            the bits of the codes they share (the rarer a code, the more bits), and the first 500 and 1,000 are measured, with an interval
            from drawing the tasks again and the paired difference between two runs. Also for code 1 alone and for codes 2.. shared
            under another code 1. Runs without a codebook get k-means codes, as many as --entries.

  parts     needs no GPU. What the programs depend on: which task it is, which pair of the task, its colouring, its orientation. A program that is a
            name of the task depends on the task alone; one that says what to do with these grids has to change with their colours.

Several codes an iteration (MDLARC_NEO_PROGRAM_CODES=n). A reading then holds n codes for every iteration, iteration 1 slot 1, iteration 1 slot 2, .., and says so
(`slots`; a reading without it has one code an iteration). Every code is one place, and figures by step are by place, in that order. "Code 1" is the n codes of
iteration 1: "code 1 alone" ranks by them, "under another code 1" means that none of the n is shared, and codes are guessed from the same slot of the iteration
before and of iteration 1, and besides from slot 1 of the same iteration. A code that two slots use at different iterations is two vectors for the executor, so
"codes used at two steps or more" rises with the slots by itself; the pairs of a slot and a code "at two steps or more" leave such a code out. --slot k looks at
the codes of slot k alone, as a program of one code an iteration. For a run with one code an iteration nothing is different.

    MDLARC_NEO_... of the run <venv>/bin/python scripts/arc/mdl_programs.py read --code <copy>/src --checkpoint <run>.pt --out <big disk>/x.npz
    python scripts/arc/mdl_programs.py compare --run x.npz --without y.npz z.npz --out docs/reports/x.json
"""
from __future__ import annotations

import argparse
import ast
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

VERIFIERS = Path("/data/minjun_dev/toy-NEO/arc/re-arc/verifiers.py")
CHALLENGES = Path("/data/minjun_dev/toy-NEO/arc/external/mdl_work/neo_on_arc_base_s42/assets/challenges.json")


def slots_of(run) -> int:
    """How many codes an iteration the programs of a reading have; readings of runs with one do not say."""
    return int(run["slots"]) if "slots" in run else 1


def opened(path: Path, slot: int | None = None):
    """A reading of `read`; slot k: only the codes and vectors of slot k, as if the program had one code an iteration. A reading with one code an iteration is always taken whole."""
    run = np.load(path, allow_pickle=False)
    slots = slots_of(run)
    if slot is None or slots == 1:
        return run
    if not 1 <= slot <= slots:
        raise SystemExit(f"{path} has {slots} codes an iteration, so there is no slot {slot}")
    return {k: run[k][:, :, slot - 1::slots] if k in ("vectors", "chosen") else run[k] for k in run.files if k != "slots"} | {"only": (slot, slots)}


def about(run) -> dict:
    """What a result has to say about the slots of a reading: nothing for a run with one code an iteration. "3.2" is slot 2 of iteration 3."""
    if "only" in run:
        return {"only slot": run["only"][0], "of the codes an iteration": run["only"][1]}
    slots, length = slots_of(run), run["vectors"].shape[2]
    return {"codes an iteration": slots, "places": [f"{place // slots + 1}.{place % slots + 1}" for place in range(length)]} if slots > 1 else {}


def functions_of(source: str) -> dict:
    """task -> the names of the functions its written program calls or hands on."""
    out = {}
    for f in ast.parse(source).body:
        if isinstance(f, ast.FunctionDef) and f.name.startswith("verify_"):
            own = {t.id for line in f.body if isinstance(line, ast.Assign) for t in line.targets if isinstance(t, ast.Name)} | {a.arg for a in f.args.args}
            out[f.name[len("verify_"):]] = frozenset(n.id for line in f.body for n in ast.walk(line) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load) and n.id not in own and not n.id.isupper())
    return out


def most_given(codes: np.ndarray) -> np.ndarray:
    """(pairs, steps) -> the code most pairs give at every step."""
    return np.array([np.bincount(column).argmax() for column in codes.T])


def agreement(groups: list) -> tuple[float, float]:
    """Share of equal codes over all (step, two pairs) of the same task, the mean over tasks with two pairs or more; and over two pairs of
    different tasks, exactly, from the counts."""
    same = []
    for codes in groups:
        if len(codes) > 1:
            i, j = np.triu_indices(len(codes), 1)
            same.append((codes[i] == codes[j]).mean())
    size = max(int(c.max()) for c in groups) + 1
    counts = np.stack([np.stack([np.bincount(c[:, s], minlength=size) for s in range(c.shape[1])]) for c in groups]).astype(float)       # (tasks, steps, codes)
    total, own = counts.sum(0), (counts ** 2).sum((0, 2))
    n = counts.sum(2)                                                                                                                       # (tasks, steps) pairs
    other = ((total ** 2).sum(1) - own) / (n.sum(0) ** 2 - (n ** 2).sum(0))
    return float(np.mean(same)), float(other.mean())


def likeness(names: list, functions: dict) -> np.ndarray:
    """(tasks, tasks) shared functions over all functions of both."""
    words = sorted(set().union(*(functions[n] for n in names)))
    has = np.array([[w in functions[n] for w in words] for n in names], dtype=float)
    shared, size = has @ has.T, has.sum(1)
    return shared / (size[:, None] + size[None] - shared)


def steps_shared(programs: np.ndarray) -> np.ndarray:
    """programs (tasks, views, steps), view 0 the task as it is -> (tasks, tasks) at how many steps the programs of two tasks agree, one of
    the two as it is and the other in the view that fits best."""
    best = np.zeros((len(programs),) * 2, dtype=int)
    for v in range(programs.shape[1]):
        best = np.maximum(best, (programs[:, None, 0] == programs[None, :, v]).sum(2))
    return np.maximum(best, best.T)


def against_dealt(alike: np.ndarray, close: np.ndarray, deals: int, seed: int = 0) -> dict:
    """The mean likeness of the task pairs marked in `close` over that of all pairs, and of the marked pairs after the tasks were dealt anew."""
    upper = np.triu(np.ones_like(close, dtype=bool), 1)
    marked = close & upper
    if not marked.any():
        return {"task pairs": 0}
    i, j = np.nonzero(marked)
    every, here = float(alike[upper].mean()), float(alike[i, j].mean())
    out = {"task pairs": int(marked.sum()), "tasks in them": int(len(set(i) | set(j))), "likeness": round(here, 4), "likeness of any two tasks": round(every, 4), "times": round(here / every, 3)}
    if deals:
        rng = np.random.default_rng(seed)
        dealt = np.array([alike[p[i], p[j]].mean() for p in (rng.permutation(len(alike)) for _ in range(deals))])
        out |= {"times when dealt anew, mean and highest": [round(float(dealt.mean()) / every, 3), round(float(dealt.max()) / every, 3)], "share of deals as high": round(float((dealt >= here).mean()), 4)}
    return out


def groups_of_copies(codes: np.ndarray, above: float) -> np.ndarray:
    """code -> number of its group; codes nearer than `above` in cosine, directly or through others, are one group."""
    unit = codes / np.linalg.norm(codes, axis=1, keepdims=True)
    near, group = unit @ unit.T > above, np.full(len(codes), -1)
    for start in range(len(codes)):
        if group[start] < 0:
            todo = [start]; group[start] = start
            while todo:
                for n in np.flatnonzero(near[todo.pop()] & (group < 0)):
                    group[n] = start; todo.append(n)
    return group


def k_means(vectors: np.ndarray, k: int, seed: int, rounds: int = 25) -> np.ndarray:
    """Codes of length 1 put on vectors of length 1 by cosine, from k of the vectors themselves."""
    codes = vectors[np.random.default_rng(seed).permutation(len(vectors))[:k]].copy()
    for _ in range(rounds):
        nearest = (vectors @ codes.T).argmax(1)
        total = np.zeros_like(codes)
        np.add.at(total, nearest, vectors)
        size = np.linalg.norm(total, axis=1)
        codes[size > 0] = total[size > 0] / size[size > 0, None]
    return codes


def six_steps(vectors: np.ndarray, steps: int, size: int, seed: int) -> np.ndarray:
    """A run that passes one free vector a pair (pairs, 1, width), written as `steps` vectors of `size`: random directions, no training."""
    rng = np.random.default_rng(1000 + seed)
    flat = vectors[:, 0] / np.sqrt((vectors[:, 0] ** 2).mean(1, keepdims=True))
    return np.stack([flat @ rng.standard_normal((flat.shape[1], size)) for _ in range(steps)], 1)


def programs_of(chosen: np.ndarray, starts: np.ndarray) -> np.ndarray:
    """chosen (views, pairs, steps) and where every task's pairs start -> (tasks, views, steps)."""
    return np.stack([np.stack([most_given(view[a:b]) for a, b in zip(starts[:-1], starts[1:])]) for view in chosen], 1)


def ratio_without_book(vectors: np.ndarray, starts: np.ndarray, rows: list, alike: np.ndarray, shared: int, sizes: list, seeds: int, steps: int = 6, size: int = 32) -> list:
    """[(k, seed, close task pairs, times)] of k-means codes on `vectors` (views, pairs, steps or 1, any)."""
    out = []
    for seed in range(seeds):
        v = vectors if vectors.shape[2] > 1 else np.stack([six_steps(view, steps, size, seed) for view in vectors])
        v = v - v[0].mean(0)                                                                         # each step's own mean, as in the model
        v = v / np.linalg.norm(v, axis=-1, keepdims=True).clip(1e-9)
        for k in sizes:
            codes = k_means(v[0].reshape(-1, v.shape[-1]), k, seed)
            chosen = (v @ codes.T).argmax(-1)
            got = against_dealt(alike, steps_shared(programs_of(chosen, starts)[rows]) >= shared, 0)
            out.append((k, seed, got["task pairs"], got.get("times")))
    return out


def read_at(points: list, pairs: int) -> dict:
    """The `times` of the k-means codes at `pairs` close task pairs: means over seeds for each k, joined by lines over log pairs."""
    by = {}
    for k, _, n, times in points:
        if n:
            by.setdefault(k, []).append((n, times))
    line = sorted((float(np.mean([n for n, _ in v])), float(np.mean([t for _, t in v])), k) for k, v in by.items())
    x, y = np.log([n for n, *_ in line]), [t for _, t, _ in line]
    return {"times at as many task pairs": round(float(np.interp(np.log(pairs), x, y)), 3), "inside the range measured": bool(line[0][0] <= pairs <= line[-1][0]),
            "by number of codes": {k: {"task pairs": round(n), "times": round(t, 3), "seeds": [round(s, 3) for _, s in by[k]]} for n, t, k in sorted(line, key=lambda r: r[2])}}


def use(chosen: np.ndarray, starts: np.ndarray, entries: int, slots: int = 1) -> dict:
    """How the codes are used over all tasks as they are; chosen (pairs, steps)."""
    table = np.stack([most_given(chosen[a:b]) for a, b in zip(starts[:-1], starts[1:])])
    share = np.bincount(table.flatten(), minlength=entries) / table.size
    same, other = agreement([chosen[a:b] for a, b in zip(starts[:-1], starts[1:])])
    holders = np.stack([np.bincount(table[:, s], minlength=entries) for s in range(table.shape[1])])
    if slots > 1:
        by_place, holds = holders.reshape(-1, slots, entries), holders.reshape(-1, slots, entries) > 0
        return {**use(chosen, starts, entries), "codes used at two steps or more": int((holds.any(1).sum(0) > 1).sum()), "pairs of a slot and a code used": int(holds.any(0).sum()),
                "of these at two steps or more": int((holds.sum(0) > 1).sum()), "codes used in two slots or more": int((holds.any(0).sum(0) > 1).sum()),
                "codes used by slot": [int(v) for v in holds.any(0).sum(1)], "as if used evenly by slot": [round(2 ** bits(np.repeat(np.arange(entries), v)), 1) for v in by_place.sum(0)]}
    return {"tasks": len(table), "codes in the book": entries, "codes used": int((share > 0).sum()), "as if used evenly": round(float(np.exp(-(share[share > 0] * np.log(share[share > 0])).sum())), 1),
            "codes used at two steps or more": int(((holders > 0).sum(0) > 1).sum()), "different programs": len({tuple(p) for p in table}),
            "agreement of two pairs of a task %": round(100 * same, 1), "agreement of two pairs of different tasks %": round(100 * other, 1),
            "agreement of two pairs of a task by step %": [round(100 * agreement([chosen[a:b, s:s + 1] for a, b in zip(starts[:-1], starts[1:])])[0], 1) for s in range(table.shape[1])],
            "tasks that hold a code at one step, median of the used": float(np.median(holders[holders > 0]))}


def compare(args) -> None:
    run = opened(args.run, args.slot)
    slots = slots_of(run)
    names, starts, functions = [str(n) for n in run["names"]], run["starts"], functions_of(VERIFIERS.read_text())
    rows = [i for i, n in enumerate(names) if n in functions]
    alike = likeness([names[i] for i in rows], functions)
    entries, needed = int(run["codes"].shape[0]), min(args.shared, run["chosen"].shape[2])
    result = {"run": args.run.name, "tasks with a written program": len(rows), "views": int(run["chosen"].shape[0]), "use": use(run["chosen"][0], starts, entries, slots), **about(run)}      # "k steps" below: the same code at k places or more
    group = groups_of_copies(run["codes"], args.copies)
    result["codes left when copies are one"] = int(len(set(group)))
    for label, chosen in (("every code", run["chosen"]), ("copies as one", group[run["chosen"]])):
        for views, only in (("best view", chosen), ("as they are", chosen[:1])):
            counted = steps_shared(programs_of(only, starts)[rows])
            result[f"{label}, {views}"] = {f"{k} steps": against_dealt(alike, counted >= k, args.deals) for k in range(1, chosen.shape[2] + 1)}
    for other in args.without or []:
        got = opened(other, args.slot)
        if [str(n) for n in got["names"]] != names or (got["starts"] != starts).any():
            raise SystemExit(f"{other} was read from other tasks or pairs")
        for views in ("best view", "as they are"):
            points = ratio_without_book(got["vectors"] if views == "best view" else got["vectors"][:1], starts, rows, alike, needed, args.sizes, args.seeds)
            for label in ("every code", "copies as one"):
                mine = result[f"{label}, {views}"][f"{needed} steps"]
                if mine["task pairs"]:
                    result.setdefault("without book", {}).setdefault(Path(other).name, {})[f"{label}, {views}"] = {"the run": {k: mine[k] for k in ("task pairs", "times")}, **read_at(points, mine["task pairs"])}
    args.out.write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


def told_by(first: np.ndarray, then: np.ndarray, fit: np.ndarray, entries: int) -> float:
    """How often the code at one step is guessed right from the code at another: the most common follower among the tasks of `fit` (pairs,),
    scored on the other tasks. first, then (views, pairs)."""
    table = np.zeros((entries, entries), dtype=np.int64)
    np.add.at(table, (first[:, fit].ravel(), then[:, fit].ravel()), 1)
    return float((table.argmax(1)[first[:, ~fit]] == then[:, ~fit]).mean())


def bits(labels: np.ndarray) -> float:
    share = np.unique(labels, return_counts=True)[1] / labels.size
    return float(-(share * np.log2(share)).sum())


def steps(args) -> None:
    """Do the steps of a program say different things, or is it one name written several times? Every measure is over all pairs in all views."""
    out = {}
    for path in args.runs:
        run = opened(path, args.slot)
        slots = slots_of(run)                                               # the places before `slots` are those of iteration 1
        names, starts, vectors = [str(n) for n in run["names"]], run["starts"], run["vectors"].astype(np.float64)
        length, task = vectors.shape[2], np.repeat(np.arange(len(starts) - 1), np.diff(starts))
        fit = np.random.default_rng(0).permutation(len(names))[task] < len(names) // 2
        result = out[path.name] = {"steps": length // slots, **about(run)}
        if length > slots:
            rows = lambda which, step: vectors[:, which, step].reshape(-1, vectors.shape[-1])  # noqa: E731
            first = lambda which: np.c_[(*(rows(which, s) for s in range(slots)), np.ones(which.sum() * len(vectors)))]  # noqa: E731
            known, asked, spread = first(fit), first(~fit), []
            for step in range(slots, length):
                left = rows(~fit, step) - asked @ np.linalg.lstsq(known, rows(fit, step), rcond=None)[0]
                spread.append(round(float(1 - (left ** 2).sum() / ((rows(~fit, step) - rows(fit, step).mean(0)) ** 2).sum()), 3))
            result["variance of the vectors of steps 2.. that a linear map of vector 1 gives, tasks left out of the fit"] = spread
        if "chosen" not in run:
            continue
        chosen, entries = run["chosen"].astype(np.int64), int(run["codes"].shape[0])
        flat = chosen.reshape(-1, length)
        whole, gained = flat[:, 0], [bits(flat[:, 0])]
        for step in range(1, length):
            whole = np.unique(whole * entries + flat[:, step], return_inverse=True)[1].ravel()
            gained.append(bits(whole) - sum(gained))
        result |= {"bits a program holds, step by step (from counts, too low for long programs)": [round(b, 2) for b in gained], "together": round(sum(gained), 2), "at most": round(length * float(np.log2(entries)), 1),
                   "different codes in a program, mean": round(float(np.mean([len(set(row)) for row in flat[:: max(1, len(flat) // 20000)]])), 2)}
        if slots > 1:
            result["code of slots 2.. guessed from slot 1 of the same step, tasks left out %"] = {
                f"slot {k + 1}": [round(100 * told_by(chosen[:, :, s], chosen[:, :, s + k], fit, entries), 1) for s in range(0, length, slots)] for k in range(1, slots)}
        if length > slots:
            after = [told_by(chosen[:, :, s - slots], chosen[:, :, s], fit, entries) for s in range(slots, length)]
            result |= {"code guessed from the code before it, tasks left out %": [round(100 * a, 1) for a in after], "their mean %": round(100 * float(np.mean(after)), 1),
                       "code guessed from code 1, tasks left out %": [round(100 * told_by(chosen[:, :, s % slots], chosen[:, :, s], fit, entries), 1) for s in range(slots, length)],
                       "different codes that stand before a code, median by step": [int(np.median([len(np.unique(flat[flat[:, s] == c, s - slots])) for c in np.unique(flat[:, s])])) for s in range(slots, length)]}
            # A nested name tag: code 1 names the group and the others only split it. Then codes 2.. mean nothing under another code 1.
            functions = functions_of(VERIFIERS.read_text())
            kept = [i for i, n in enumerate(names) if n in functions]
            alike, programs = likeness([names[i] for i in kept], functions), programs_of(chosen, starts)[kept]
            for need in (1, 2):
                close = np.zeros((len(kept),) * 2, dtype=bool)
                for view in range(programs.shape[1]):
                    equal = programs[:, None, 0] == programs[None, :, view]
                    close |= (equal[:, :, slots:].sum(2) >= need) & ~equal[:, :, :slots].any(2)
                result[f"{need} or more of codes 2.. shared under another code 1, best view"] = against_dealt(alike, close | close.T, 0)
    args.out.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def parts_of(values: np.ndarray, starts: np.ndarray, turns: int = 8) -> dict:
    """values (colourings * turns, pairs, steps, any) -> per step, the shares of their variance that go with the task, with the pair inside the task, with
    the pair's colouring, with its orientation, and with the last two together. The five add up to 1."""
    views, pairs, length, _ = values.shape
    task, middle = np.repeat(np.arange(len(starts) - 1), np.diff(starts)), values.mean((0, 1))
    pair = values.mean(0)
    whole = np.stack([pair[a:b].mean(0) for a, b in zip(starts[:-1], starts[1:])])
    looks = values.reshape(views // turns, turns, pairs, length, -1)
    parts = {"task": views * ((whole[task] - middle) ** 2).sum((0, 2)), "pair in the task": views * ((pair - whole[task]) ** 2).sum((0, 2)),
             "colouring": turns * ((looks.mean(1) - pair) ** 2).sum((0, 1, 3)), "orientation": views // turns * ((looks.mean(0) - pair) ** 2).sum((0, 1, 3))}
    total = ((values - middle) ** 2).sum((0, 1, 3))
    return {k: v / total for k, v in (parts | {"colouring and orientation together": total - sum(parts.values())}).items()}


def same_code(chosen: np.ndarray, starts: np.ndarray, turns: int = 8) -> dict:
    """chosen (colourings * turns, pairs, steps) -> per step, how often two looks at one pair that differ only in colours, or only in orientation, get the
    same code, and how often two pairs do in the same look: of one task, and of two tasks."""
    looks, pairs = chosen.reshape(len(chosen) // turns, turns, *chosen.shape[1:]), np.arange(chosen.shape[1])
    two = lambda n: [(a, b) for a in range(n) for b in range(a)]  # noqa: E731
    out = {"only the colours differ": np.mean([(looks[a] == looks[b]).mean((0, 1)) for a, b in two(len(looks))], 0) if len(looks) > 1 else None,
           "only the orientation differs": np.mean([(looks[:, a] == looks[:, b]).mean((0, 1)) for a, b in two(turns)], 0)}
    task, following = np.repeat(np.arange(len(starts) - 1), np.diff(starts)), pairs + 1
    following[starts[1:] - 1] = starts[:-1]                              # the last pair of a task is followed by its first
    other = np.random.default_rng(0).permutation(len(pairs))
    for name, mate, use in (("another pair of the task", following, following != pairs), ("a pair of another task", other, task != task[other])):
        out[name] = (chosen[:, use] == chosen[:, mate[use]]).mean((0, 1))
    return {k: v for k, v in out.items() if v is not None}


def parts(args) -> None:
    out = {}
    for path in args.runs:
        run = opened(path, args.slot)
        percent = lambda got: {k: {"by step": [round(100 * float(x), 1) for x in v], "mean": round(100 * float(v.mean()), 1)} for k, v in got.items()}  # noqa: E731
        out[path.name] = {**about(run), "views": int(run["vectors"].shape[0]), "variance of the vectors that goes with, %": percent(parts_of(run["vectors"].astype(np.float64), run["starts"]))}
        if "chosen" in run:
            out[path.name]["same code when, %"] = percent(same_code(run["chosen"], run["starts"]))
    args.out.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def bits_shared(programs: np.ndarray, entries: int, later: bool = False, slots: int = 1) -> np.ndarray:
    """programs (tasks, views, steps) -> (tasks, tasks) the bits of the codes two tasks share at the same step, one task as it is and the other in
    the view that fits best. A code has -log2 of its share among all codes of all programs. later: only steps 2.., and only where the
    first codes differ, with several codes an iteration all codes of iteration 1."""
    worth = -np.log2(np.maximum(np.bincount(programs.ravel(), minlength=entries) / programs.size, 1e-9))
    asked, best = programs[:, :, slots:] if later else programs, np.zeros((len(programs),) * 2)
    for view in range(programs.shape[1]):
        here = ((asked[:, None, 0] == asked[None, :, view]) * worth[asked[:, None, 0]]).sum(2)
        best = np.maximum(best, here * (programs[:, None, 0, :slots] != programs[None, :, view, :slots]).all(2) if later else here)
    return np.maximum(best, best.T)


def ranked(args) -> None:
    functions, sets, tasks, said = functions_of(VERIFIERS.read_text()), {}, None, {}
    for path, free in [(p, False) for p in args.runs] + [(p, True) for p in args.without or []]:
        run = opened(path, args.slot)
        slots = slots_of(run)
        said |= {path.stem: about(run)} if about(run) else {}
        names = [str(n) for n in run["names"]]
        rows = [i for i, n in enumerate(names) if n in functions]
        if tasks is not None and tasks != [names[i] for i in rows]:
            raise SystemExit(f"{path} was read from other tasks")
        tasks = [names[i] for i in rows]
        if not free:
            sets[path.stem] = programs_of(run["chosen"], run["starts"])[rows], int(run["codes"].shape[0]), slots
            continue
        for seed in range(args.seeds):
            v = run["vectors"] - run["vectors"][0].mean(0)
            v = v / np.linalg.norm(v, axis=-1, keepdims=True).clip(1e-9)
            codes = k_means(v[0].reshape(-1, v.shape[-1]), args.entries, seed)
            sets[f"k-means on {path.stem}, seed {seed}"] = programs_of(np.stack([(view @ codes.T).argmax(-1) for view in v]), run["starts"])[rows], args.entries, slots
    alike, upper = likeness(tasks, functions), np.triu_indices(len(tasks), 1)
    alike, rng = alike[upper], np.random.default_rng(1)
    draws = [np.ones(len(tasks), dtype=int)] + [np.bincount(rng.integers(0, len(tasks), len(tasks)), minlength=len(tasks)) for _ in range(args.draws)]
    ties, result = np.random.default_rng(0).random(len(alike)), {"tasks with a written program": len(tasks), "draws": args.draws}
    if said:
        result["several codes an iteration; code 1 below is all codes of iteration 1"] = said

    def times(order, first):
        """The likeness of the first pairs over that of all, for every drawing of the tasks; a task drawn twice counts twice."""
        out = []
        for drawn in draws:
            weight = (drawn[upper[0]] * drawn[upper[1]]).astype(float)
            head = order[: max(1, int(np.searchsorted(np.cumsum(weight[order]), first)))]
            out.append((alike[head] * weight[head]).sum() / weight[head].sum() / ((alike * weight).sum() / weight.sum()))
        return np.array(out)

    span = lambda v: [round(float(q), 2) for q in np.percentile(v[1:], [2.5, 97.5])]  # noqa: E731
    got = {}
    for label, pick in (("all codes", lambda p, n: (p, False)), ("code 1 alone", lambda p, n: (p[:, :, :n], False)), ("codes 2.. under another code 1", lambda p, n: (p, True))):
        for name, (programs, entries, slots) in sets.items():
            if programs.shape[2] == slots and label != "all codes":
                continue
            score = bits_shared(pick(programs, slots)[0], entries, pick(programs, slots)[1], slots)[upper]
            order = np.lexsort((ties, -score))
            got[label, name] = {n: times(order, n) for n in args.first}
            result.setdefault(label, {})[name] = {f"first {n}": {"times": round(float(t[0]), 2), "95%": span(t), "share at least one code": bool(score[order[n - 1]] > 0)} for n, t in got[label, name].items()}
    for run in [p.stem for p in args.runs]:
        for label in ("all codes", "codes 2.. under another code 1"):
            for name in sets:
                if name != run and (label, run) in got and (label, name) in got:
                    result.setdefault("difference, the run less the other", {}).setdefault(run, {}).setdefault(label, {})[name] = {f"first {n}": [round(float(got[label, run][n][0] - got[label, name][n][0]), 2), *span(got[label, run][n] - got[label, name][n])] for n in args.first}
        if ("code 1 alone", run) in got:
            result.setdefault("difference, all codes less code 1 alone", {})[run] = {f"first {n}": [round(float(got["all codes", run][n][0] - got["code 1 alone", run][n][0]), 2), *span(got["all codes", run][n] - got["code 1 alone", run][n])] for n in args.first}
    args.out.write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


def read(args) -> None:
    import torch
    import mdl_model
    common, model, saved = mdl_model.load(args.code, args.checkpoint)
    challenges = json.loads(args.challenges.read_text())
    functions = functions_of(VERIFIERS.read_text())
    names = [n for n in sorted(challenges) if n in functions or not args.written_only]
    kept, programmer = [], model._programmer_codes

    def recording(*a, **k):
        kept.append(programmer(*a, **k))
        return kept[-1]

    model._programmer_codes = recording
    looks = [(turn, None if c == 0 else common.random_color_mapping(list(range(10)), 7000 + c, destination_colors=list(range(10)))) for c in range(args.colours) for turn in range(8)]
    chosen, vectors, starts = [], [], None
    for turn, colours in looks:
        questions = []
        for n in names:
            pairs = [p for p in challenges[n]["train"] if "output" in p]
            questions.append(mdl_model.sequence(common, pairs, {"input": pairs[0]["input"], "output": pairs[0]["output"]}, model.config.max_seq_len, turn, colours, task=n))
        got = {}
        for batch in mdl_model.batches(questions, args.tokens):
            kept.clear()
            mdl_model.forward(model, batch)
            (passed, written), = kept
            v = written["code_raw"] - model.program.centre if model.program is not None else passed[:, None]
            v = torch.nn.functional.normalize(v.float(), dim=-1) if model.program is not None else v.float()
            at = np.cumsum([0] + [q["pairs"] for q in batch])
            if at[-1] != len(v):
                raise RuntimeError(f"{at[-1]} pairs and {len(v)} programs")
            for q, a, b in zip(batch, at[:-1], at[1:]):
                got[q["task"]] = v[a:b].half().cpu().numpy(), written["code_chosen"][a:b].cpu().numpy() if "code_chosen" in written else None
        cuts = np.cumsum([0] + [len(got[n][0]) for n in names])
        if starts is not None and (cuts != starts).any():
            raise RuntimeError("a view left out other pairs than the first one")
        starts = cuts
        vectors.append(np.concatenate([got[n][0] for n in names]))
        if got[names[0]][1] is not None:
            chosen.append(np.concatenate([got[n][1] for n in names]))
    out = dict(names=np.array(names), starts=starts, vectors=np.stack(vectors).astype(np.float32), epoch=np.array(saved.get("epoch") or -1))
    if getattr(model.program, "slots", 1) > 1:
        out["slots"] = np.array(model.program.slots)                       # the codes of an iteration stand side by side
    if chosen:
        out |= dict(chosen=np.stack(chosen).astype(np.int32), codes=torch.nn.functional.normalize(model.program.codes.detach().float(), dim=-1).cpu().numpy())
    np.savez(args.out, **out)
    print({k: v.shape for k, v in out.items()})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="do", required=True)
    r = sub.add_parser("read")
    r.add_argument("--code", type=Path, required=True, help="the src folder the run was trained with")
    r.add_argument("--checkpoint", type=Path, required=True)
    r.add_argument("--challenges", type=Path, default=CHALLENGES)
    r.add_argument("--colours", type=int, default=4, help="so many colourings, the first the task's own, in each of the 8 orientations")
    r.add_argument("--tokens", type=int, default=24000, help="a batch holds at most this many tokens")
    r.add_argument("--written-only", action="store_true", help="only the tasks a person wrote a program for")
    r.add_argument("--out", type=Path, required=True)
    c = sub.add_parser("compare")
    c.add_argument("--run", type=Path, required=True)
    c.add_argument("--without", type=Path, nargs="*", help="readings of runs without a codebook, of the same tasks")
    c.add_argument("--shared", type=int, default=3)
    c.add_argument("--deals", type=int, default=2000)
    c.add_argument("--copies", type=float, default=0.99)
    c.add_argument("--sizes", type=int, nargs="*", default=[32, 64, 128, 256, 512, 1024])
    c.add_argument("--seeds", type=int, default=4)
    c.add_argument("--slot", type=int, help="of readings with several codes an iteration only the codes of this slot, 1 the first")
    c.add_argument("--out", type=Path, required=True)
    t = sub.add_parser("steps", help="do the steps of a program say different things")
    t.add_argument("--runs", type=Path, nargs="+", required=True, help="readings of `read`")
    t.add_argument("--slot", type=int, help="of readings with several codes an iteration only the codes of this slot, 1 the first")
    t.add_argument("--out", type=Path, required=True)
    v = sub.add_parser("parts", help="do programs depend on the task alone, or on its colours and orientation too")
    v.add_argument("--runs", type=Path, nargs="+", required=True, help="readings of `read`, 8 orientations of every colouring")
    v.add_argument("--slot", type=int, help="of readings with several codes an iteration only the codes of this slot, 1 the first")
    v.add_argument("--out", type=Path, required=True)
    k = sub.add_parser("ranked", help="likeness of the task pairs that share the most bits, with intervals and paired differences")
    k.add_argument("--runs", type=Path, nargs="+", required=True, help="readings of runs with a codebook")
    k.add_argument("--without", type=Path, nargs="*", help="readings of runs without a codebook, of the same tasks")
    k.add_argument("--entries", type=int, default=512, help="k-means codes for the runs without a codebook")
    k.add_argument("--seeds", type=int, default=4)
    k.add_argument("--first", type=int, nargs="*", default=[500, 1000])
    k.add_argument("--draws", type=int, default=400)
    k.add_argument("--slot", type=int, help="of readings with several codes an iteration only the codes of this slot, 1 the first")
    k.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    dict(read=read, compare=compare, steps=steps, ranked=ranked, parts=parts)[args.do](args)


if __name__ == "__main__":
    main()
