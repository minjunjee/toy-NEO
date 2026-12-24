#!/usr/bin/env python3
"""The questions of mdl_primitives.py that come out of RE-ARC's own code (Hodel 2024): its hand-written programs, run line by line, and its generators.

  edits    the ARC-AGI-1 training tasks whose hand-written program ends in a turn or an exchange of two colours. For each: the operation, whether it
           works on the input itself (then it is the whole task), and for a number of grids [input, what the program holds just before that step,
           output]: the task's own pairs, and unseen ones. Changing the last step of the program is then carrying out another operation on the middle grid.
           A program that does not give the outputs of its task's own pairs is left out (9 of 400).
  unseen   pairs of every ARC-AGI-1 training task that a run was not trained on. First those of RE-ARC's files that are not in --trained. The best setting
           trains on all of these files, so where too few are left new ones are made with RE-ARC's generators and checked by its programs, from a seed
           of the task's name: the same pairs in every call.

SAME_RULE below holds the tasks that RE-ARC's programs show to have the same rule; --same-rule <run>/assets/challenges.json makes it again (12 minutes).

RE-ARC's modules are called dsl, utils, generators and verifiers. A run's own code has a utils.py too, so mdl_primitives.py calls this script as a process of
its own. Nothing here reads a network or a training file other than --trained.

    python scripts/arc/mdl_edit_list.py --out x.json [--trained <run>/assets/rearc_challenges.json] [--grids 16] [--most 900]
"""
from __future__ import annotations

import argparse
import ast
import importlib
import itertools
import json
import multiprocessing
import random
import signal
import sys
import types
from pathlib import Path

RE_ARC = Path("/data/minjun_dev/toy-NEO/arc/re-arc")                           # dsl.py, verifiers.py, generators.py and re_arc/tasks/<task>.json
ARC = Path("/data/minjun_dev/toy-NEO/arc/ARC-AGI/data/training")

# The turns in the order of apply_dihedral_transform, on grids as tuples or lists of rows.
TURNS = [lambda g: [list(r) for r in g], lambda g: [list(r) for r in zip(*g[::-1])], lambda g: [list(r[::-1]) for r in g[::-1]], lambda g: [list(r) for r in zip(*g)][::-1],
         lambda g: [list(r[::-1]) for r in g], lambda g: [list(r) for r in g[::-1]], lambda g: [list(r) for r in zip(*g)], lambda g: [list(r[::-1]) for r in zip(*g)][::-1]]
OPERATIONS = [("turn", t) for t in range(1, 8)] + [("exchange", a, b) for a, b in itertools.combinations(range(10), 2)]

# A task, then the training tasks (all sets of a run's challenges.json) of which its hand-written program solves every pair.
SAME_RULE = """
007bbfb7 5b6cbef5, 00d62c1b FilledNotFilled4, 06df4c85 22168020, 0b148d64 1cf80156 1f85a75f 23b5c85d c909285e cd3c21df, 0d3d703e b1948b0a,
0dfd9992 484b58aa c3f564a4 c663677b e95e3d8e, 1a07d186 5582e5ca, 1b2d62fb 0c9aba6e, 1f85a75f 1cf80156 be94b721 c909285e cd3c21df, 1f876c06 22eb0ac0,
2013d3e2 73182012, 22168020 1f876c06 22eb0ac0, 2281f1f4 6d75e8bb, 22eb0ac0 ded97339, 29ec7d0e 0dfd9992 484b58aa c3f564a4 c663677b e95e3d8e, 3428a4f5 99b1bc43,
3631a71a 47996f11 981571dc af22c60d, 363442ee 88a10436, 39a8645d 1cf80156 d9fac9be, 3af2c5a8 62c24649 67e8384a, 3c9b0459 6150a2bd, 40853293 070dd51e 22eb0ac0,
46442a0e 7fe24cdd, 484b58aa 0dfd9992 c3f564a4 c663677b e95e3d8e, 48d8fb45 1cf80156, 496994bd f25ffba3, 5117e062 1cf80156, 56ff96f3 CompleteShape6 CompleteShape7,
6150a2bd 3c9b0459, 623ea044 ExtendToBoundary5 ea786f4a, 62c24649 3af2c5a8 67e8384a, 6430c8c4 f2829549, 67e8384a 3af2c5a8 62c24649, 6b9890af c909285e e7a25a18,
6cdd2623 5582e5ca, 6d0aefbc Copy1 c9e6f938, 6ecd11f4 1cf80156, 6fa7a44f 8be77c9e, 72ca375d d56f2372, 746b3537 4be741c5, 74dd1130 9dfd6313, 75b8110e 2dc579da ea9794b1,
780d0b14 1190e5a7 7039b2d7, 7e0986d6 5582e5ca CleanUp3 CompleteShape6, 7fe24cdd 46442a0e, 88a62173 2dc579da, 8be77c9e 6fa7a44f, 8eb1be9a 9b30e358,
8efcae92 1cf80156 2dc579da, 90c28cc7 2dee498d 68b67ca3 73182012 7b7f7511 e1baa8a4, 94f9d214 fafffa47, 963e52fc a416b8f3, 97a05b5b 1cf80156, 99b1bc43 3428a4f5,
9ecd008a e66aafb8, 9f236235 1190e5a7 7039b2d7, a416b8f3 Copy1, a68b268e 2dc579da, a699fb00 aa18de87, a740d043 1cf80156, ae4f1146 1cf80156 ExtractObjects10,
b8825c91 9ddd00f0, b91ae062 60c09cac ac0a08a4, ba97ae07 CompleteShape7, be94b721 1cf80156 1f85a75f ExtractObjects1, c3e719e8 27f8ce4f,
c3f564a4 0dfd9992 e95e3d8e ea959feb, c444b776 e76a88a6, c59eb873 60c09cac, c8cbb738 1cf80156, c9e6f938 6d0aefbc Copy1, c9f8e694 c7d4e6ad, caa06a1f 50a16a69,
cbded52d 06df4c85, ce4f8723 506d28a5, d07ae81c 623ea044 ExtendToBoundary5 ea786f4a, d43fd935 2c608aff, d5d6de2d 5582e5ca, dbc1a6ce ded97339,
dc0a314f 67b4a34d f4081712, de1cd16c b9b7f026, e40b9e2f 11852cab, e50d258f 1cf80156 8efcae92, f25ffba3 496994bd, f2829549 6430c8c4, f8b3ba0a f8ff0b80,
fafffa47 94f9d214, ff28f65a 5582e5ca, ff805c23 5751f35e 67b4a34d 9ecd008a dc0a314f e66aafb8 f4081712"""


def carried_out(operation, grid) -> list:
    """The same as output_rules.carried_out, without the code of a run."""
    if operation[0] == "turn":
        return TURNS[operation[1]](grid)
    other = {operation[1]: operation[2], operation[2]: operation[1]}
    return [[other.get(cell, cell) for cell in row] for row in grid]


def tokens(grid) -> int:
    """What a grid takes in a sequence: its cells and one token at the end of every row."""
    return len(grid) * (len(grid[0]) + 1)


def is_grid(value) -> bool:
    """A grid that ARC could show, and not one of the other tuples a program holds."""
    return (isinstance(value, tuple) and 0 < len(value) <= 30 and all(isinstance(row, tuple) and len(row) == len(value[0]) and 0 < len(row) <= 30 for row in value)
            and all(isinstance(cell, int) and 0 <= cell <= 9 for row in value for cell in row))


# --- the hand-written programs ----------------------------------------------------------------------------------------------------------------

def written_programs(source: str) -> dict:
    """task -> [(name, compiled expression)] of its program, a line each; the last is called RETURN."""
    out = {}
    for f in ast.parse(source).body:
        if isinstance(f, ast.FunctionDef) and f.name.startswith("verify_"):
            lines = [(line.targets[0].id, line.value) for line in f.body if isinstance(line, ast.Assign)] + [("RETURN", f.body[-1].value)]
            out[f.name[len("verify_"):]] = [(name, compile(ast.Expression(value), f.name, "eval")) for name, value in lines]
    return out


def held(program: list, functions: dict, grid) -> dict:
    """name -> every grid the program holds on its way from `grid`, the input under the name I and the result under RETURN."""
    names = dict(functions, I=tuple(map(tuple, grid)))
    out = {"I": [list(row) for row in grid]}
    for name, line in program:
        names[name] = eval(line, names)
        if is_grid(names[name]):
            out[name] = [list(row) for row in names[name]]
    return out


def solves(program: list, functions: dict, pairs: list, seconds: float = 1.0) -> bool:
    """Does the program give the output of every pair? One that needs longer than `seconds` for a grid counts as no: some never end on the grids of another task."""
    def late(*_):
        raise TimeoutError
    before = signal.signal(signal.SIGALRM, late)
    try:
        for p in pairs:
            signal.setitimer(signal.ITIMER_REAL, seconds)
            if held(program, functions, p["input"]).get("RETURN") != p["output"]:
                return False
        return True
    except Exception:
        return False
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, before)


def solved(job: tuple) -> list:
    """[the task, the other tasks of the file `challenges` that its program solves]"""
    task, challenges = job
    dsl, = imported("dsl")
    functions, program = {name: getattr(dsl, name) for name in dir(dsl)}, written_programs((RE_ARC / "verifiers.py").read_text())[task]
    pairs_of = json.loads(Path(challenges).read_text())
    return [task] + [other for other in sorted(pairs_of) if other != task and solves(program, functions, pairs_of[other]["train"])]


def same_rule(task: str) -> list:
    """The training tasks with the rule of `task`: its program solves them, or theirs solves it."""
    groups = [group.split() for group in SAME_RULE.split(",")]
    return sorted({other for group in groups for other in (group[1:] if group[0] == task else group[:1] if task in group else ())})


def last_step(runs: list):
    """(name, operation) of the earliest grid from which one turn or exchange gives the result in all runs of a program, and is needed in one; None without."""
    results = [run["RETURN"] for run in runs]
    for name in (n for n in runs[0] if all(n in run for run in runs)):
        if [run[name] for run in runs] != results:
            for operation in OPERATIONS:
                if all(carried_out(operation, run[name]) == result for run, result in zip(runs, results)):
                    return name, operation
    return None


def edits(programs: dict, functions: dict, own: dict, unseen: dict, many: int = 16, most: int = 450) -> dict:
    """task -> {"op", "from_input", "own", "new"}; the last two are lists of [input, the grid before the last step, output] in which that step changes something.
    own and unseen: task -> pairs; of the unseen ones the first `many` of at most `most` tokens that the program solves by that step."""
    out = {}
    for task in sorted(own):
        try:
            runs = [held(programs[task], functions, p["input"]) for p in own[task]]
        except Exception:                                                                                     # the program fails on a pair of its own task
            continue
        if any(run.get("RETURN") != p["output"] for run, p in zip(runs, own[task])) or last_step(runs) is None:
            continue
        name, operation = last_step(runs)
        new = []
        for p in unseen.get(task, ()):
            if len(new) == many:
                break
            if tokens(p["input"]) + tokens(p["output"]) <= most:
                try:
                    before = held(programs[task], functions, p["input"])[name]
                except Exception:                                                                             # it fails here, or holds no grid at that step
                    continue
                if carried_out(operation, before) == p["output"] != before:
                    new.append([p["input"], before, p["output"]])
        shown = [[p["input"], run[name], p["output"]] for p, run in zip(own[task], runs) if run[name] != p["output"]]
        out[task] = {"op": list(operation), "from_input": name == "I", "own": shown, "new": new}
    return out


# --- pairs a run was not trained on -----------------------------------------------------------------------------------------------------------

def without(pairs: list, trained: list) -> list:
    """The pairs whose input is not the input of a trained pair."""
    seen = {json.dumps(p["input"]) for p in trained}
    return [p for p in pairs if json.dumps(p["input"]) not in seen]


def generated(task: str, generate, verify, many: int, most: int, trained: list, tries: int = 4000) -> list:
    """Up to `many` new pairs of at most `most` tokens, from a private seed of the task's name; the generators draw from Python's own random numbers."""
    random.seed(f"unseen pairs of {task}")
    out, seen = [], {json.dumps(p["input"]) for p in trained}
    for _ in range(tries):
        if len(out) == many:
            break
        try:
            pair = generate(0, 1)
            x, y = pair["input"], pair["output"]
            good = is_grid(x) and is_grid(y) and x != y and tokens(x) + tokens(y) <= most and verify(x) == y
        except Exception:                                                                                     # RE-ARC's own way with a draw that does not work out
            continue
        if good and json.dumps(x) not in seen:
            seen.add(json.dumps(x))
            out.append({"input": [list(row) for row in x], "output": [list(row) for row in y]})
    return out


def drawn(task: str, pairs: list, most: int = 10 ** 6) -> list:
    """The pairs of at most `most` tokens, in an order drawn for the task."""
    pairs = [p for p in pairs if tokens(p["input"]) + tokens(p["output"]) <= most]
    random.Random(task).shuffle(pairs)
    return pairs


def imported(*names: str) -> list:
    """RE-ARC's modules. Its utils.py imports matplotlib for pictures that nobody draws here."""
    for plot in ("matplotlib", "matplotlib.pyplot", "matplotlib.colors"):
        sys.modules.setdefault(plot, types.ModuleType(plot))
    for name in ("ListedColormap", "Normalize"):
        sys.modules["matplotlib.colors"].__dict__.setdefault(name, None)
    if str(RE_ARC) not in sys.path:
        sys.path.insert(0, str(RE_ARC))
    return [importlib.import_module(name) for name in names]


def make(job: tuple) -> tuple:
    task, *rest = job
    generators, verifiers = imported("generators", "verifiers")
    return task, generated(task, getattr(generators, f"generate_{task}"), getattr(verifiers, f"verify_{task}"), *rest)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--same-rule", type=Path, metavar="CHALLENGES", help="only print SAME_RULE, from the training tasks in this file")
    parser.add_argument("--trained", type=Path, help="the generated pairs a run was trained on, {task: {\"train\": pairs}}; a run of the base setting has none")
    parser.add_argument("--grids", type=int, default=16, help="so many unseen pairs of each task")
    parser.add_argument("--most", type=int, default=900, help="and none of more tokens than this, input and output together")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if bool(args.out) == bool(args.same_rule):
        parser.error("either --out or --same-rule")
    if args.same_rule:
        with multiprocessing.get_context("spawn").Pool(args.workers) as pool:
            print(",\n".join(" ".join(group) for group in pool.imap(solved, [(p.stem, args.same_rule) for p in sorted(ARC.glob("*.json"))]) if len(group) > 1))
        return
    own = {p.stem: json.loads(p.read_text()) for p in sorted(ARC.glob("*.json"))}
    own = {task: [{k: p[k] for k in ("input", "output")} for p in pairs["train"] + pairs["test"]] for task, pairs in own.items()}
    trained = {task: v["train"] for task, v in json.loads(args.trained.read_text()).items()} if args.trained else {}
    unseen, few = {}, []
    for task in own:
        pairs = json.loads((RE_ARC / "re_arc/tasks" / f"{task}.json").read_text())
        unseen[task] = without(pairs, trained[task]) if task in trained else pairs
        if task in trained and len(drawn(task, unseen[task], args.most)) < args.grids:
            few.append(task)
    if few:
        with multiprocessing.get_context("spawn").Pool(args.workers) as pool:                                  # every task from its own seed, so in any order
            unseen |= dict(pool.imap_unordered(make, [(task, args.grids, args.most, trained[task]) for task in few]))
    dsl, = imported("dsl")
    programs, functions = written_programs((RE_ARC / "verifiers.py").read_text()), {name: getattr(dsl, name) for name in dir(dsl)}
    listed = edits(programs, functions, own, {task: drawn(task, pairs)[:150] for task, pairs in unseen.items()})
    asked = {task: without(drawn(task, pairs, args.most)[: args.grids], own[task]) for task, pairs in unseen.items()}
    made = sum(len(asked[task]) for task in few)
    args.out.write_text(json.dumps({"own": own, "unseen": asked, "edits": listed, "made with the generators": {"tasks": len(few), "pairs": made}}))
    kinds = [v["op"][0] for v in listed.values()]
    whole = sum(v["from_input"] for v in listed.values())
    print(f"{len(listed)} programs end in a turn ({kinds.count('turn')}) or an exchange of two colours ({kinds.count('exchange')}); in {whole} that is the whole task. "
          f"{sum(map(len, asked.values()))} unseen pairs, {made} of them made for {len(few)} tasks")


if __name__ == "__main__":
    main()
