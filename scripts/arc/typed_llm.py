#!/usr/bin/env python3
"""A language model as the stage-3 programmer, the frozen step model as the world it acts in (a probe, no training).

The step model (scripts/arc/typed_executor.py, run through typed_think.Engine) is the only thing that executes: no Python DSL runs in
the loop. The language model sees the demonstrations, the registers made so far on each demonstration as the step model made them,
and the list of operations the step model knows, and proposes the next step as JSON {family, op, args}. Two ways:

  loop    one step a turn; the step model runs it on every demonstration and the next prompt shows the new register and, for a
          grid, how many cells differ from the target; up to --turns steps; success when a new register equals the target on every
          demonstration
  open    the whole program at once as a JSON list of steps, run once

Each task gets --samples independent tries (temperature --temperature); a task is found when one try reproduces every demonstration,
and test right when that program's output on the test input equals the test output. Served by vLLM (OpenAI API) at --url.

    python scripts/arc/typed_llm.py --mode loop --url http://127.0.0.1:8821/v1 --model qwen2.5-7b --out runs/llm_probe/loop_7b.json
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import typed_think as T  # noqa: E402
import typed_steps  # noqa: E402
from typed_steps import EMPTY, LO, PAD, S  # noqa: E402

FAMILY_HELP = """Families of steps:
- A: an ordinary step. {"family": "A", "op": ID, "args": [...]} with one register per slot of the operation, in the order <grid0>, <grid1>, <cells0>, <cells1>, <small0>, <small1> (only the slots the operation has). Its value is a grid, a selection or a small value, as listed.
- split: {"family": "split", "op": ID, "args": [...]} with an operation from the split list; makes a list of objects.
- sfilter, extract, argmax, argmin, valmax, valmin: run a per-object operation (from the per-object value list) on every object of a list register; the object fills the operation's LAST <cells> slot. {"family": "sfilter", "op": ID, "args": [LIST, then the other slots in order]}. sfilter keeps the objects whose value is true (1); extract takes the first such object; argmax / argmin pick the object with the largest / smallest value; valmax / valmin give that largest / smallest value.
- apply: run a per-object operation that makes a selection (from the per-object selection list) on every object; the value is the list of those selections. Same args as sfilter.
- merge: {"family": "merge", "args": [LIST]} the union of the objects as one selection. size: {"family": "size", "args": [LIST]} the number of objects.
- remove / insert: {"family": "remove", "args": [LIST, SELECTION]} the list without / with that object. difference / combine: {"family": "difference", "args": [LIST, LIST]}.
Registers are named r0, r1, ...; r0 is the input grid.
"family" is always one of: A, split, sfilter, apply, argmax, argmin, extract, valmax, valmin, merge, size, remove, insert, difference, combine.
"op" is the ID number from the operation list. Example of a step: {"family": "A", "op": 12, "args": ["r0"]}"""

SYSTEM = """You solve ARC puzzles by writing a program in a typed step language, one step at a time. Each step applies one operation from a fixed list to registers and makes a new register. Kinds of registers: grid (rows of digits 0-9), selection (a set of cells of a grid; shown as a grid with '.' where nothing is selected and the cell's colour where it is, '#' for a cell set without colours), small (one or two integers; truth values are 1 and 0), list (a list of objects; shown as a grid where object k is drawn with letter k). The same program runs on every demonstration; it is solved when one register equals the output grid on every demonstration.
""" + FAMILY_HELP


def anonymizer(ops, seed: int = 0):
    """A consistent renaming of the DSL's function names in operation texts (contamination control): each lowercase identifier
    becomes f followed by a random number; slots like <grid0> and constants like TWO stay."""
    names = sorted({w for o in ops for w in re.findall(r"\b[a-z][a-z_0-9]*\b", re.sub(r"<[a-z]+\d>", "", o))})
    codes = random.Random(seed).sample(range(100, 1000), len(names))
    table = {n: f"f{c}" for n, c in zip(names, codes)}
    return [re.sub(r"\b[a-z][a-z_0-9]*\b", lambda m: table.get(m.group(0), m.group(0)) if not m.group(0).startswith(("grid", "cells", "small")) else m.group(0), o)
            for o in ops]


def show_grid(a: np.ndarray, h: int, w: int, kind: str) -> str:
    rows = []
    for i in range(h):
        r = []
        for j in range(w):
            v = int(a[i, j])
            if kind == "grid":
                r.append("." if v == PAD else str(v))
            else:
                r.append("." if v == 0 else "#" if v == 11 else str(v - 1))
        rows.append("".join(r))
    return "\n".join(rows)


def extent(g: np.ndarray) -> tuple:
    rows = np.flatnonzero((g != PAD).any(axis=1)); cols = np.flatnonzero((g != PAD).any(axis=0))
    return (int(rows[-1]) + 1 if len(rows) else 1, int(cols[-1]) + 1 if len(cols) else 1)


def show_value(v, h: int, w: int) -> str:
    kind, val = v
    if kind == T.KIND["grid"]:
        gh, gw = extent(val)
        return f"grid {gh}x{gw}\n" + show_grid(val, gh, gw, "grid")
    if kind == T.KIND["cells"]:
        return "selection\n" + show_grid(val, h, w, "cells")
    if kind == T.KIND["small"]:
        nums = [int(t) + LO for t in val if int(t) != EMPTY]
        return "small " + " ".join(map(str, nums))
    letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcd"
    lab = np.full((h, w), ".", dtype=object)
    for k, m in enumerate(val[:30]):
        lab[(m[:h, :w] != 0)] = letters[k]
    return f"list of {len(val)} objects\n" + "\n".join("".join(r) for r in lab)


class Task:
    def __init__(self, name, di, do, ti, to, reachable):
        self.name, self.di, self.do, self.ti, self.to, self.reachable = name, di, do, ti, to, reachable
        self.hw = [extent(x) for x in di]
        self.targets = [(T.KIND["grid"], y) for y in do]


def vocabulary(ops, op_type, sigs, allowed):
    """The operation list shown to the model, grouped by what it makes; ids are the step model's operation indices."""
    groups = {"grid": [], "selection": [], "small": [], "split (makes a list)": [], "per-object value (for sfilter, extract, argmax, argmin, valmax, valmin)": [],
              "per-object selection (for apply)": []}
    for o, (text, t) in enumerate(zip(ops, op_type)):
        if not allowed[o]:
            continue
        t = int(t)
        if t == 2:
            groups["grid"].append(o)
        elif t == 0:
            groups["selection"].append(o)
            if sigs[o][1] >= 1:
                groups["per-object selection (for apply)"].append(o)
        elif t == 1:
            groups["small"].append(o)
            if sigs[o][1] >= 1:
                groups["per-object value (for sfilter, extract, argmax, argmin, valmax, valmin)"].append(o)
        elif t == 3:
            groups["split (makes a list)"].append(o)
    out = []
    for g, ids in groups.items():
        out.append(f"## {g}\n" + "\n".join(f"{o}: {ops[o]}" for o in ids))
    return "\n\n".join(out)


def demos_text(task: Task) -> str:
    parts = []
    for d, (x, y) in enumerate(zip(task.di, task.do)):
        h, w = extent(x); oh, ow = extent(y)
        parts.append(f"Demonstration {d + 1}\ninput {h}x{w}\n{show_grid(x, h, w, 'grid')}\noutput {oh}x{ow}\n{show_grid(y, oh, ow, 'grid')}")
    return "\n\n".join(parts)


def state_text(task: Task, regs, steps_text, ops, last_note, show_demos: int = 2) -> str:
    lines = ["Program so far:" if steps_text else "Program so far: (empty)"] + [f"r{k + 1} = {s}" for k, s in enumerate(steps_text)]
    for d in range(min(show_demos, len(regs))):
        h, w = task.hw[d]
        lines.append(f"\nRegisters on demonstration {d + 1}:")
        for k, v in enumerate(regs[d]):
            lines.append(f"r{k} = {show_value(v, h, w)}")
    if last_note:
        lines.append("\n" + last_note)
    return "\n".join(lines)


def parse_json(text: str, want_list: bool):
    """The last JSON value of the wanted type in a reply: every '[' (or '{') is tried as the start of a value; of the values that
    decode, the one ending last wins, and of those the outermost. (A greedy pattern from the first '[' to the last ']' failed on
    replies that mention a list before the answer, 12-17 21:30.)"""
    dec, found = json.JSONDecoder(), []
    opener = "[" if want_list else "{"
    for pos in [i for i, ch in enumerate(text) if ch == opener]:
        try:
            obj, end = dec.raw_decode(text[pos:])
        except Exception:
            continue
        if isinstance(obj, list if want_list else dict):
            found.append((pos + end, -pos, obj))
    return max(found, key=lambda x: (x[0], x[1]))[2] if found else None


def to_action(obj, ops, op_type, sigs, allowed, nregs):
    """JSON step -> typed_think action, or (None, reason)."""
    if not isinstance(obj, dict):
        return None, "no JSON step"
    if obj.get("family") not in T.FAM:
        try:                                                  # an operation id with a wrong family: a plain step or a split
            o = int(obj.get("op"))
            obj = dict(obj, family="split" if int(op_type[o]) == 3 else "A")
        except Exception:
            return None, "unknown family"
    fam = T.FAM[obj["family"]]
    regs = []
    for a in obj.get("args", []):
        m = re.fullmatch(r"r(\d+)", str(a).strip())
        if not m or int(m.group(1)) >= nregs:
            return None, f"unknown register {a}"
        regs.append(int(m.group(1)))
    if fam in T.FIXED:
        need = {"merge": 1, "size": 1}.get(obj["family"], 2)
        return ({"fam": fam, "op": -1, "args": regs[:need]}, None) if len(regs) >= need else (None, "missing arguments")
    try:
        o = int(obj.get("op"))
    except Exception:
        return None, "op is not an id"
    if not (0 <= o < len(ops)) or not allowed[o]:
        return None, "op not in the list"
    t = int(op_type[o]); g, c, s = sigs[o]
    if T.FAMILIES[fam] == "A" and t not in (0, 1, 2):
        return None, "a split operation needs family split"
    if T.FAMILIES[fam] == "split" and t != 3:
        return None, "family split needs a split operation"
    if fam in T.FN:
        if c < 1 or (T.FAMILIES[fam] == "apply") != (t == 0) or t not in (0, 1):
            return None, "not a per-object operation for this family"
        n = 1 + g + (c - 1) + s
    else:
        n = g + c + s
    if len(regs) != n:
        return None, f"the operation needs {n} arguments, got {len(regs)}"
    return {"fam": fam, "op": o, "args": regs}, None


def step_text(act, ops) -> str:
    f = T.FAMILIES[act["fam"]]
    args = ", ".join(f"r{a}" for a in act["args"])
    return f"{f}({args})" if act["op"] < 0 else f"{f} {ops[act['op']]} on ({args})"


class LLM:
    def __init__(self, url, model, temperature, max_tokens, think=True):
        self.url, self.model, self.temperature, self.max_tokens = url.rstrip("/"), model, temperature, max_tokens
        self.think = think
        self.calls = 0
        self.tokens = 0

    def __call__(self, messages, seed):
        req_body = {"model": self.model, "messages": messages, "temperature": self.temperature, "max_tokens": self.max_tokens, "seed": seed}
        if not self.think:
            req_body["chat_template_kwargs"] = {"enable_thinking": False}
        body = json.dumps(req_body).encode()
        for attempt in range(3):
            try:
                req = urllib.request.Request(self.url + "/chat/completions", data=body, headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=600) as r:
                    out = json.loads(r.read())
                self.calls += 1
                self.tokens += out.get("usage", {}).get("total_tokens", 0)
                return out["choices"][0]["message"]["content"] or ""
            except Exception:
                time.sleep(2 + 3 * attempt)
        self.failed = getattr(self, "failed", 0) + 1          # every attempt refused: counted, so a run where the server refuses is visible
        return ""


def run_loop(task, llm, engine, ops, op_type, sigs, allowed, vocab, turns, seed, lock):
    regs = [[(T.KIND["grid"], x)] for x in task.di]
    acts, texts, note = [], [], ""
    head = SYSTEM + "\n\nOperations (ID: text):\n" + vocab
    for turn in range(turns):
        user = (demos_text(task) + "\n\n" + state_text(task, regs, texts, ops, note)
                + "\n\nPropose the next step. Think briefly, then give exactly one JSON object for the step on the last line.")
        reply = llm([{"role": "system", "content": head}, {"role": "user", "content": user}], seed * 100 + turn)
        act, why = to_action(parse_json(reply, False), ops, op_type, sigs, allowed, len(regs[0]))
        if act is None:
            note = f"Your last proposal was not run: {why}."
            continue
        with lock:
            vals = engine.run([(r, act) for r in regs])
        if any(v is None for v in vals):
            note = f"Your last proposal {step_text(act, ops)} failed on some demonstration (wrong register kinds or an empty result)."
            continue
        if all(any(T.same_value(v, r) for r in rr) for v, rr in zip(vals, regs)):
            note = f"Your last proposal {step_text(act, ops)} made nothing new."
            continue
        for rr, v in zip(regs, vals):
            rr.append(v)
        acts.append(act); texts.append(step_text(act, ops))
        if all(T.same_value(v, y) for v, y in zip(vals, task.targets)):
            return acts, turn + 1
        diffs = []
        for d, (v, y) in enumerate(zip(vals, task.do)):
            if v[0] == T.KIND["grid"]:
                there = (v[1] != PAD) | (y != PAD)
                diffs.append(f"demo {d + 1}: {int(((v[1] != y) & there).sum())} cells differ from the output")
        note = f"r{len(regs[0]) - 1} was made." + (" " + "; ".join(diffs) if diffs else "")
    return None, turns


def run_open(task, llm, engine, ops, op_type, sigs, allowed, vocab, seed, lock):
    head = SYSTEM + "\n\nOperations (ID: text):\n" + vocab
    user = (demos_text(task) + "\n\nWrite the whole program. Think briefly, then give a JSON list of steps on the last line; step k makes"
            " register r{k} (r0 is the input), and the last step must make the output grid.")
    reply = llm([{"role": "system", "content": head}, {"role": "user", "content": user}], seed)
    steps = parse_json(reply, True)
    if not isinstance(steps, list):
        return None, 1
    regs = [[(T.KIND["grid"], x)] for x in task.di]
    acts = []
    for obj in steps[:20]:
        act, why = to_action(obj, ops, op_type, sigs, allowed, len(regs[0]))
        if act is None:
            return None, 1
        with lock:
            vals = engine.run([(r, act) for r in regs])
        if any(v is None for v in vals):
            return None, 1
        for rr, v in zip(regs, vals):
            rr.append(v)
        acts.append(act)
        if all(T.same_value(v, y) for v, y in zip(vals, task.targets)):
            return acts, 1
    return None, 1


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", choices=("loop", "open"), required=True)
    p.add_argument("--url", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--executor", type=Path, default=Path("runs/typed_exec_b_loop1"))
    p.add_argument("--run", type=Path, default=Path("runs/think_ei_r1"), help="a programmer run, for the validation split and steps file")
    p.add_argument("--arc", type=Path, default=Path("data/arc/arc_training_30.npz"))
    p.add_argument("--dsl", type=Path, default=Path("/data/minjun_dev/toy-NEO/arc/re-arc"))
    p.add_argument("--vocab", choices=("all", "shared"), default="shared")
    p.add_argument("--samples", type=int, default=16)
    p.add_argument("--turns", type=int, default=10)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--max-tokens", type=int, default=800)
    p.add_argument("--threads", type=int, default=48)
    p.add_argument("--tasks", nargs="*")
    p.add_argument("--no-think", action="store_true", help="ask a reasoning model to answer without thinking")
    p.add_argument("--anonymize", action="store_true", help="rename the DSL's function names in every operation text (contamination control)")
    p.add_argument("--split", choices=("validation", "train"), default="validation",
                   help="train: the training tasks (not validation, grids within 16x16), for a harvest; their own plans are not checked")
    p.add_argument("--episodes-out", type=Path, help="write the programs found (all demonstrations solved) as an episode file for typed_llm_sft.py")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    device = torch.device("cuda")
    saved = torch.load(args.run / "programmer.pt", map_location="cpu")
    engine, ops, op_type, index, tasks_of = T.load_engine(args.executor, Path(saved["steps_file"]), device)
    _, _, _, _, rnames = T.op_index(Path(saved["steps_file"]))
    sigs = [T.signature(o) for o in ops]
    held = {rnames.index(n) for n in saved["validation"] if n in rnames}
    allowed = np.array([not (tasks_of[o] and tasks_of[o] <= held) and not (args.vocab == "shared" and len(tasks_of[o]) < 2) for o in range(len(ops))])
    if args.anonymize:
        ops = anonymizer(ops)
    vocab = vocabulary(ops, op_type, sigs, allowed)
    with np.load(args.arc) as f:
        arc = {k: f[k] for k in f.files}
    names = [str(n) for n in arc["names"]]
    if args.split == "validation":
        wanted = [n for n in saved["validation"] if not args.tasks or n in args.tasks]
    else:
        wanted = [n for t, n in enumerate(names) if n not in saved["validation"] and n in rnames and (not args.tasks or n in args.tasks)
                  and all(((g != PAD).any(axis=2).sum(axis=1).max() <= S) and ((g != PAD).any(axis=1).sum(axis=1).max() <= S)
                          for g in [arc[f"{k}_{io}"][arc[f"{k}_task"] == t] for k in ("demo", "test") for io in ("inputs", "outputs")])]
    import typed_chain_b
    T.load_programs(args.dsl); typed_steps.SOURCE["name_of"] = names
    tasks = []
    for name in wanted:
        t = names.index(name)
        di, do = arc["demo_inputs"][arc["demo_task"] == t][:, :S, :S], arc["demo_outputs"][arc["demo_task"] == t][:, :S, :S]
        ti, to = arc["test_inputs"][arc["test_task"] == t][:, :S, :S], arc["test_outputs"][arc["test_task"] == t][:, :S, :S]
        ok = args.split == "validation"
        for i in (np.flatnonzero(arc["demo_task"] == t) if ok else []):
            tup = lambda a: tuple(tuple(int(c) for c in r if c != PAD) for r in a if (r != PAD).any())  # noqa: E731
            pp = typed_chain_b.plan_pair((t, "demo", int(i), tup(arc["demo_inputs"][i]), tup(arc["demo_outputs"][i])))
            acts = T.to_actions(pp[4], index) if pp[3] == "ok" else None
            ok &= acts is not None and all(a["op"] < 0 or bool(allowed[a["op"]]) for a in acts)
        tasks.append(Task(name, list(di), list(do), list(ti), list(to), ok))
    llm = LLM(args.url, args.model, args.temperature, args.max_tokens, think=not args.no_think)
    import threading
    lock = threading.Lock()
    jobs = [(k, s) for k in range(len(tasks)) for s in range(args.samples)]
    random.Random(0).shuffle(jobs)
    t0 = time.time()

    def one(job):
        k, s = job
        if args.mode == "loop":
            return k, s, run_loop(tasks[k], llm, engine, ops, op_type, sigs, allowed, vocab, args.turns, s, lock)
        return k, s, run_open(tasks[k], llm, engine, ops, op_type, sigs, allowed, vocab, s, lock)

    found, wins = {}, {}
    with ThreadPoolExecutor(args.threads) as pool:
        for k, s, (acts, used) in pool.map(one, jobs):
            if acts is not None:
                wins[k] = wins.get(k, 0) + 1
                if k not in found or len(acts) < len(found[k]):
                    found[k] = acts
    rows = []
    for k, task in enumerate(tasks):
        acts = found.get(k)
        test_right = None
        if acts is not None:
            with lock:
                regs = T.run_program(engine, acts, task.ti)
            test_right = all(T.same_value(r[-1], (T.KIND["grid"], y)) for r, y in zip(regs, task.to))
        rows.append({"task": task.name, "own plan allowed": task.reachable, "found": acts is not None, "test right": test_right,
                     "tries that found": wins.get(k, 0),
                     "length": len(acts) if acts else None, "program": [step_text(a, ops) for a in acts] if acts else []})
        print(json.dumps(rows[-1]), flush=True)
    summary = {"mode": args.mode, "split": args.split, "model": args.model, "samples": args.samples, "turns": args.turns, "vocabulary": args.vocab,
               "think": not args.no_think, "anonymized": args.anonymize, "executor": str(args.executor),
               "tasks": len(rows), "own plan allowed": sum(r["own plan allowed"] for r in rows), "found": sum(r["found"] for r in rows),
               "test right": sum(bool(r["test right"]) for r in rows), "found among own plan allowed": sum(r["found"] and r["own plan allowed"] for r in rows),
               "llm calls": llm.calls, "llm calls refused": getattr(llm, "failed", 0), "tokens": llm.tokens, "seconds": round(time.time() - t0), "executor calls": engine.calls}
    print(json.dumps(summary), flush=True)
    if args.episodes_out:
        import pickle
        eps = [{"task": rnames.index(tasks[k].name), "actions": acts, "inputs": list(tasks[k].di), "outputs": list(tasks[k].do)} for k, acts in found.items()]
        args.episodes_out.parent.mkdir(parents=True, exist_ok=True)
        pickle.dump({"episodes": eps, "validation": saved["validation"], "steps_file": saved["steps_file"], "source": f"{args.model} {args.mode} {args.samples} tries"},
                    open(args.episodes_out, "wb"))
        print(f"episodes {len(eps)} -> {args.episodes_out}", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"summary": summary, "tasks": rows}, indent=1))


if __name__ == "__main__":
    main()
