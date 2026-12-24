#!/usr/bin/env python3
"""A language model's attention over the operation vocabulary, per task: which operations it expects the task needs.

For each task the model sees the demonstrations and the operation list (as scripts/arc/typed_llm.py shows them) and names up to
--top operation ids, most likely first; --samples answers are pooled by votes (then by best rank). The learned programmer's search
can then raise those operations (typed_think.py search --hints). Nothing here executes. With --recall, for the validation tasks
whose own plan is in the vocabulary, the share of the plan's operations among the hints is reported.

    python scripts/arc/typed_llm_hints.py --url http://127.0.0.1:8822/v1 --model qwen3.5-9b --out runs/llm_probe/hints_val_q35_9b.json --recall
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import typed_llm as L  # noqa: E402
import typed_steps  # noqa: E402
import typed_think as T  # noqa: E402
from typed_steps import PAD, S  # noqa: E402

PROGRAM_ASK = ("\n\nWrite the whole program. Think briefly, then give a JSON list of steps on the last line; step k makes"
               " register r{k} (r0 is the input), and the last step must make the output grid.")   # the one-shot ask of typed_llm.py / typed_llm_sft.py

ASK = """Look at the demonstrations and think about how the output is made from the input. Then list the operations (by ID from the list) that a program solving this puzzle would most likely use, in any of its steps, most likely first, at most {top}. Give the answer as a JSON list of integers on the last line."""


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--url", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--run", type=Path, default=Path("runs/think_ei_r1"))
    p.add_argument("--arc", type=Path, default=Path("data/arc/arc_training_30.npz"))
    p.add_argument("--dsl", type=Path, default=Path("/data/minjun_dev/toy-NEO/arc/re-arc"))
    p.add_argument("--split", choices=("validation", "evaluation"), default="validation")
    p.add_argument("--vocab", choices=("all", "shared"), default="shared")
    p.add_argument("--samples", type=int, default=4)
    p.add_argument("--top", type=int, default=30)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--max-tokens", type=int, default=6000)
    p.add_argument("--no-think", action="store_true")
    p.add_argument("--threads", type=int, default=32)
    p.add_argument("--recall", action="store_true")
    p.add_argument("--ask", choices=("operations", "program"), default="operations",
                   help="program: ask for whole programs (the one-shot ask a fine-tuned model was taught) and pool the operations they use")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    saved = torch.load(args.run / "programmer.pt", map_location="cpu")
    steps_file = Path(saved["steps_file"])
    ops, op_type, index, tasks_of, rnames = T.op_index(steps_file)
    sigs = [T.signature(o) for o in ops]
    held = {rnames.index(n) for n in saved["validation"] if n in rnames}
    allowed = np.array([not (tasks_of[o] and tasks_of[o] <= held and args.split != "evaluation") and not (args.vocab == "shared" and len(tasks_of[o]) < 2)
                        for o in range(len(ops))])
    vocab = L.vocabulary(ops, op_type, sigs, allowed)
    with np.load(args.arc) as f:
        arc = {k: f[k] for k in f.files}
    names = [str(n) for n in arc["names"]]
    if args.split == "validation":
        wanted = saved["validation"]
    else:
        wanted = [n for t, n in enumerate(names) if all(((g != PAD).any(axis=2).sum(axis=1).max() <= S) and ((g != PAD).any(axis=1).sum(axis=1).max() <= S)
                                                         for g in [arc[f"{k}_{io}"][arc[f"{k}_task"] == t] for k in ("demo", "test") for io in ("inputs", "outputs")])]
    tasks = []
    for name in wanted:
        t = names.index(name)
        di, do = list(arc["demo_inputs"][arc["demo_task"] == t][:, :S, :S]), list(arc["demo_outputs"][arc["demo_task"] == t][:, :S, :S])
        tasks.append(L.Task(name, di, do, [], [], False))
    llm = L.LLM(args.url, args.model, args.temperature, args.max_tokens, think=not args.no_think)
    head = L.SYSTEM + "\n\nOperations (ID: text):\n" + vocab

    def one(job):
        k, s = job
        user = L.demos_text(tasks[k]) + (PROGRAM_ASK if args.ask == "program" else "\n\n" + ASK.format(top=args.top))
        reply = llm([{"role": "system", "content": head}, {"role": "user", "content": user}], 1000 + s)
        got = L.parse_json(reply, True)
        ids = []
        if isinstance(got, list):
            for x in got:
                try:
                    o = int(x["op"]) if args.ask == "program" else int(x)
                except Exception:
                    continue
                if 0 <= o < len(ops) and allowed[o] and o not in ids:
                    ids.append(o)
        return k, ids[: args.top]

    votes = defaultdict(lambda: defaultdict(float))
    with ThreadPoolExecutor(args.threads) as pool:
        for k, ids in pool.map(one, [(k, s) for k in range(len(tasks)) for s in range(args.samples)]):
            for r, o in enumerate(ids):
                votes[k][o] += 1.0 + 0.01 * (args.top - r)          # votes first, then the best rank
    hints = {tasks[k].name: [o for o, _ in sorted(votes[k].items(), key=lambda kv: -kv[1])] for k in range(len(tasks))}
    out = {"model": args.model, "ask": args.ask, "samples": args.samples, "top": args.top, "vocabulary": args.vocab, "split": args.split,
           "llm calls": llm.calls, "llm calls refused": getattr(llm, "failed", 0), "hints": hints}
    if args.recall and args.split == "validation":
        import typed_chain_b
        T.load_programs(args.dsl); typed_steps.SOURCE["name_of"] = names
        rec = {}
        for name in wanted:
            t = names.index(name)
            i = int(np.flatnonzero(arc["demo_task"] == t)[0])
            tup = lambda a: tuple(tuple(int(c) for c in r if c != PAD) for r in a if (r != PAD).any())  # noqa: E731
            pp = typed_chain_b.plan_pair((t, "demo", i, tup(arc["demo_inputs"][i]), tup(arc["demo_outputs"][i])))
            acts = T.to_actions(pp[4], index) if pp[3] == "ok" else None
            if acts is None or not all(a["op"] < 0 or bool(allowed[a["op"]]) for a in acts):
                continue
            need = sorted({a["op"] for a in acts if a["op"] >= 0})
            h = hints[name]
            rec[name] = {"plan operations": len(need), "in the hints": sum(o in h for o in need),
                         "ranks in the hints": [h.index(o) if o in h else None for o in need]}
        out["recall on own plans"] = rec
        tot = sum(r["plan operations"] for r in rec.values()); hit = sum(r["in the hints"] for r in rec.values())
        out["recall"] = {"tasks": len(rec), "plan operations": tot, "in the hints": hit, "hint list length, mean": float(np.mean([len(v) for v in hints.values()]))}
        print(json.dumps(out["recall"]), flush=True)
        for n, r in rec.items():
            print(n, json.dumps(r), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
