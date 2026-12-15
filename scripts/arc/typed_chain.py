#!/usr/bin/env python3
"""Stage 2 of the typed state (docs/reports/2026-12-16-arc-typed-state-design.md): the ceiling. Every ARC training task's solution
program is run on its own demonstration and test pairs with the learned step model doing every step, each step reading the model's
own outputs of earlier steps, and the last grid is compared with the task's output.

A pair is traced as scripts/arc/typed_steps.py traces re-ARC examples. The steps the returned grid depends on are kept, in program
order; a pair is encodable when the program runs, its input and output fit 16 by 16, every one of those steps fits the encoding
(two values of a kind, values in range) and its operation is one the model was trained on. Then the steps run in waves across all
pairs: wave k runs every pair's k-th step on the values the model made before.

Reported, over the tasks with a solution program:
  encodable           every demonstration and test pair is encodable
  chain, demos        the model's chain reproduces every demonstration output (the design's stage-2 count)
  chain, all pairs    and every test output
  every step alone    every step of every pair is right when it reads the true values (no error carried along)
and the encodable tasks split by whether they use an operation that only one re-ARC task has.

    python scripts/arc/typed_chain.py --steps data/arc/typed_steps16_v2.npz --run runs/typed_exec_v2_s0
"""
from __future__ import annotations

import argparse
import ast
import json
import sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import typed_steps  # noqa: E402
from typed_executor import TypedExecutor  # noqa: E402
from typed_steps import EMPTY, PAD, S, encode_step, grid_array, run_program  # noqa: E402


def trace_pair(job):
    """(task, kind, index, status, steps, input array, output array). A step is (var, type, operation, slots, true out arrays)."""
    t, kind, i, grid, out = job
    head = (t, kind, i)
    a_in, a_out = grid_array(grid), grid_array(out)
    if a_in is None or a_out is None:
        return (*head, "larger than 16", None, None, None)
    run = run_program(typed_steps.SOURCE["name_of"][t], grid)
    if run is None:
        return (*head, "program raises", None, None, None)
    kinds, made, values, order, ret = run
    if ret is None or kinds.get(ret) != "grid" or values[ret] != out:
        return (*head, "program output differs", None, None, None)
    needed, todo = set(), [ret]
    encoded = {}
    while todo:
        v = todo.pop()
        if v in needed or v == "I":
            continue
        needed.add(v)
        try:
            step = encode_step(v, kinds, made, values)
        except Exception:
            step = None
        if step is None:
            return (*head, "a step does not fit", None, None, None)
        encoded[v] = step
        todo.extend(u for k in ("grid", "cells", "small") for u in step[2][k])
    steps = [(v, encoded[v][0], encoded[v][1], encoded[v][2], encoded[v][6:]) for v in order if v in needed]
    if not steps:
        return (*head, "returns its input", None, None, None)
    return (*head, "ok", steps, a_in, a_out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--steps", type=Path, required=True, help="the step file the model was trained on, for its operation list")
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--dsl", type=Path, default=Path("/data/minjun_dev/toy-NEO/arc/re-arc"))
    parser.add_argument("--arc", type=Path, default=Path("data/arc/arc_training_30.npz"))
    parser.add_argument("--processes", type=int, default=128)
    args = parser.parse_args()
    text = (args.dsl / "verifiers.py").read_text()
    typed_steps.SOURCE["dsl"] = (args.dsl / "dsl.py").read_text()
    typed_steps.SOURCE["programs"] = {node.name[7:]: ast.get_source_segment(text, node) for node in ast.parse(text).body if isinstance(node, ast.FunctionDef) and node.name.startswith("verify_")}
    with np.load(args.arc) as f:
        arc = {k: f[k] for k in f.files}
    names = [str(n) for n in arc["names"]]
    typed_steps.SOURCE["name_of"] = names
    with_program = [t for t, n in enumerate(names) if n in typed_steps.SOURCE["programs"]]

    def as_tuple(a):
        rows = [r for r in a if (r != PAD).any()]
        return tuple(tuple(int(c) for c in r if c != PAD) for r in rows)

    jobs, programmed = [], set(with_program)
    for kind in ("demo", "test"):
        for i, t in enumerate(arc[f"{kind}_task"]):
            if int(t) in programmed:
                jobs.append((int(t), kind, i, as_tuple(arc[f"{kind}_inputs"][i]), as_tuple(arc[f"{kind}_outputs"][i])))
    with Pool(args.processes) as pool:
        pairs = pool.map(trace_pair, jobs, chunksize=4)

    with np.load(args.steps) as f:
        ops = [str(o) for o in f["ops"]]
        op_task = defaultdict(set)
        for o, t in zip(f["op"], f["task"]):
            op_task[int(o)].add(int(t))
    index = {o: k for k, o in enumerate(ops)}
    status = defaultdict(int)
    ready = []
    for p in pairs:
        st = p[3]
        if st == "ok" and any(s[2] not in index for s in p[4]):
            st = "operation not trained"
        status[st] += 1
        if st == "ok":
            ready.append(p)

    device = torch.device("cuda")
    saved = torch.load(args.run / "executor.pt", map_location=device)
    model = TypedExecutor(saved["ops"], saved["d"], saved["layers"]).to(device)
    model.load_state_dict(saved["state"]); model.eval()

    @torch.no_grad()
    def run_steps(batch):
        """batch: list of (type, op index, grids, masks, smalls); returns the chosen head's argmax per row."""
        outs = []
        for s in range(0, len(batch), 1024):
            part = batch[s: s + 1024]
            g = torch.tensor(np.stack([b[2] for b in part]), device=device).long()
            m = torch.tensor(np.stack([b[3] for b in part]), device=device).long()
            sm = torch.tensor(np.stack([b[4] for b in part]), device=device).long()
            op = torch.tensor([b[1] for b in part], device=device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lg, lm, ls = model(g, m, sm, op)
            lg, lm, ls = lg.argmax(-1).view(-1, S, S).cpu().numpy(), lm.argmax(-1).view(-1, S, S).cpu().numpy(), ls.argmax(-1).cpu().numpy()
            for r, b in enumerate(part):
                outs.append(lg[r].astype(np.uint8) if b[0] == 2 else lm[r].astype(np.uint8) if b[0] == 0 else ls[r].astype(np.uint8))
        return outs

    def inputs(step, value_of):
        grids = np.full((2, S, S), PAD, dtype=np.uint8); masks = np.zeros((2, S, S), dtype=np.uint8); smalls = np.full((2, 2), EMPTY, dtype=np.uint8)
        slots = step[3]
        for i, u in enumerate(slots["grid"]):
            grids[i] = value_of(u)
        for i, u in enumerate(slots["cells"]):
            masks[i] = value_of(u)
        for i, u in enumerate(slots["small"]):
            smalls[i] = value_of(u)
        return grids, masks, smalls

    def true_out(step):
        return step[4][0] if step[1] == 2 else step[4][1] if step[1] == 0 else step[4][2]

    # every step alone, reading true values
    alone = []
    for p in ready:
        truth = {s[0]: true_out(s) for s in p[4]}
        truth["I"] = p[5]
        for s in p[4]:
            alone.append((s[1], index[s[2]], *inputs(s, truth.__getitem__)))
    got = run_steps(alone)
    k = 0
    alone_right = []
    for p in ready:
        ok = True
        for s in p[4]:
            ok &= bool((got[k] == true_out(s)).all()); k += 1
        alone_right.append(ok)

    # the chain, in waves
    made = [{"I": p[5]} for p in ready]
    for wave in range(max((len(p[4]) for p in ready), default=0)):
        rows, batch = [], []
        for r, p in enumerate(ready):
            if wave < len(p[4]):
                s = p[4][wave]
                rows.append(r); batch.append((s[1], index[s[2]], *inputs(s, made[r].__getitem__)))
        for r, out in zip(rows, run_steps(batch)):
            made[r][ready[r][4][wave][0]] = out
    chain_right = [bool((made[r][p[4][-1][0]] == p[6]).all()) for r, p in enumerate(ready)]

    per_task = defaultdict(lambda: {"pairs": 0, "ok": 0, "demo": [], "test": [], "alone": [], "ops": set()})
    for p in pairs:
        per_task[p[0]]["pairs"] += 1
    for r, p in enumerate(ready):
        d = per_task[p[0]]
        d["ok"] += 1; d[p[1]].append(chain_right[r]); d["alone"].append(alone_right[r]); d["ops"].update(index[s[2]] for s in p[4])
    encodable = [t for t in with_program if per_task[t]["pairs"] and per_task[t]["ok"] == per_task[t]["pairs"]]

    def count(ts):
        return {"tasks": len(ts), "chain, demos": sum(all(per_task[t]["demo"]) for t in ts), "chain, all pairs": sum(all(per_task[t]["demo"]) and all(per_task[t]["test"]) for t in ts),
                "every step alone": sum(all(per_task[t]["alone"]) for t in ts)}

    single = [t for t in encodable if any(len(op_task[o]) == 1 for o in per_task[t]["ops"])]
    shared = [t for t in encodable if t not in single]
    steps_per_task = [np.mean([len(p[4]) for p in ready if p[0] == t]) for t in encodable]
    result = {
        "tasks with a solution program": len(with_program), "pairs by status": dict(status),
        "encodable tasks": count(encodable), "encodable, every operation used by two or more re-ARC tasks": count(shared),
        "encodable, some operation used by one re-ARC task": count(single),
        "steps a pair, encodable tasks: median, max": [float(np.median(steps_per_task)) if steps_per_task else 0, float(max(steps_per_task)) if steps_per_task else 0],
        "chain, demos, share of 400 %": round(100 * count(encodable)["chain, demos"] / 400, 2),
    }
    print(json.dumps(result, indent=1))
    (args.run / "gate2.json").write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
