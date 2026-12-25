"""Shared by the scripts of this folder: a trained run, its operations' programs, forced checks, and real greedy decoding with a program handed in.
Usage in a script: `from ex import *`, started by run.sh <run> <script> [arguments]."""
import collections, copy, itertools, json, os, pickle, random, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, "/home/minjun_dev/toy-NEO/scripts/arc")
import mdl_primitives as P
import mdl_model
from mdl_edit_list import OPERATIONS, tokens
HERE = Path(__file__).resolve().parent
SHARED, OWN_TURNS = (1, 3, 6, 7), (2, 4, 5)
CELL = [{"input": [[0]], "output": [[1]]}]                    # stands for the pair that hands an operation over; the executor does not read its grids

def group(o):
    return "exchange" if o[0] == "exchange" else "turn 2,4,5" if o[1] in OWN_TURNS else "turn 1,3,6,7"

def start(run, cpu=False, most=20000, memory=0.065, alone=True, many=None):
    """-> a namespace with the network, the lists, the rules and the operations' programs. The run's switches stand in the environment (run.sh)."""
    import torch
    W, R = Path("/data/minjun_dev/toy-NEO/arc/external/mdl_work"), Path("/data/minjun_dev/toy-NEO/runs_mdlarc")
    code, ck = W / run / "src", R / f"{run.replace('_', '-')}-d384-e330/pretrain" / os.environ.get("CKPT", "tiny.pt")
    lists = json.loads((R / "lists" / ("lists-new.json" if "rearc" in run else "lists.json")).read_text())          # the best setting was trained on the grids of lists.json
    if cpu:
        sys.path.insert(0, str(code)); P.without_a_gpu(4)
    else:
        torch.cuda.set_per_process_memory_fraction(memory)
    common, model, checkpoint = mdl_model.load(code, ck)
    if checkpoint.get("epoch") != 330 and "CKPT" not in os.environ: raise SystemExit(f"{run}: the checkpoint is of epoch {checkpoint.get('epoch')}")
    sys.path.append("/data/minjun_dev/toy-NEO/arc/external/mdlARC_neo_spliced/src")
    import output_rules as rules, spliced_programs as spliced
    e = type("E", (), {})()
    e.run, e.torch, e.common, e.model, e.rules, e.spliced, e.own, e.unseen, e.cpu = run, torch, common, model, rules, spliced, lists["own"], lists["unseen"], cpu
    e.gen = None if cpu else copy.deepcopy(model).to(torch.bfloat16).eval()      # evaluate.py casts to half precision before it decodes; the program module stays in full
    e.net = P.Network(common, model, most, not cpu)
    e.do = rules.carried_out
    e.tag = run + ("" if "CKPT" not in os.environ else "-" + os.environ["CKPT"].replace("tiny.", "").replace(".pt", ""))
    if alone:
        e.alone = P.Alone(e.net, e.own, e.unseen, spliced, many or dict(turn=16, exchange=8)); e.table = e.alone.table
    e.tasks = [t for t in sorted(e.own) if len(e.own[t]) >= 2 and sum(tokens(p[k]) for p in e.own[t] for k in ("input", "output")) <= 3600]
    return e

def prompt(e, pairs, x):
    """The tokens of a question up to the separator after the asked input, and their positions."""
    q = e.net.question(pairs, x, [[0]])
    n = q["sep"] + 1
    assert q["tokens"][n - 1] == e.common.IO_SEPARATOR_TOKEN_ID
    return q["tokens"][:n], q["places"][:n], q["pairs"]

def grid_of(e, written):
    """The grid that a decoded row spells, or None when it is no grid: rows of different length, a missing end, a token that is no colour."""
    c = e.common
    if not written or written[-1] != c.END_PAIR_TOKEN_ID: return None
    rows, row = [], []
    for t in written[:-1]:
        if t == c.NEXT_LINE_TOKEN_ID: rows.append(row); row = []
        elif 0 <= t <= 9: row.append(t)
        else: return None
    if row: rows.append(row)
    if not rows or not rows[0] or any(len(r) != len(rows[0]) for r in rows) or len(rows) > 30 or len(rows[0]) > 30: return None
    return rows

def greedy(e, questions, slots=40000, rows=256):
    """questions: dicts with "pairs", "x" and maybe "program" (pairs, 1 + iterations, width). -> [(grid or None, tokens)] in the same order. The run's own decoder writes every answer token by token.
    With a program for one operation the answer may take 40 tokens more than the grid needs in either orientation, else the full 930; an answer that has not ended by then is no grid."""
    import torch, evaluate
    made = [prompt(e, q["pairs"], q["x"]) for q in questions]
    limit = [min(930, max(tokens(q["x"]), len(q["x"][0]) * (len(q["x"]) + 1)) + 40) if "program" in q else 930 for q in questions]
    size = lambda i: len(made[i][0]) + limit[i]
    out, order = [None] * len(questions), sorted(range(len(questions)), key=lambda i: ("program" in questions[i], size(i)))
    batch, batches = [], []
    for i in order:
        if batch and (len(batch) >= rows or (len(batch) + 1) * (size(i) + 128) > slots or ("program" in questions[i]) != ("program" in questions[batch[0]])): batches.append(batch); batch = []
        batch.append(i)
    if batch: batches.append(batch)
    normal = type(e.gen)._write_codes
    for batch in batches:
        if "program" in questions[batch[0]]:
            handed = torch.cat([questions[i]["program"][: made[i][2]] for i in batch]).cuda()
            assert len(handed) == sum(made[i][2] for i in batch)
            def write(ends, handed=handed):
                if len(ends) != len(handed): raise ValueError("other number of pairs")
                return handed, {}
            e.gen._write_codes = write
        else:
            e.gen._write_codes = lambda ends: normal(e.gen, ends)
        got = evaluate.batched_greedy_generate(e.gen, [made[i][0].tolist() for i in batch], [0] * len(batch), torch.device("cuda"), max_new_tokens=max(limit[i] for i in batch),
                                               cached_positions=[made[i][1] for i in batch], temperature=0.0, speculative="auto")
        for i, whole in zip(batch, got):
            new = whole[len(made[i][0]):]
            out[i] = (grid_of(e, new), new)
    return out

def share(answers):                                             # {(task, ...): right}
    s = P.share_right(answers)
    return dict(right=s["right %"], ci=s["95% over tasks"], n=s["questions"], tasks=s["tasks"])
