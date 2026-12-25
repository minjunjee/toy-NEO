"""Shared by the marks: a trained run with or without a colour beside its codes, the programs it reads off pairs, and questions asked with programs handed over by hand.

A program is a dictionary: `handed`, what the executor gets of a pair, and with a codebook `codes` (6), with colours beside them `picks` (6; 10 for none).
A question is (programs of its pairs, input, output). Its answer counts as right when every token of the true output is the likeliest after the right ones before it, which is when greedy decoding writes it.
The executor gets nothing of the demonstrations but their programs, so in their places stand pairs of one cell; `check` compares that with the ordinary pass."""
import collections, json, os, sys
from pathlib import Path
import numpy as np
sys.path[:0] = ["/home/minjun_dev/toy-NEO/scripts/arc", "/home/minjun_dev/toy-NEO/scripts/arc/colour_codes"]
import mdl_model
import torch
import torch.nn.functional as F
torch.set_num_threads(4); torch.cuda.set_per_process_memory_fraction(0.055)
RUN, CHECKPOINT, HERE = os.environ["RUN"], os.environ.get("CHECKPOINT", "tiny.pt"), Path(__file__).resolve().parent
NAME = RUN + ("" if CHECKPOINT == "tiny.pt" else "-" + CHECKPOINT.split(".")[-2])
OUT = Path(os.environ.get("OUT", HERE / "out")); OUT.mkdir(exist_ok=True)
L = json.loads(Path("/data/minjun_dev/toy-NEO/runs_mdlarc/colour_codes/lists-new.json").read_text()); OWN, NEW = L["own"], L["unseen"]          # the task's own pairs; 16 grids a task that no run of either setting was trained on
TASKS = sorted(OWN)[:int(os.environ.get("TASKS", 400))]; NAMED = json.loads((HERE / "named.json").read_text())        # the colours a rule names, its background left out, from running the hand-written solutions
NONE, CELL = 10, {"input": [[0]], "output": [[1]]}
of = lambda g: {c for row in g for c in row}  # noqa: E731
paint = lambda g, table: [[table[c] for c in row] for row in g]  # noqa: E731
both = lambda p, table: {k: paint(p[k], table) for k in ("input", "output")}  # noqa: E731
common, model, SAVED = mdl_model.load(Path(os.environ["SRC"]), Path(os.environ["PRETRAIN"]) / CHECKPOINT)
program, write = model.program, model._programmer_codes
if CHECKPOINT == "tiny.rolling.pt": NAME = f"{RUN}-epoch{SAVED['epoch']:03d}"             # the newest checkpoint of a run in training is overwritten every ten epochs; its results are not
BOOK, COLOUR = program is not None and bool(program.entries), getattr(common, "ARGUMENT", "off") != "off"
near = None
if BOOK:
    near = F.normalize(program.codes.detach().float(), dim=-1); near = (near @ near.t() >= 0.9).cpu()          # which code numbers are copies of each other


def read(pairs, most=20000):
    """The program of every pair, each read alone."""
    items, out = [dict(mdl_model.sequence(common, [p], CELL, 10 ** 6), at=i) for i, p in enumerate(pairs)], [None] * len(pairs)
    for batch in mdl_model.batches(items, most):
        kept = []
        model._programmer_codes = lambda *a, **k: (lambda got: (kept.append(got[0].detach().float().cpu()) or got))(write(*a, **k))
        got = mdl_model.forward(model, batch); model._programmer_codes = write
        for i, q in enumerate(batch):
            out[q["at"]] = dict(handed=kept[0][i], **({"codes": got["code_chosen"][i].cpu()} if BOOK else {}), **({"picks": got["code_colour"][i].cpu()} if COLOUR else {}))
    return out


def put_together(codes, picks=None):
    """[(6 codes, 6 colours)] as the programs they make; codes and picks are (n, 6)."""
    codes, picks = torch.as_tensor(codes), None if picks is None else torch.as_tensor(picks)
    with torch.no_grad():
        values = F.normalize(program.codes.float(), dim=-1)[codes.cuda()]; at_once = getattr(program, "at_once", 0)
        step = torch.einsum("psc,scw->pw", values, program.write.float())[:, None].expand(-1, at_once, -1) if at_once else values @ program.write.float()
        if COLOUR:
            colours = F.rms_norm(model.token_embedding.weight[:10].float(), (program.width,)); step = step + torch.cat((colours, torch.zeros_like(colours[:1])))[picks.cuda()]
        handed = F.rms_norm(torch.cat((program.blank.float().expand(len(codes), 1, -1), step), dim=1), (program.width,)).cpu()
    return [dict(handed=h, codes=c, **({"picks": p} if COLOUR else {})) for h, c, p in zip(handed, codes, picks if COLOUR else codes)]


def with_picks(programs, change):
    """The same codes beside other colours; change(picks of all pairs) -> new ones."""
    return put_together(torch.stack([p["codes"] for p in programs]), change(torch.stack([p["picks"] for p in programs])))


def right(questions, most=20000):
    """[(programs, input, output)] -> right or not"""
    items = [dict(mdl_model.sequence(common, [CELL] * len(p), {"input": x, "output": y}, 10 ** 6), at=i) for i, (p, x, y) in enumerate(questions)]; out = [False] * len(items)
    for batch in mdl_model.batches(items, most) if items else []:
        handed = torch.stack([p["handed"] for q in batch for p in questions[q["at"]][0]]).cuda(); model._programmer_codes = lambda *a, **k: (handed, {})
        said, at = mdl_model.forward(model, batch)["logits"].argmax(-1).cpu(), 0
        model._programmer_codes = write
        for q in batch:
            n = len(q["tokens"]); out[q["at"]] = bool((said[at + q["sep"]: at + n - 1] == q["tokens"][q["sep"] + 1:]).all()); at += n
    return out


def codes_told_apart(numbers):
    """How many of these code numbers are left when a copy (cosine 0.9 or more) counts as the same."""
    left, groups = set(numbers), 0
    while left:                                             # joined whenever one is a copy of the other
        groups, some = groups + 1, [left.pop()]
        while some: c = some.pop(); more = {d for d in left if near[c, d]}; left -= more; some += more
    return groups


def check(tasks):
    """The ordinary pass over the real demonstrations against the programs handed over by hand, put together from codes and colours where there are any: how many of the questions get another verdict."""
    ordinary, by_hand = [], []
    for t in tasks:
        programs = read(OWN[t]); programs = put_together(torch.stack([p["codes"] for p in programs]), torch.stack([p["picks"] for p in programs]) if COLOUR else None) if BOOK else programs
        for q in NEW[t][:4]:
            s = mdl_model.sequence(common, OWN[t], q, 10 ** 6)
            if len(s["tokens"]) > 12000: continue
            said = mdl_model.forward(model, [s])["logits"].argmax(-1).cpu(); ordinary.append(bool((said[s["sep"]: -1] == s["tokens"][s["sep"] + 1:]).all())); by_hand.append((programs, q["input"], q["output"]))
    return sum(a != b for a, b in zip(ordinary, right(by_hand))), len(ordinary), sum(ordinary)


def over_tasks(values, below=None, draws=2000):
    """{(task, ...): number} -> in percent, its 95% interval when the tasks are drawn again, the questions and the tasks. Tasks weigh by their questions. With `below`, the same keys, it is the ratio of the two sums."""
    each, ones = collections.defaultdict(lambda: [0.0, 0.0]), below or dict.fromkeys(values, 1.0)
    for k, v in values.items(): each[k[0]][0] += float(v); each[k[0]][1] += float(ones[k])
    table = np.array(list(each.values())).reshape(-1, 2)
    if not table[:, 1].sum(): return {"%": None, "n": len(values), "tasks": len(table)}
    drawn = table[np.random.default_rng(0).integers(0, len(table), (draws, len(table)))].sum(1); drawn = drawn[drawn[:, 1] > 0]
    return {"%": round(100 * float(table[:, 0].sum() / table[:, 1].sum()), 1), "95%": [round(100 * float(v), 1) for v in np.percentile(drawn[:, 0] / drawn[:, 1], (2.5, 97.5))], "n": len(values), "tasks": len(table)}
