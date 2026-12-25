#!/usr/bin/env python3
"""A small world whose rules paint two regions in two colours, with the tree's own network, loss, optimizer and codebook: does the pressure of carrying matter, and do marks 3 to 6 see it?

    MDLARC_NEO_... <venv>/bin/python -B two_colours.py <src> <out.json> --carry 1 [--whole] [--seed 0] [--steps 2500]

After learn.py. Grids of 4 to 7 cells a side, a rectangle on a background. Rules: paint one region in c and then another in d (eight kinds, half of the questions), paint one region in c (four kinds, a quarter),
mirror or turn upside down (a quarter). Colours are drawn anew for every task; no demonstration's or question's input shows c or d. Nothing is kept back: what is asked is what the marks of the real runs ask.
"""
import argparse, json, random, sys, time
from pathlib import Path
a = argparse.ArgumentParser(); a.add_argument("src"); a.add_argument("out"); a.add_argument("--steps", type=int, default=2500); a.add_argument("--carry", type=float, default=0.0); a.add_argument("--whole", action="store_true")
a.add_argument("--seed", type=int, default=0); a.add_argument("--batch", type=int, default=64); a = a.parse_args()
sys.path.insert(0, a.src)
import torch, torch.nn.functional as F
import common, train
from carried_programs import renamed
from tinytransformer import TinyTransformer, TinyTransformerConfig
torch.set_num_threads(4); torch.cuda.set_per_process_memory_fraction(0.05)
assert common.ARGUMENT == "colour"
REGIONS, NONE = ["shape", "background", "border", "top", "left", "corners"], 10
TWO = [(1, 0), (0, 2), (0, 3), (1, 5), (4, 3), (2, 5), (0, 4), (1, 3)]    # the second is painted over the first
ONE = [(0,), (2,), (3,), (5,)]
FREE = ["mirror", "upside down"]


def scene(rng, avoid):
    h, w = rng.randint(4, 7), rng.randint(4, 7)
    back, shape = rng.sample([c for c in range(10) if c not in avoid], 2)
    t, l = rng.randint(0, h - 2), rng.randint(0, w - 2)
    b, r = rng.randint(t + 1, min(h, t + 3)), rng.randint(l + 1, min(w, l + 3))
    return [[shape if t <= y < b and l <= x < r else back for x in range(w)] for y in range(h)], shape


def act(rule, colours, grid, shape):
    if rule == "mirror": return [row[::-1] for row in grid]
    if rule == "upside down": return grid[::-1]
    h, w = len(grid), len(grid[0]); out = [list(row) for row in grid]
    where = [lambda y, x: grid[y][x] == shape, lambda y, x: grid[y][x] != shape, lambda y, x: y in (0, h - 1) or x in (0, w - 1), lambda y, x: y == 0, lambda y, x: x == 0, lambda y, x: y in (0, h - 1) and x in (0, w - 1)]
    for r, c in zip(rule, colours):
        out = [[c if where[r](y, x) else v for x, v in enumerate(row)] for y, row in enumerate(out)]
    return out


def scenes(rng, rule, avoid, n=3):
    """Grids on which the rule shows everything it does."""
    out = []
    while len(out) < n:
        g, s = scene(rng, avoid)
        marked = act(rule, (20, 21), g, s); shown = {c for row in marked for c in row}
        if (marked != g) if isinstance(rule, str) else all(c in shown for c in (20, 21)[:len(rule)]): out.append((g, s))
    return out


def task(rng, rule, colours, grids=None): return [dict(input=g, output=act(rule, colours, g, s)) for g, s in grids or scenes(rng, rule, colours)]


def batch_of(tasks, rng, carry=0.0, whole=False):
    parts, tables = [], []
    for pairs in tasks:
        tokens, sep = common.encode_context(pairs[:-1], pairs[-1]); places = common.compute_positions_3d(tokens[None])[0]; table = list(range(11))
        if carry: tokens, table = renamed(tokens, sep, carry, rng.random(), whole)
        parts.append((tokens, sep, places)); tables.append(table)
    lengths = torch.tensor([len(p[0]) for p in parts]); cu = F.pad(lengths.cumsum(0), (1, 0)).int(); ids = torch.cat([p[0] for p in parts]); seps = torch.tensor([p[1] for p in parts], dtype=torch.int32)
    layout = common.packed_prefix_layout_for_batch(ids, cu, seps, "pair_group")
    if carry: layout["code_once_plan"]["argument_table"] = torch.tensor(tables)[layout["code_once_plan"]["pair_sequence"]]
    return dict(input_ids=ids.cuda(), example_ids=torch.zeros(len(parts), 2, dtype=torch.long).cuda(), sep_indices=seps.cuda(), positions_3d=torch.cat([p[2] for p in parts]).cuda(), cu_seqlens=cu.cuda(),
                max_seqlen=int(lengths.max()), prefix_layout=layout)


torch.manual_seed(a.seed); rng = random.Random(a.seed)
options = json.loads(Path("/data/minjun_dev/toy-NEO/arc/external/mdlARC/specs/data_squeeze/arc1_d384x6.json").read_text())["defaults"]
model = TinyTransformer(TinyTransformerConfig(d_model=128, n_heads=4, d_ff=384, n_layers=4, num_examples=1, num_task_embedding_latents=2, task_embeddings=False, FA=2, dropout=0.0, embedding_dropout=0.0,
                                              attention_dropout=0.0, n_predict=4, attention_pattern="pair_group", split_target_demo_attention=True, loop_iterations=6, loop_start_layer=1, loop_end_layer=3,
                                              loop_exit_weight=options["loop_exit_weight"])).cuda()
o = argparse.Namespace(**options); program = model.program
decay = lambda n: float(options.get(n) or 0.0)  # noqa: E731
optimizer = train._build_optimizer(o, model, torch.device("cuda"), decay("attention_weight_decay"), decay("token_embedding_weight_decay"), decay("task_embedding_weight_decay"))
full = [g["lr"] for g in optimizer.param_groups]


def draw():
    p = rng.random(); rule = rng.choice(TWO) if p < 0.5 else rng.choice(ONE) if p < 0.75 else rng.choice(FREE)
    return rule, tuple(rng.sample(range(10), 0 if isinstance(rule, str) else len(rule)))


curve, t0 = [], time.time()
for step in range(1, a.steps + 1):
    for g, lr in zip(optimizer.param_groups, full):
        g["lr"] = lr * min(1.0, step / 100, max(0.0, (a.steps - step) / (0.25 * a.steps)))
    batch = batch_of([task(rng, *draw()) for _ in range(a.batch)], rng, a.carry, a.whole)
    optimizer.zero_grad(set_to_none=True); model.train()
    with torch.autocast("cuda", torch.bfloat16): out = model(**batch)
    out["loss"].backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), options["grad_clip"])
    program.count(out["code_raw"], out["code_chosen"]); optimizer.step()
    if step % 100 == 0 and step < 0.8 * a.steps: program.restart(out["code_raw"])
    if step % 250 == 0 or step == 1:
        curve.append(dict(step=step, loss=round(float(out["output_loss"]), 4), seconds=round(time.time() - t0), colours=program.report_arguments(out["code_colour"], out["code_sequence"]))); print(curve[-1], flush=True)
model.eval(); rng = random.Random(10 ** 6 + a.seed); write = model._write_codes


def forward(tasks, reads=None, carry=0.0):
    batch = batch_of(tasks, rng, carry)
    if reads is not None: model._write_codes = lambda ends, *more: (reads, {"code_raw": None})
    try:
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16): out = model(**batch)
    finally: model._write_codes = write
    said, right = out["logits"].argmax(-1), []
    for b, e, s in zip(batch["cu_seqlens"].tolist(), batch["cu_seqlens"].tolist()[1:], batch["sep_indices"].tolist()): right.append(bool((said[b + s: e - 1] == batch["input_ids"][b + s + 1: e]).all()))
    return right, out


def reads_of(codes, picks):
    """The vectors the executor is handed for these codes and colours."""
    with torch.no_grad():
        colours = torch.cat((F.rms_norm(model.token_embedding.weight[:10].float(), (128,)), torch.zeros(1, 128).cuda()))
        step = F.normalize(program.codes.float(), dim=-1)[codes] @ program.write + colours[picks]
        return F.rms_norm(torch.cat((program.blank.expand(len(codes), 1, 128), step), dim=1), (128,))


of = lambda new, before: [x for x, y in zip(new, before) if y]            # only the questions that were right before  # noqa: E731
share = lambda v: round(100 * sum(v) / max(len(v), 1), 1)  # noqa: E731
N, result = 60, dict(vars(a), format=common.GROUP_SEQUENCE_FORMAT, curve=curve, seconds=round(time.time() - t0))
near = F.normalize(program.codes.float(), dim=-1); near = near @ near.t() >= 0.9
for name, rules in dict(two=TWO, one=ONE).items():
    got, first, second = {k: [] for k in ("right", "carried", "exchanged", "changed", "stay", "stay_near", "stay_by_chance", "named")}, [], []
    for rule in rules:
        c = [tuple(rng.sample(range(10), 3)) for _ in range(N)]; grids = [scenes(rng, rule, k) for k in c]
        tasks = [task(rng, rule, k[:len(rule)], g) for k, g in zip(c, grids)]
        ok, out = forward(tasks); got["right"] += ok; codes, picks = out["code_chosen"], out["code_colour"]
        got["carried"] += of(forward(tasks, carry=1.0)[0], ok)          # the demonstrations read in another colouring, the colours translated
        pair_c = torch.tensor(c).cuda().repeat_interleave(2, 0)[:, None]; got["named"] += [bool(all((p == k).any() for k in q[0][:len(rule)])) for p, q in zip(picks, pair_c)]
        names = torch.arange(11).repeat(len(codes), 1).cuda(); at = torch.arange(len(codes))
        if len(rule) == 2:                                              # the two exchanged by hand
            table = names.clone(); table[at, pair_c[:, 0, 0]] = pair_c[:, 0, 1]; table[at, pair_c[:, 0, 1]] = pair_c[:, 0, 0]
            got["exchanged"] += of(forward([task(rng, rule, (k[1], k[0]), g) for k, g in zip(c, grids)], reads_of(codes, table.gather(1, picks)))[0], ok)
        other = [task(rng, rule, (k[2], *k[1:])[:len(rule)], g) for k, g in zip(c, grids)]      # the first painted colour is another one
        table = names.clone(); table[at, pair_c[:, 0, 0]] = pair_c[:, 0, 2]; got["changed"] += of(forward(other, reads_of(codes, table.gather(1, picks)))[0], ok)
        theirs = forward(other)[1]["code_chosen"]; got["stay"] += (codes == theirs).float().mean(1).tolist(); got["stay_near"] += near[codes, theirs].float().mean(1).tolist(); first.append(codes); second.append(theirs)
    first, second = torch.cat(first), torch.cat(second); got["stay_by_chance"] = near[first[torch.randperm(len(first))], second].float().mean(1).tolist()      # any two tasks of the kind
    result[name] = {k: share(v) for k, v in got.items() if v}
got = {k: [] for k in ("right", "no colour", "another task's colours")}
for rule in FREE:
    tasks = [task(rng, rule, ()) for _ in range(N * 2)]; ok, out = forward(tasks); got["right"] += ok
    foreign = forward([task(rng, *(lambda r: (r, tuple(rng.sample(range(10), 2))))(rng.choice(TWO))) for _ in range(N * 2)])[1]["code_colour"]
    got["no colour"] += of(forward(tasks, reads_of(out["code_chosen"], torch.full_like(out["code_colour"], NONE)))[0], ok); got["another task's colours"] += of(forward(tasks, reads_of(out["code_chosen"], foreign))[0], ok)
result["none"] = {k: share(v) for k, v in got.items()}
result["questions"] = dict(two=N * len(TWO), one=N * len(ONE), none=2 * N * len(FREE))
Path(a.out).write_text(json.dumps(result, indent=1)); print(json.dumps({k: result[k] for k in ("two", "one", "none", "seconds")}), f"{torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GiB")
