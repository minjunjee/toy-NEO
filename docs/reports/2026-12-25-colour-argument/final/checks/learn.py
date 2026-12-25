#!/usr/bin/env python3
"""A small world with the tree's own network, loss, optimizer and codebook: "do act a in colour c", with colours kept back.

    MDLARC_NEO_... <venv>/bin/python -B learn.py <src> <out.json> [--steps 3000] [--carry 1] [--sharp 5] [--seed 0]

Tasks, two demonstrations and a question on grids of 4 to 7 cells a side: a rectangle of one colour on a background of another; paint the rectangle, the background, the border, the top row, the
left column or the corners in colour c, or, without a colour, mirror the grid or turn it upside down. The question's input never shows c.
Kept back in every question that is trained on: colour 9 is never painted by any act, and each act is never asked with two more colours. The carry share is taken from the switch or --carry.
"""
import argparse, copy, json, os, random, sys, time
from pathlib import Path
a = argparse.ArgumentParser(); a.add_argument("src"); a.add_argument("out"); a.add_argument("--steps", type=int, default=3000); a.add_argument("--carry", type=float, default=0.0)
a.add_argument("--sharp", type=float, default=5.0); a.add_argument("--seed", type=int, default=0); a.add_argument("--batch", type=int, default=64); a.add_argument("--lr", type=float, default=1.0); a = a.parse_args()
sys.path.insert(0, a.src)
import torch, torch.nn.functional as F
import common, neo_program, train
from tinytransformer import TinyTransformer, TinyTransformerConfig
torch.set_num_threads(4); torch.cuda.set_per_process_memory_fraction(0.05)
ARGUMENT = getattr(common, "ARGUMENT", "off") != "off"
if ARGUMENT:
    from carried_programs import renamed
    neo_program.SHARP = a.sharp
ACTS = ["shape", "background", "border", "top", "left", "corners", "mirror", "upside down"]
BACK = {k: {(3 * k) % 9, (3 * k + 4) % 9} for k in range(6)}             # besides colour 9


def scene(rng, avoid):
    h, w = rng.randint(4, 7), rng.randint(4, 7)
    back, shape = rng.sample([c for c in range(10) if c != avoid], 2)
    t, l = rng.randint(0, h - 2), rng.randint(0, w - 2)
    b, r = rng.randint(t + 1, min(h, t + 3)), rng.randint(l + 1, min(w, l + 3))
    return [[shape if t <= y < b and l <= x < r else back for x in range(w)] for y in range(h)], shape


def act(k, c, grid, shape):
    h, w = len(grid), len(grid[0])
    where = [lambda y, x: grid[y][x] == shape, lambda y, x: grid[y][x] != shape, lambda y, x: y in (0, h - 1) or x in (0, w - 1), lambda y, x: y == 0, lambda y, x: x == 0,
             lambda y, x: y in (0, h - 1) and x in (0, w - 1)]
    if k == 6: return [row[::-1] for row in grid]
    if k == 7: return grid[::-1]
    return [[c if where[k](y, x) else v for x, v in enumerate(row)] for y, row in enumerate(grid)]


def task(rng, k, c, n=3):
    return [dict(input=g, output=act(k, c, g, s)) for g, s in (scene(rng, c) for _ in range(n))]


def batch_of(tasks, rng, carry=0.0):
    parts, tables, sums = [], [], 0
    for pairs in tasks:
        tokens, sep = common.encode_context(pairs[:-1], pairs[-1])
        places = common.compute_positions_3d(tokens[None])[0]
        table = list(range(11))
        if carry: tokens, table = renamed(tokens, sep, carry, rng.random())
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
asked = [(k, c) for k in range(6) for c in range(9) if c not in BACK[k]]
draw = lambda: (rng.randrange(6, 8), rng.randrange(10)) if rng.random() < 0.25 else rng.choice(asked)  # noqa: E731
curve, t0, picks_seen = [], time.time(), []
for step in range(1, a.steps + 1):
    for g, lr in zip(optimizer.param_groups, full):
        g["lr"] = a.lr * lr * min(1.0, step / 100, max(0.0, (a.steps - step) / (0.25 * a.steps)))
    batch = batch_of([task(rng, *draw()) for _ in range(a.batch)], rng, a.carry)
    optimizer.zero_grad(set_to_none=True); model.train()
    with torch.autocast("cuda", torch.bfloat16): out = model(**batch)
    out["loss"].backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), options["grad_clip"]); 
    counts = program.count(out["code_raw"], out.get("code_chosen")); optimizer.step()
    if step % 100 == 0 and step < 0.8 * a.steps: program.restart(out["code_raw"])
    if step % 250 == 0 or step == 1:
        line = dict(step=step, loss=round(float(out["output_loss"]), 4), code_loss=round(float(out["code_loss"]), 4), seconds=round(time.time() - t0))
        if ARGUMENT:
            line["arguments"] = program.report_arguments(out["code_colour"], out["code_sequence"])
        curve.append(line); print(line, flush=True)
model.eval()
rng = random.Random(10 ** 6 + a.seed)
write = model._write_codes


def forward(tasks, reads=None):
    batch = batch_of(tasks, rng)
    if reads is not None: model._write_codes = lambda ends, *more: (reads, {"code_raw": None})
    try:
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16): out = model(**batch)
    finally:
        model._write_codes = write
    right, cu, seps = [], batch["cu_seqlens"].tolist(), batch["sep_indices"].tolist()
    said = out["logits"].argmax(-1)
    for b, e, s in zip(cu[:-1], cu[1:], seps): right.append(bool((said[b + s: e - 1] == batch["input_ids"][b + s + 1: e]).all()))
    return right, out


def reads_of(codes, picks):
    """The vectors the executor is handed for these codes and colours."""
    with torch.no_grad():
        step = F.normalize(program.codes.float(), dim=-1)[codes] @ program.write
        if ARGUMENT:
            colours = torch.cat((F.rms_norm(model.token_embedding.weight[:10].float(), (128,)), torch.zeros(1, 128).cuda())); step = step + colours[picks]
        return F.rms_norm(torch.cat((program.blank.expand(len(codes), 1, 128), step), dim=1), (128,))


share = lambda v: round(sum(v) / max(len(v), 1), 4)  # noqa: E731
N = 40
result = dict(vars(a), format=common.GROUP_SEQUENCE_FORMAT, price=getattr(common, "ARGUMENT_PRICE", None), curve=curve, seconds=round(time.time() - t0), questions_a_kind=N)
back = [(k, c) for k in range(6) for c in sorted(BACK[k])]; nine = [(k, 9) for k in range(6)]
right = {}
for name, kinds in dict(asked=asked, pair_kept_back=back, colour_kept_back=nine, without_a_colour=[(6, 0), (7, 0)]).items():
    right[name] = [r for kind in kinds for r in forward([task(rng, *kind) for _ in range(N)])[0]]
    result["right_" + name] = share(right[name])
# the same grids, the act the same, painted in another colour
stay, whole, stay_by_place, named, swapped, swapped_third, crossed, crossed_base, silent = [], [], [], [], [], [], [], [], []
for k in range(6):
    cs = [c for c in range(9) if c not in BACK[k]]
    for c in cs:
        d = rng.choice([x for x in cs if x != c])
        first, second = [], []
        while len(first) < N:
            grids = [scene(rng, c) for _ in range(3)]
            if any(d in row for g, _ in grids for row in g): continue
            first.append([dict(input=g, output=act(k, c, g, s)) for g, s in grids]); second.append([dict(input=g, output=act(k, d, g, s)) for g, s in grids])
        r1, o1 = forward(first); r2, o2 = forward(second)
        same = o1["code_chosen"] == o2["code_chosen"]
        stay += same.float().mean(1).tolist(); whole += same.all(1).tolist(); stay_by_place.append(same.float().mean(0).tolist())
        if ARGUMENT:
            p1, p2 = o1["code_colour"], o2["code_colour"]
            named += ((p1 == c).any(1)).tolist(); silent += (p1 == 10).float().mean(1).tolist()
            r, _ = forward(second, reads_of(o1["code_chosen"], torch.where(p1 == c, d, p1))); swapped += [x for x, y in zip(r, r1) if y]          # only the colour is changed by hand
            r, _ = forward(second, reads_of(o1["code_chosen"], p2)); crossed += [x for x, y in zip(r, r2) if y]                                 # codes of one task, colours of the other
        r, _ = forward(second, reads_of(o1["code_chosen"], o2["code_colour"] if ARGUMENT else None)) if not ARGUMENT else (r2, None); crossed_base += r
result.update(codes_that_stay=share(stay), programs_that_stay=share(whole), codes_that_stay_by_place=[round(sum(v) / len(v), 3) for v in zip(*stay_by_place)])
if ARGUMENT:
    result.update(names_the_painted_colour=share(named), places_that_name_none=share(silent), colour_changed_by_hand=share(swapped), codes_of_one_colours_of_the_other=share(crossed), questions_changed=len(swapped))
Path(a.out).write_text(json.dumps(result, indent=1))
print(json.dumps({k: v for k, v in result.items() if k != "curve"}), f"{torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GiB")
