#!/usr/bin/env python3
"""A small world whose rules have two parts and a colour: turn the grid, then paint a region in colour c. Does carrying a program between two recolourings also make the ACT out of shared parts?

    MDLARC_NEO_... <venv>/bin/python -B world.py <src> <out> --carry 1 --seed 0

After tree/checks/learn.py: the tree's own network, loss, optimizer and codebook at width 128. Colour 9 is never painted in a question, three pairs of turn and region are never asked.
"""
import argparse, json, os, random, sys, time
from pathlib import Path
a = argparse.ArgumentParser(); a.add_argument("src"); a.add_argument("out"); a.add_argument("--steps", type=int, default=2500); a.add_argument("--carry", type=float, default=0.0)
a.add_argument("--seed", type=int, default=0); a.add_argument("--batch", type=int, default=64); a = a.parse_args()
sys.path.insert(0, a.src)
import torch, torch.nn.functional as F
import common, train
from tinytransformer import TinyTransformer, TinyTransformerConfig
torch.set_num_threads(4); torch.cuda.set_per_process_memory_fraction(0.05)
ARGUMENT = getattr(common, "ARGUMENT", "off") != "off"
if ARGUMENT: from carried_programs import renamed
TURNS, REGIONS = ["", "mirror", "upside down"], ["shape", "background", "border", "top", "left", "corners"]
KEPT = [(1, 2), (2, 4), (1, 5)]                                          # mirror + border, upside down + left, mirror + corners
RULES = [(t, r) for t in range(3) for r in range(6) if (t, r) not in KEPT]
TURN_ONLY = [(1, None), (2, None)]


def scene(rng, avoid):
    h, w = rng.randint(4, 7), rng.randint(4, 7)
    back, shape = rng.sample([c for c in range(10) if c != avoid], 2)
    t, l = rng.randint(0, h - 2), rng.randint(0, w - 2)
    b, r = rng.randint(t + 1, min(h, t + 3)), rng.randint(l + 1, min(w, l + 3))
    return [[shape if t <= y < b and l <= x < r else back for x in range(w)] for y in range(h)], shape


def act(rule, c, grid, shape):
    t, r = rule
    grid = [row[::-1] for row in grid] if t == 1 else grid[::-1] if t == 2 else grid
    if r is None: return [list(row) for row in grid]
    h, w = len(grid), len(grid[0])
    where = [lambda y, x: grid[y][x] == shape, lambda y, x: grid[y][x] != shape, lambda y, x: y in (0, h - 1) or x in (0, w - 1), lambda y, x: y == 0, lambda y, x: x == 0,
             lambda y, x: y in (0, h - 1) and x in (0, w - 1)][r]
    return [[c if where(y, x) else v for x, v in enumerate(row)] for y, row in enumerate(grid)]


def scenes(rng, avoid, n=3):
    """Grids on which every turn shows."""
    out = []
    while len(out) < n:
        g, s = scene(rng, avoid)
        if g != g[::-1] and g != [row[::-1] for row in g]: out.append((g, s))
    return out


def task(rng, rule, c): return [dict(input=g, output=act(rule, c, g, s)) for g, s in scenes(rng, c)]


def batch_of(tasks, rng, carry=0.0):
    parts, tables = [], []
    for pairs in tasks:
        tokens, sep = common.encode_context(pairs[:-1], pairs[-1]); places = common.compute_positions_3d(tokens[None])[0]; table = list(range(11))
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
draw = lambda: (rng.choice(TURN_ONLY), rng.randrange(10)) if rng.random() < 0.12 else (rng.choice(RULES), rng.randrange(9))  # noqa: E731
weights, t0 = Path(a.out + ".pt"), time.time()
if weights.exists(): model.load_state_dict(torch.load(weights))
else:
    for step in range(1, a.steps + 1):
        for g, lr in zip(optimizer.param_groups, full): g["lr"] = lr * min(1.0, step / 100, max(0.0, (a.steps - step) / (0.25 * a.steps)))
        batch = batch_of([task(rng, *draw()) for _ in range(a.batch)], rng, a.carry)
        optimizer.zero_grad(set_to_none=True); model.train()
        with torch.autocast("cuda", torch.bfloat16): out = model(**batch)
        out["loss"].backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), options["grad_clip"]); program.count(out["code_raw"], out.get("code_chosen")); optimizer.step()
        if step % 100 == 0 and step < 0.8 * a.steps: program.restart(out["code_raw"])
        if step % 250 == 0: print(dict(step=step, loss=round(float(out["output_loss"]), 4), seconds=round(time.time() - t0), picks=program.report_arguments(out["code_colour"], out["code_sequence"]) if ARGUMENT else ""), flush=True)
    torch.save(model.state_dict(), weights)
model.eval(); rng = random.Random(10 ** 6 + a.seed); write = model._write_codes; NONE = 10


def forward(tasks, reads=None):
    batch = batch_of(tasks, rng)
    if reads is not None: model._write_codes = lambda ends, *more: (reads, {"code_raw": None})
    try:
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16): out = model(**batch)
    finally: model._write_codes = write
    said, cu, seps = out["logits"].argmax(-1), batch["cu_seqlens"].tolist(), batch["sep_indices"].tolist()
    return [bool((said[b + s: e - 1] == batch["input_ids"][b + s + 1: e]).all()) for b, e, s in zip(cu[:-1], cu[1:], seps)], out


def reads_of(codes, picks):
    with torch.no_grad():
        step = F.normalize(program.codes.float(), dim=-1)[codes] @ program.write
        if ARGUMENT: step = step + torch.cat((F.rms_norm(model.token_embedding.weight[:10].float(), (128,)), torch.zeros(1, 128).cuda()))[picks]
        return F.rms_norm(torch.cat((program.blank.expand(len(codes), 1, 128), step), dim=1), (128,))


share = lambda v: round(100 * sum(map(float, v)) / max(len(v), 1), 1)  # noqa: E731
N = 40; result = dict(vars(a), seconds=round(time.time() - t0), questions=N)
name = lambda rule: (TURNS[rule[0]] + " " + ("" if rule[1] is None else REGIONS[rule[1]])).strip()  # noqa: E731


def many(rule, colours):
    """N tasks of a rule: right or not, the codes and the picks of their two demonstrations (N, 2, 6), and the tasks and colours."""
    cs = [rng.choice(colours) for _ in range(N)]; tasks = [task(rng, rule, c) for c in cs]; ok, out = forward(tasks)
    return ok, out["code_chosen"].view(N, 2, 6), out["code_colour"].view(N, 2, 6) if ARGUMENT else None, tasks, cs


W = {r: many(r, range(9)) for r in RULES + KEPT + TURN_ONLY}
result["right, trained rules"] = share([x for r in RULES for x in W[r][0]]); result["right, turn only"] = share([x for r in TURN_ONLY for x in W[r][0]])
result["right, colour 9"] = share([x for r in RULES for x in many(r, [9])[0]]); result["right, rules kept back, own program"] = {name(r): share(W[r][0]) for r in KEPT}
# the design's marks: the same grids, painted in another colour
stay, hand, named = [], [], []
for r in RULES:
    first, second, cd = [], [], []
    while len(first) < N:
        c, d = rng.sample(range(9), 2); g = scenes(rng, c)
        if any(d in row for x, _ in g for row in x): continue
        first.append([dict(input=x, output=act(r, c, x, s)) for x, s in g]); second.append([dict(input=x, output=act(r, d, x, s)) for x, s in g]); cd.append((c, d))
    ok, one = forward(first); _, two = forward(second); stay += (one["code_chosen"] == two["code_chosen"]).float().mean(1).tolist()
    if ARGUMENT:
        c, d = torch.tensor(cd).cuda().repeat_interleave(2, 0).unbind(1); p = one["code_colour"]; named += (p == c[:, None]).any(1).tolist()
        got, _ = forward(second, reads_of(one["code_chosen"], torch.where(p == c[:, None], d[:, None], p))); hand += [x for x, y in zip(got, ok) if y]
result["mark 4b, codes that stay when only the painted colour changes"] = share(stay)
if ARGUMENT: result["the painted colour is named"] = share(named); result["mark 2, only the named colour changed"] = share(hand)
# is the act made of shared parts? codes 1..k of one rule and k+1..6 of another, picks of the rule that paints; the colour the same
fixed = {r: torch.stack([W[r][1].flatten(0, 1)[:, s].mode().values for s in range(6)]) for r in W}
result["different programs, the commonest of each of the trained rules"] = len({tuple(fixed[r].tolist()) for r in RULES}); result["different codes in them"] = len({c for r in RULES for c in fixed[r].tolist()})
def joined(rule, one, two, masks):  # noqa: E302
    """Fresh tasks of `rule` in the codes of rule `one` at the places of a mask and of `two` at the others, in the same colour, for every mask; the picks are those of `two`."""
    cs = [rng.randrange(9) for _ in range(N)]; f = lambda r: forward([task(rng, r, c) for c in cs])[1]; x, y = f(one), f(two)  # noqa: E731
    asked = [task(rng, rule, c) for c in cs]
    return [share(forward(asked, reads_of(torch.where(torch.tensor(m).cuda(), x["code_chosen"], y["code_chosen"]), y["code_colour"] if ARGUMENT else None))[0]) for m in masks]
def best(rule):  # noqa: E302
    """The best of all 62 masks and up to 9 couples of partners, then asked again on fresh tasks."""
    t, r = rule; turns = [(t, None)] + [(t, q) for q in range(6) if (t, q) in RULES and q != r][:2]; paints = [(u, r) for u in range(3) if (u, r) in RULES and u != t]
    masks = [[bool(b >> s & 1) for s in range(6)] for b in range(1, 63)]
    found = max(((v, m, x, y) for x in turns for y in paints for v, m in zip(joined(rule, x, y, masks), masks)), key=lambda k: k[0])
    return joined(rule, found[2], found[3], [found[1]])[0], found[0], "".join("ab"[not v] for v in found[1]), "a " + name(found[2]), "b " + name(found[3])
result["kept back rules put together from two others, best of all masks and partners, asked again"] = {name(r): best(r) for r in KEPT}
result["trained rules put together from two others, best of all masks and partners, asked again"] = {name(r): best(r) for r in [(1, 0), (1, 3), (2, 0), (2, 5)]}
if ARGUMENT:
    use = {"names the painted colour": [], "names another": [], "none": []}; one_place, enough, cleaned, borrowed, other_rule = [], [], [], [], []
    for r in RULES:
        ok, codes, picks, tasks, cs = W[r]; c = torch.tensor(cs).cuda().repeat_interleave(2)[:, None]; codes, picks = codes.flatten(0, 1), picks.flatten(0, 1)
        is_c, none = picks == c, picks == NONE
        use["names the painted colour"] += is_c.float().mean(1).tolist(); use["none"] += none.float().mean(1).tolist(); use["names another"] += (~is_c & ~none).float().mean(1).tolist()
        cleaned += [x for x, y in zip(forward(tasks, reads_of(codes, torch.where(is_c, picks, NONE)))[0], ok) if y]
        singles = [[x for x, y in zip(forward(tasks, reads_of(codes, torch.where(torch.arange(6).cuda() == s, c, NONE)))[0], ok) if y] for s in range(6)]
        one_place.append([share(v) for v in singles]); enough.append(max(one_place[-1]))
        q = rng.choice([x for x in RULES if x != r]); _, _, theirs, _, cs2 = W[q]; theirs = theirs.flatten(0, 1); c2 = torch.tensor(cs2).cuda().repeat_interleave(2)[:, None]
        got = forward(tasks, reads_of(codes, torch.where(theirs == c2, c, NONE)))[0]; borrowed += [x for x, y in zip(got, ok) if y]                 # its codes, the painted colour at the places where another rule names it
    result["places, painting rules"] = {k: share(v) for k, v in use.items()}
    result["right with none at every place that names another colour"] = share(cleaned)
    result["right with the colour at ONE place only, by place, mean over rules"] = [round(sum(v) / len(v), 1) for v in zip(*one_place)]; result["the best single place, mean over rules"] = round(sum(enough) / len(enough), 1)
    result["right with the picks standing where another rule has them"] = share(borrowed)
    silent, foreign, says = [], [], []
    for r in TURN_ONLY:
        ok, codes, picks, tasks, _ = W[r]; codes, picks = codes.flatten(0, 1), picks.flatten(0, 1); says += (picks < NONE).float().mean(1).tolist()
        silent += [x for x, y in zip(forward(tasks, reads_of(codes, torch.full_like(picks, NONE)))[0], ok) if y]
        foreign += [x for x, y in zip(forward(tasks, reads_of(codes, W[(0, 2)][2].flatten(0, 1)))[0], ok) if y]
    result["turn only: places that name a colour"] = share(says); result["turn only: right with no colour at all"] = share(silent); result["turn only: right with the picks of a painting rule"] = share(foreign)
Path(a.out + ".json").write_text(json.dumps(result, indent=1)); print(json.dumps(result, indent=1)); print(f"{torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GiB")
