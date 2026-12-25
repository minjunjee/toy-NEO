#!/usr/bin/env python3
"""The real training function of the modified Looped mdlARC copy on a tiny model and the 30 smallest tasks, every number recomputed outside.

    MDLARC_NEO_CROSS_KEYS=end MDLARC_NEO_DEMO_READS=pair MDLARC_NEO_CODE=once MDLARC_NEO_PROGRAM=codes MDLARC_NEO_BOOK_ENTRIES=64 \\
    MDLARC_NEO_BOOK_SIZE=8 <venv>/bin/python -I mdlarc_neo_program_train_check.py <repo> <base|rearc> <empty folder>

base compiles the whole model and accumulates 2 batches, rearc compiles the blocks and accumulates 4, as the two real settings do. Checked:
the loss that is back-propagated holds every part once; the compiled model sees codes and means that were changed between updates; the
gradient of the codes is one codebook loss a batch; every parameter of the program gets a gradient and is clipped with the rest; the running
means follow the batches; a move touches only codes under the threshold and never makes two equal ones; the logged line is right; the
checkpoint holds the program and a resumed run ends where the uninterrupted one does. Under MDLARC_NEO_PROGRAM_WRITE=executed also the logged
numbers of output tokens that the codes leave missing. Written after the review of 2026-12-23, from the
reviewer's own test. Under MDLARC_NEO_PROGRAM_CODES=n every one of the n codes of an iteration is checked as one code was, and the logged figures
by step and by slot, told and agree among them, are counted again by hand. MDLARC_NEO_SPLICED may be set (base only): then the operation's codes must
stand in iteration 1 of the changed sequences, and with MDLARC_NEO_SPLICED_PLACE=off nowhere but at their own places.
Under MDLARC_NEO_SPLICED_ADD=1 (both settings) also: the ordinary loss and accuracies are those of the first sequences of a batch alone, as they are counted here from the logits; the added
sequences' loss is their sum over the ordinary number of tokens times the weight; the codebook loss is two sums over the ordinary number of pairs; the log line of the added sequences is right;
the checkpoint says so, and a run with other switches refuses to go on from it.
Under MDLARC_NEO_BANK=<n> (both settings, n at most 4 and 2) the same for the questions about one operation, in a tree that knows MDLARC_NEO_BANK_WEIGHT; and what is counted of every kind, on
which its share of the next epoch rests, is what a count by hand gives, stands in the checkpoint, is what a resumed run starts from, and makes it ask the same questions; a kind that is answered wrong
gets the larger share; the log line of the codebook tells of the ordinary pairs alone. With rearc also which tokens every part of the loss is over and which number it is divided by.
"""
import argparse
import contextlib
import io
import json
import re
import sys
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

repo, setting, out = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
sys.path.insert(0, str(repo / "src"))
import build  # noqa: E402
import neo_program  # noqa: E402
import train  # noqa: E402
import common  # noqa: E402
from common import PROGRAM, PROGRAM_LENGTH  # noqa: E402

torch.cuda.set_per_process_memory_fraction(0.03)
BOOK, EPOCHS = PROGRAM == "codes", 3
SLOTS = getattr(common, "PROGRAM_CODES", 1)                 # codes an iteration
EXECUTED = common.PROGRAM_WRITE == "executed"                # one matrix and mean for all steps, and the numbers of tokens left missing
scope, batch, accum = {"base": ("model", 4, 2), "rearc": ("blocks", 2, 4)}[setting]
spec = json.loads(Path("/data/minjun_dev/toy-NEO/arc/external/mdlARC/specs/data_squeeze/arc1_d384x6.json" if setting == "base" else "/home/minjun_dev/toy-NEO/configs/arc_mdl/repro_rearc_b16.json").read_text())
options = dict(spec["defaults"])
assert options["compile_scope"] == scope and options["gradient_accumulation_steps"] == accum
out.mkdir(parents=True, exist_ok=True)
tasks = json.loads(Path("/data/minjun_dev/toy-NEO/arc/external/mdl_work/neo_once_base/assets/challenges.json").read_text())
cells = lambda t: sum(len(g) * len(g[0]) for p in t["train"] for g in (p["input"], p["output"]))  # noqa: E731
(out / "small.json").write_text(json.dumps({k: tasks[k] for k in sorted(tasks, key=lambda k: cells(tasks[k]))[:30]}))
options.update(epochs=EPOCHS, batch_size=batch, d_model=96, n_heads=4, d_ff=192, n_layers=4, loop_iterations=3, loop_start_layer=1, loop_end_layer=3, num_task_embedding_latents=8, num_workers=2,
               data_path=out / "small.json", save_path=out / "tiny.pt", checkpoint_path=None, train_log_file=None, rolling_checkpoint_every=0, kept_checkpoint_every=EPOCHS - 1, dropout=0.0,
               embedding_dropout=0.0, attention_dropout=0.0, scale_augmentation=False)
if getattr(common, "BANK", 0) and hasattr(common, "BANK_WEIGHT"):
    options["mtp_decay"] = (0.3, 0.9, 0.2)                    # as in the best setting nothing would fade in the end, and a loss of the questions that does not fade would not be noticed
train.BOOK_RESTART_EVERY, neo_program.FADE = 2, 0.5           # so that means and moves matter within these few updates
seen = dict(forward=[], backward=[], clip=[], moves=[], centre=[])
now = {}
compile_model = train.compile_training_model


def watched(model, args=None, **more):
    compiled, kinds = compile_model(model, args, **more)

    def after(module, given, more, got):
        if now.get("looking"):                              # handed_over's own batches: under compile_scope=blocks they pass through the watched model as well
            return
        with torch.autocast("cuda", enabled=False):
            p = model.program
            r = {k: float(got[k].detach()) for k in ("loss", "output_loss", "mtp_loss", "loop_exit_loss", "code_loss", "practice_loss", "added_loss", "added_mtp_loss", "added_code_loss") if got.get(k) is not None}
            beside = more["prefix_layout"]["code_once_plan"].get("added_pairs")
            if ADDED:
                r.update(by_hand(given[0], more, got))
                if BANK and scope == "blocks":
                    parts_by_hand(more, got)
            raw = got["code_raw"]
            assert not raw.requires_grad
            vectors = F.normalize(raw.float() - p.centre, dim=-1)
            if EXECUTED:
                r["left"] = got["code_left"].cpu()
            if BOOK:
                codes = p.codes.detach().clone().requires_grad_(True)
                near = F.normalize(codes, dim=-1)
                chosen = (vectors @ near.detach().t()).argmax(-1)
                pull = (near[chosen] - vectors).square().mean()
                if ADDED:                                   # sums over pairs: the ordinary ones, and the added ones by their weight; both divided by the number of ordinary pairs
                    each = (near[chosen] - vectors).square().mean((1, 2))
                    pull = (each[~beside].sum() + WEIGHT * each[beside].sum()) / int((~beside).sum())
                    r["eager_ordinary"] = float(1.25 * each[~beside].mean().detach())
                r.update(same=bool(torch.equal(chosen, got["code_chosen"])), eager=float(1.25 * pull.detach()), gradient=torch.autograd.grad(pull, codes)[0], chosen=got["code_chosen"].clone(), sequence=got["code_sequence"].tolist())
                r["told_of"] = ~beside if BANK else torch.ones_like(got["code_sequence"], dtype=torch.bool)      # the pairs the codebook's log line is about
            r["memory"] = torch.cuda.memory_allocated()
            seen["forward"].append(r)
    compiled.register_forward_hook(after, with_kwargs=True)
    now["model"] = model
    return compiled, kinds


PRACTICE = getattr(common, "PRACTICE", 0.0)
BANK = common.BANK if hasattr(common, "BANK_WEIGHT") else 0    # questions beside the batch with a loss of their own; the first form of the bank had one loss for all
ADDED, WEIGHT = getattr(common, "SPLICED_ADD", False) or BANK > 0, common.BANK_WEIGHT if BANK else getattr(common, "SPLICED_ADD_WEIGHT", 1.0)
KINDS_ASKED = []
if BANK:
    take = train._DeviceBatchIterator.__next__

    def noted(self):
        batch = take(self); KINDS_ASKED.append(batch["bank_kinds"].tolist()); return batch
    train._DeviceBatchIterator.__next__ = noted
CALLS = []
if BANK and scope == "blocks":                              # the glue between the blocks runs as it is written, so its calls can be looked at
    import tinytransformer as tt

    def noting(name):
        was = getattr(tt.TinyTransformer, name)

        def call(self, *a, **k):
            result = was(self, *a, **k); CALLS.append((name, a, result)); return result
        setattr(tt.TinyTransformer, name, call)
    noting("_loop_exit_loss"); noting("_compute_mtp_loss")


def parts_by_hand(more, got):
    """The loss after the earlier iterations and that of the later tokens: over the ordinary tokens first, then over the questions', both divided by the ORDINARY numbers."""
    theirs = more["prefix_layout"]["code_once_plan"]["exec_layout"]["added"]; n = int(got["num_output_tokens"]); near = lambda a, b: abs(float(a) - float(b)) < 1e-4 * abs(float(b))  # noqa: E731
    exits, later = ([c for c in CALLS if c[0] == name] for name in ("_loop_exit_loss", "_compute_mtp_loss")); CALLS.clear()
    assert len(exits) == len(later) == 2 and not bool((exits[0][1][3] & theirs).any() or (later[0][1][2] & theirs).any()) and not bool((exits[1][1][3] & ~theirs).any() or (later[1][1][2] & ~theirs).any())
    assert all(int(c[1][4]) == n for c in exits) and int(exits[0][1][3].sum()) == n, "the loss after an earlier iteration is divided by another number"
    assert near(got["loop_exit_loss"], exits[0][2]) and near(got["mtp_loss"], later[0][2][0]) and near(got["added_loss"], WEIGHT * (got["added_sums"][0] / n + 0.3 * exits[1][2]))
    means, many = later[1][2][1:]; assert near(got["added_mtp_loss"], WEIGHT * (means * many / later[0][2][2].clamp(min=1)).mean()), "the loss of the questions' later tokens"


def by_hand(ids, more, got):
    """From the logits, sequence by sequence: which sequences are ordinary is told by the size of the batch the sampler drew, their numbers by a plain loop."""
    ends, seps, plan = more["cu_seqlens"].tolist(), more["sep_indices"].tolist(), more["prefix_layout"]["code_once_plan"]
    apart = plan["exec_layout"]["added"]; owner = torch.bucketize(plan["exec_rows"], more["cu_seqlens"][1:].long(), right=True)
    short = plan["exec_layout"].get("practice", torch.zeros_like(apart)); few = len(torch.unique(owner[short])); joined = len(ends) - 1 - few      # the last ones: an operation alone on small grids
    ordinary = joined - len(torch.unique(owner[apart]))
    assert not BANK or "bank_kinds" not in more and len(ends) - 1 - ordinary == min(BANK, ordinary) == len(KINDS_ASKED[-1])
    assert ordinary in (batch, last_batch) and few == round(PRACTICE * ordinary) and torch.equal(short, owner >= joined) and torch.equal(apart, (owner >= ordinary) & (owner < joined)) and torch.equal(plan["added_pairs"], plan["pair_sequence"] >= ordinary)
    sums, counts, right = [], [], []
    for a, b, sep in zip(ends[:-1], ends[1:], seps):
        logits, target = got["logits"].detach()[a + sep: b - 1].float(), ids[a + sep + 1: b]
        sums.append(float(F.cross_entropy(logits, target, reduction="sum"))); counts.append(len(target)); right.append(bool((logits.argmax(-1) == target).all()))
    n = sum(counts[:ordinary]); rest = sum(sums[joined:]); sums, counts, right = sums[:joined], counts[:joined], right[:joined]
    assert (got.get("practice_loss") is None) == (not few) and (not few or abs(float(got["practice_loss"]) - common.PRACTICE_WEIGHT * rest / n) < 2e-3 * common.PRACTICE_WEIGHT * rest / n)
    early = plan["exec_layout"].get("early", torch.ones_like(apart)); alone = [bool(early[owner == i].all()) for i in range(len(counts))]
    assert all(alone[:ordinary]) and all(alone[i] or not bool(early[owner == i].any()) for i in range(ordinary, len(counts)))
    assert int(got["num_output_tokens"]) == n and int(got["training_metric_counts"][4]) == sum(right[:ordinary]) and int(got["training_metric_counts"][5]) == ordinary
    if BANK:
        assert got["added_right"].tolist() == [True] * ordinary + right[ordinary:] and torch.allclose(got["added_sums"].cpu(), torch.tensor([sum(sums[ordinary:]), sum(counts[ordinary:])]), rtol=2e-3)
        return dict(hand_output=sum(sums[:ordinary]) / n, hand_added=sum(sums[ordinary:]) / n, added=len(counts) - ordinary, alone=len(counts) - ordinary, added_sum=sum(sums[ordinary:]), added_tokens=sum(counts[ordinary:]),
                    right_of=right[ordinary:], exits=float(got["added_loss"]) / WEIGHT - sum(sums[ordinary:]) / n)
    assert got["added_metric_counts"][:, 5].tolist() == [sum(alone[ordinary:]), len(counts) - ordinary - sum(alone[ordinary:])] and int(got["added_metric_counts"][:, 4].sum()) == sum(right[ordinary:])
    return dict(hand_output=sum(sums[:ordinary]) / n, hand_added=sum(sums[ordinary:]) / n, added=len(counts) - ordinary, alone=sum(alone[ordinary:]), added_sum=sum(sums[ordinary:]), added_tokens=sum(counts[ordinary:]),
                right_alone=sum(r for r, k in zip(right[ordinary:], alone[ordinary:]) if k), right_joined=sum(r for r, k in zip(right[ordinary:], alone[ordinary:]) if not k),
                exits=float(got["added_loss"]) / WEIGHT - sum(sums[ordinary:]) / n)


SPLICED_ROWS = dict(pairs=0, changed=0, wrong=0, off=0.0)
if common.SPLICED:                                          # what the executor is handed, against the codes, by a plain loop. The batches are read as the loader makes them
    from tinytransformer import TinyTransformer

    def handed_over(batch, model):
        plan = batch["prefix_layout"]["code_once_plan"]
        got = {}
        run = TinyTransformer._programmer_codes

        def noting(self, *a, **k):
            got["reads"], got["written"] = run(self, *a, **k)
            return got["reads"], got["written"]
        TinyTransformer._programmer_codes = noting
        coarse, torch.backends.cuda.matmul.allow_tf32 = torch.backends.cuda.matmul.allow_tf32, False       # training rounds the products of matrices to 10 bits; here they are compared
        try:
            model.eval()
            with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
                model(input_ids=batch["input_ids"].cuda(), example_ids=batch["example_ids"].cuda(), sep_indices=batch["sep_indices"].cuda(), positions_3d=batch["positions_3d"].cuda(), cu_seqlens=batch["cu_seqlens"].cuda(),
                      max_seqlen=batch["max_seqlen"], dihedral_ids=batch["dihedral_ids"].cuda(), prefix_layout=batch["prefix_layout"])
        finally:
            TinyTransformer._programmer_codes = run
            model.train()
        p = model.program
        values = F.normalize(p.codes.float(), dim=-1)[got["written"]["code_chosen"]] if BOOK else F.normalize(got["written"]["code_raw"].float() - p.centre, dim=-1)
        unit = lambda v: v / v.square().mean(-1, keepdim=True).sqrt()  # noqa: E731
        for pair, row in enumerate(plan["code_place"].tolist()):
            own = [p.blank.float()] + [sum(values[pair, t * SLOTS + k] @ (p.write[k] if SLOTS > 1 else p.write).float() for k in range(SLOTS)) for t in range(3)]
            want = torch.stack([unit(own[t]) for t in row])
            off = float((want - got["reads"][pair].float()).abs().max())
            SPLICED_ROWS["pairs"] += 1
            SPLICED_ROWS["off"] = max(SPLICED_ROWS["off"], off)
            SPLICED_ROWS["changed"] += row != [0, 1, 2, 3]
            SPLICED_ROWS["wrong"] += off > 1e-5 or row not in ([0, 1, 2, 3], [0, 0, 1, 2], [0, 1, 0, 0])
        torch.backends.cuda.matmul.allow_tf32 = coarse
train.compile_training_model = watched
backward, clip_all, count, restart = torch.Tensor.backward, nn.utils.clip_grad_norm_, neo_program.Program.count, neo_program.Program.restart


def watched_backward(self, *a, **k):
    seen["backward"].append(float(self.detach()))
    return backward(self, *a, **k)


def watched_clip(parameters, *a, **k):
    parameters = list(parameters)
    held = {id(p) for p in parameters}
    p = now["model"].program
    seen["clip"].append((len(seen["backward"]), {n: None if q.grad is None else q.grad.detach().clone() for n, q in p.named_parameters()}, all(id(q) in held for q in p.parameters())))
    return clip_all(parameters, *a, **k)


def watched_count(self, raw, chosen, batches=1):
    assert batches == accum
    before, first = self.centre.clone(), int(self.batches_seen) == 0
    got = count(self, raw, chosen, batches)
    fade = 0.5 ** (1 / accum)
    mean = raw.float().flatten(0, 1).mean(0)[None] if EXECUTED else raw.float().mean(0)
    want = mean if first else fade * before + (1 - fade) * mean
    seen["centre"].append(float((self.centre - want).abs().max()))
    return got


def watched_restart(self, raw, *a, **k):
    before, share = self.codes.detach().clone(), self.usage.clone()
    moved = restart(self, raw, *a, **k)
    changed = (self.codes.detach() != before).any(1)
    vectors = F.normalize(raw.float() - self.centre, dim=-1).reshape(-1, self.size)
    twins = len(vectors) - len(vectors.mul(1e4).round().unique(dim=0))                   # a pair that is in the batch twice may give its vector to two codes
    assert moved == int(changed.sum()) and not bool((changed & (share >= 0.1 / self.entries)).any()) and len(self.codes.detach().unique(dim=0)) >= len(before.unique(dim=0)) - twins
    seen["moves"].append((len(seen["clip"]), len(seen["backward"]), moved))
    return moved


torch.Tensor.backward, nn.utils.clip_grad_norm_, neo_program.Program.count, neo_program.Program.restart = watched_backward, watched_clip, watched_count, watched_restart
said = io.StringIO()


class Both:
    def write(self, s):
        said.write(s)
        sys.__stdout__.write(s)

    def flush(self):
        sys.__stdout__.flush()


def go(config):
    for kept in seen.values():
        kept.clear()
    said.truncate(0); said.seek(0)
    with contextlib.redirect_stdout(Both()):
        global last_batch
        model, dataset, loader, device, path = build.build_model_and_data(config)
        last_batch = len(list(loader.batch_sampler)[-1])
        now["starts from"] = dataset.bank_counts.clone() if BANK else None
        train.train_model(config, model=model, dataloader=loader, dataset=dataset, device=device, data_path=path)
    if common.SPLICED:
        now["looking"] = True
        for number, taken in enumerate(loader):
            if number < 12:
                handed_over(taken, model)
        now["looking"] = False
    return model


model = go(argparse.Namespace(**options))
runs, updates = seen["forward"], seen["clip"]
per = len(runs) // EPOCHS
assert len(runs) == len(seen["backward"]) == len(updates) * accum and per % accum == 0
for i, (f, b) in enumerate(zip(runs, seen["backward"])):
    epoch, k = divmod(i, per)
    fade = train._mtp_loss_multiplier((epoch + k / per) / EPOCHS, options["mtp_decay"])
    want = f["output_loss"] + 0.3 * fade * f["mtp_loss"] + 0.3 * f["loop_exit_loss"] + f.get("code_loss", 0.0) + f.get("practice_loss", 0.0) + f.get("added_loss", 0.0) + 0.3 * fade * f.get("added_mtp_loss", 0.0) + f.get("added_code_loss", 0.0)
    assert abs(b * accum - want) < 2e-3 * want, (i, b * accum, want)
    assert abs(f["loss"] - (f["output_loss"] + 0.3 * f["mtp_loss"] + 0.3 * f["loop_exit_loss"] + f.get("code_loss", 0.0) + f.get("practice_loss", 0.0) + f.get("added_loss", 0.0) + 0.3 * f.get("added_mtp_loss", 0.0) + f.get("added_code_loss", 0.0))) < 2e-3 * want
    if ADDED:
        assert abs(f["output_loss"] - f["hand_output"]) < 2e-3 * want and (f["added"] > 0) == (f["added_loss"] > 0) == (f["added_mtp_loss"] > 0) and -2e-3 * want < f["exits"] and (f["alone"] > 0) == (f["exits"] > 2e-3 * want)
    assert not PRACTICE or f["practice_loss"] > 0
assert max(seen["centre"]) < 1e-6
assert all(n == (j + 1) * accum and held and all(g is not None and float(g.abs().sum()) > 0 and bool(torch.isfinite(g).all()) for g in grads.values()) for j, (n, grads, held) in enumerate(updates))
if SLOTS > 1:
    assert all(grads["read"].shape[0] == 3 * SLOTS and grads["write"].shape[0] == SLOTS and bool((grads["read"].abs().sum((1, 2)) > 0).all()) and bool((grads["write"].abs().sum((1, 2)) > 0).all()) for _, grads, _ in updates)
    print(f"every update moves the read matrix of each of the {3 * SLOTS} places and the write matrix of each of the {SLOTS} slots")
if common.SPLICED:
    assert (SPLICED_ROWS["changed"] > 0) == (common.SPLICED_PLACE == "first") and SPLICED_ROWS["pairs"] > 0 and SPLICED_ROWS["wrong"] == 0, SPLICED_ROWS       # placed off: every pair hands over its own program in its own order
    print(f"spliced programs: in {SPLICED_ROWS['changed']} of {SPLICED_ROWS['pairs']} pairs' programs the executor was handed other iterations' codes, each time those its place names, within {SPLICED_ROWS['off']:.0e}")
print(f"loss: every part once in {len(runs)} batches; {len(updates)} updates; every parameter of the program has a gradient and is clipped; means follow the batches")
if BOOK:
    assert all(f["same"] for f in runs) and max(abs(f["code_loss"] + f.get("added_code_loss", 0.0) - f["eager"]) for f in runs) < 1e-6 and (not ADDED or max(abs(f["code_loss"] - f["eager_ordinary"]) for f in runs) < 1e-6), "the compiled model must see the codes and means as they are now"
    for j, (_, grads, _) in enumerate(updates):
        want = sum(runs[k]["gradient"] for k in range(j * accum, (j + 1) * accum)) / accum
        assert float((grads["codes"] - want).norm() / want.norm()) < 1e-4
    moves = seen["moves"]
    assert moves and sum(m for *_, m in moves) > 0 and max(u for u, *_ in moves) < train.BOOK_RESTART_UNTIL * len(updates) + 1
    lines = re.findall(r"codebook epoch=(\d+) loss=([\d.]+) used=(\d+)/64 evenly=(\d+) evenly_by_step=(\S+) shared=(\d+)/(\d+) nearest=([\d.]+)" + (r" shared_within_slots=(\d+)/(\d+) evenly_by_slot=(\S+) shared_by_slots=(\d+)/(\d+)" if SLOTS > 1 else "()()()()()")
                       + r" moved=(\d+) told=(\S+) agree=(\S+)" + (r" told_by_slot=(\S+) agree_by_slot=(\S+) told_inside=(\S+)" if SLOTS > 1 else "()()()"), said.getvalue())
    assert len(lines) == EPOCHS

    def told_by(before, here):
        """How often a code is the one most of the OTHER programs with the same code before it have, by hand; the smallest number wins a tie."""
        right = 0
        for i, (b, h) in enumerate(zip(before, here)):
            others = Counter(k for j, (c, k) in enumerate(zip(before, here)) if c == b and j != i)
            right += bool(others) and min(others, key=lambda k: (-others[k], k)) == h
        return right / len(here)

    def agree_at(sequence, codes):
        same = [codes[i] == codes[j] for i in range(len(codes)) for j in range(i) if sequence[i] == sequence[j]]
        return sum(same) / len(same)

    near = lambda text, values: all(abs(float(a) - b) < 0.0051 for a, b in zip(text.split("/"), values, strict=True))  # noqa: E731
    mean = lambda values: sum(values) / len(values)  # noqa: E731
    for e, loss, used, even, by_step, shared, live, _, within, within_live, by_slot, slots_shared, slots_live, moved, told, agree, told_slot, agree_slot, told_inside in lines:
        e = int(e) - 1
        mine = runs[e * per: (e + 1) * per]
        table = torch.stack([torch.bincount(torch.cat([f["chosen"][f["told_of"], s] for f in mine]), minlength=64) for s in range((PROGRAM_LENGTH or 3) * SLOTS)]).double()
        spread = lambda row: float(torch.exp(-sum(q * q.log() for q in row[row > 0] / row.sum())))  # noqa: E731
        if SLOTS > 1:                                       # every place alone; the steps of a slot together; then the slots of a step together
            pairs = Counter((k, code) for t in range(3) for k in range(SLOTS) for code in range(64) if table[t * SLOTS + k, code] >= 0.1 * table[t * SLOTS + k].sum() / 64)
            assert int(within) == sum(steps > 1 for steps in pairs.values()) and int(within_live) == len(pairs)
            slot_table = torch.stack([sum(table[t * SLOTS + k] for t in range(3)) for k in range(SLOTS)])
            table = torch.stack([sum(table[t * SLOTS + k] for k in range(SLOTS)) for t in range(3)])
            slot_holds = slot_table >= 0.1 * slot_table.sum(1, keepdim=True) / 64
            assert all(abs(int(v) - spread(row)) < 1 for v, row in zip(by_slot.split("/"), slot_table, strict=True))
            assert int(slots_shared) == int((slot_holds.sum(0) > 1).sum()) and int(slots_live) == int(slot_holds.any(0).sum())
        columns = torch.cat([f["chosen"][f["told_of"]] for f in mine]).t().tolist()
        sequence = [(n, int(s)) for n, f in enumerate(mine) for s, told in zip(f["sequence"], f["told_of"].tolist()) if told]
        before = [told_by(columns[i - SLOTS], columns[i]) for i in range(SLOTS, len(columns))]
        equal = [agree_at(sequence, column) for column in columns]
        assert near(told, [mean(before[i: i + SLOTS]) for i in range(0, len(before), SLOTS)]) and near(agree, [mean(equal[i: i + SLOTS]) for i in range(0, len(equal), SLOTS)])
        if SLOTS > 1:
            assert near(told_slot, [mean(before[k::SLOTS]) for k in range(SLOTS)]) and near(agree_slot, [mean(equal[k::SLOTS]) for k in range(SLOTS)])
            assert near(told_inside, [mean([told_by(columns[t * SLOTS + k - 1], columns[t * SLOTS + k]) for t in range(3)]) for k in range(1, SLOTS)])
        holds = table >= 0.1 * table.sum(1, keepdim=True) / 64
        assert abs(float(loss) - sum(f["code_loss"] for f in mine) / per) < 2e-5 and int(used) == int((table.sum(0) > 0).sum()) and abs(int(even) - spread(table.sum(0))) < 1
        assert all(abs(int(v) - spread(row)) < 1 for v, row in zip(by_step.split("/"), table)) and int(shared) == int((holds.sum(0) > 1).sum()) and int(live) == int(holds.any(0).sum())
        assert int(moved) == sum(m for _, b, m in moves if e * per < b <= (e + 1) * per)
    print(f"codes: chosen by the compiled model as by hand; gradient of the codes right; moves {[m for *_, m in moves]}; the logged line is right in all {EPOCHS} epochs")
if EXECUTED:
    lines = re.findall(r"(?:codebook|program) epoch=(\d+) .*?left=(\S+) finished=(\S+)(?: repeats=(\S+) distinct=(\S+) top=(\S+))?", said.getvalue())
    assert len(lines) == EPOCHS
    near = lambda text, values: all(abs(float(a) - b) < 0.0051 for a, b in zip(text.split("/"), values, strict=True))  # noqa: E731
    for e, left, finished, repeats, distinct, top in lines:
        mine = runs[(int(e) - 1) * per: int(e) * per]
        missing = [row for f in mine for row in f["left"].tolist()]
        assert near(left, [sum(c) / len(c) for c in zip(*missing)]) and near(finished, [c.count(0) / len(c) for c in zip(*missing)])
        if BOOK:
            programs = [row for f in mine for row in f["chosen"].tolist()]
            again = [p[s] == p[s + 1] for p, m in zip(programs, missing) for s in range(len(m)) if m[s]]
            steps = [[p[0] for p in programs]] + [[p[s + 1] for p, m in zip(programs, missing) if m[s]] for s in range(len(missing[0]))]
            assert near(repeats, [sum(again) / max(len(again), 1)]) and near(distinct, [sum(len(set(p)) for p in programs) / len(programs)])
            assert near(top, [max(map(c.count, c)) / len(c) for c in steps])
    print(f"left: the logged numbers of missing tokens and what stands after them are right in all {EPOCHS} epochs")
if BANK:
    import bank_practice as BP
    lines = re.findall(r"^bank epoch=(\d+) questions=(\d+) tokens=(\d+) loss=([\d.]+)(?: pairs=(\d+)/(\d+) evenly=(\d+)_with_theirs)? right_by_kind=(\S+)$", said.getvalue(), re.M)
    assert len(lines) == EPOCHS and len(KINDS_ASKED) == len(runs)
    kept = torch.zeros(2, len(BP.DRAWN), dtype=torch.double); KEPT = []
    for e, many, tokens, loss, pairs, of, even, by_kind in lines:
        mine = slice((int(e) - 1) * per, int(e) * per); total = lambda k: sum(f[k] for f in runs[mine])  # noqa: E731
        hand = Counter((k, r) for ks, f in zip(KINDS_ASKED[mine], runs[mine]) for k, r in zip(ks, f["right_of"], strict=True))
        assert by_kind == ",".join(f"{hand[k, True]}/{hand[k, True] + hand[k, False]}" for k in range(len(BP.DRAWN))) and (int(many), int(tokens)) == (total("added"), total("added_tokens")) and abs(float(loss) - total("added_sum") / total("added_tokens")) < 2e-3 * float(loss)
        if BOOK:
            n = torch.bincount(torch.cat([f["chosen"].flatten() for f in runs[mine]]), minlength=64).double(); q = n[n > 0] / n.sum()
            assert (int(pairs), int(of)) == (sum(int((~f["told_of"]).sum()) for f in runs[mine]), sum(len(f["told_of"]) for f in runs[mine])) and abs(int(even) - float(torch.exp(-(q * q.log()).sum()))) < 1
        kept = kept * BP.FADE + torch.tensor([[hand[k, True] for k in range(len(BP.DRAWN))], [hand[k, True] + hand[k, False] for k in range(len(BP.DRAWN))]]); KEPT.append(kept)
    wrong, right_ones = BP.shares(torch.tensor([[0.0, 10.0], [10.0, 10.0]], dtype=torch.double)); assert abs(wrong / right_ones - (1 + BP.FLOOR) / BP.FLOOR) < 1e-9 and not bool(now["starts from"].any())
    print(f"bank: {sum(f['added'] for f in runs)} questions beside {len(runs) * batch} ordinary sequences; both losses, the count of every kind and the log line are as counted by hand; a token weighs {WEIGHT:g}")
elif ADDED:
    lines = re.findall(r"^added epoch=(\d+) sequences=(\d+) alone=(\d+) tokens=(\d+) loss=([\d.]+) exact_alone=(\S+) exact_beside_a_task=(\S+)$", said.getvalue(), re.M)
    assert len(lines) == EPOCHS
    share = lambda k, n: f"{100 * k / n:.2f}%" if n else "n/a"  # noqa: E731
    for e, many, alone, tokens, loss, exact_alone, exact_joined in lines:
        mine = runs[(int(e) - 1) * per: int(e) * per]; total = lambda k: sum(f[k] for f in mine)  # noqa: E731
        assert (int(many), int(alone), int(tokens)) == (total("added"), total("alone"), total("added_tokens")) and abs(float(loss) - total("added_sum") / total("added_tokens")) < 2e-3 * float(loss)
        assert (exact_alone, exact_joined) == (share(total("right_alone"), total("alone")), share(total("right_joined"), total("added") - total("alone")))
    print(f"added sequences: {sum(f['added'] for f in runs)} beside {len(runs) * batch} ordinary ones, {sum(not f['added'] for f in runs)} of {len(runs)} batches without one; both losses, both accuracies and the log line are as counted by hand; a token weighs {WEIGHT:g}")
memory = [f["memory"] for f in runs]
assert sum(memory[-6:]) < 1.5 * sum(memory[:6]), "the outputs kept for the log must not pile up"
saved = torch.load(out / "tiny.pt", map_location="cpu", weights_only=False)["model_state"]
names = {"program.read", "program.write", "program.blank", "program.centre", "program.batches_seen"} | ({"program.codes", "program.usage"} if BOOK else set())
names |= {"program.past"} if getattr(common, "PROGRAM_PAST", 0) else set()
names |= ({"program.nothing"} | ({"program.drafted"} if common.PROGRAM_LEFT == "wrong" else set())) if EXECUTED else set()
assert {k for k in saved if k.startswith("program.")} == names and all(torch.equal(v.cpu(), saved[k]) for k, v in model.state_dict().items()) and int(saved["program.batches_seen"]) == len(runs)
kept, = [p for p in out.iterdir() if ".epoch" in p.name]
if BANK:
    says = torch.load(kept, map_location="cpu", weights_only=False); asked_last = KINDS_ASKED[(EPOCHS - 1) * per:]
    assert says["bank"] == {"a batch": BANK, "weight": WEIGHT, "form": BP.FORMAT} and torch.equal(says["bank_counts"], KEPT[EPOCHS - 2]) and torch.equal(torch.load(out / "tiny.pt", map_location="cpu", weights_only=False)["bank_counts"], KEPT[-1])
    for name, module, other in (("BANK", build, BANK - 1), ("BANK_WEIGHT", BP, WEIGHT * 2), ("BANK", build, 0)):
        was = getattr(module, name); setattr(module, name, other)
        try:
            build.build_model_and_data(argparse.Namespace(**dict(options, checkpoint_path=kept, checkpoint_mode="resume")))
            raise SystemExit("a run with other switches went on from the checkpoint")
        except ValueError as error:
            assert "MDLARC_NEO_BANK" in str(error), error
        finally:
            setattr(module, name, was)
    print(f"the checkpoint says {says['bank']} and holds the counts; a run with another number, another weight or without questions refuses to go on from it")
if common.SPLICED:
    import spliced_programs
    says = torch.load(kept, map_location="cpu", weights_only=False)["spliced"]
    assert says == spliced_programs.recorded(common.SPLICED, common.SPLICED_PLACE) and (says.get("added"), says.get("added_weight")) == ((True, WEIGHT) if ADDED else (None, None)), says
    if ADDED:
        for other in (dict(SPLICED_ADD=False), dict(SPLICED_ADD_WEIGHT=WEIGHT * 2)):
            was = {k: getattr(spliced_programs, k) for k in other}; vars(spliced_programs).update(other)
            try:
                build.build_model_and_data(argparse.Namespace(**dict(options, checkpoint_path=kept, checkpoint_mode="resume")))
                raise SystemExit("a run with other switches went on from the checkpoint")
            except ValueError as error:
                assert "spliced programs" in str(error)
            finally:
                vars(spliced_programs).update(was)
        print(f"the checkpoint says {says}; a run without the switch or with another weight refuses to go on from it")
last = [m for m in seen["moves"] if m[1] > (EPOCHS - 1) * per]
before = [(f["output_loss"], f.get("chosen")) for f in runs[(EPOCHS - 1) * per:]]
go(argparse.Namespace(**dict(options, checkpoint_path=kept, checkpoint_mode="resume", save_path=out / "resumed.pt", kept_checkpoint_every=0)))
again = torch.load(out / "resumed.pt", map_location="cpu", weights_only=False)["model_state"]
assert not BANK or KINDS_ASKED[-per:] == asked_last and torch.equal(now["starts from"], KEPT[EPOCHS - 2]), "the resumed run asks other questions or starts from other counts"
apart = max(float((saved[k].float() - again[k].float()).abs().max()) for k in saved)
print(f"checkpoint holds the program; a run resumed after epoch {EPOCHS - 1} ends within {apart:.1e} of the uninterrupted one (moves {[m for *_, m in last]} and {[m for *_, m in seen['moves']]})")
# The batches up to the first update must be the same to the last digit and those of the next update nearly so. From there on rounding grows: a
# code whose share stands at the threshold of a move, or a code fed back while a program is written, turns it into another run, so the end is
# printed above and not judged.
for i, ((loss, codes), f) in enumerate(zip(before[: 2 * accum], seen["forward"])):
    assert abs(loss - f["output_loss"]) < (1e-6 if i < accum else 5e-3) * loss and (codes is None or i >= accum or torch.equal(codes, f["chosen"])), (i, loss, f["output_loss"])
print(f"the first {accum} batches after the resume are the same to the last digit, the next {accum} within 0.5% of the loss")
print(f"training checks passed: {setting}, MDLARC_NEO_PROGRAM={PROGRAM}, {SLOTS} codes an iteration" + (f", spliced {common.SPLICED:g}" + (", added" if ADDED else "") + (f", practice {PRACTICE:g}" if PRACTICE else "") if common.SPLICED else "") + (f", bank {BANK}" if BANK else ""))
