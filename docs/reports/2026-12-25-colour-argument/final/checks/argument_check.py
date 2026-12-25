#!/usr/bin/env python3
"""The colour beside every code, and the program carried between two recolourings, on real training batches and an untrained network.

    <switches of a run, MDLARC_NEO_ARGUMENT=colour MDLARC_NEO_ARGUMENT_CARRY=1> <venv>/bin/python -I argument_check.py <repo> <finished run whose data and settings are used> [epoch]

 1. on the CPU, the loader with and without carrying: the question, the positions and all else stay the same number for number; the demonstrations are the same after the table; every table is
    one to one; a colour only the answer shows keeps its name; at half the share about half the sequences are renamed, and those as at the full share
    the control (MDLARC_NEO_ARGUMENT_WHOLE): the same demonstrations as the carried run's token for token, the question renamed by the same table, nothing left to translate
 2. a network forced to copy (place t names the t-th colour of its own pair's output, the codes the same everywhere) hands the executor from the renamed demonstrations exactly the vectors it hands
    over from the demonstrations as they were, and the answer has the same logits; without the table it does not
 3. the choice of one place changed by hand changes the answer; every place made to name none gives the vectors of the tree without the switch
 4. with the way through the codes shut the loss of the answers still reaches the pair's end states and the layers that made them, through the choice alone
"""
import argparse
import collections
import json
import os
import sys
from pathlib import Path

repo, RUN, EPOCH = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 7
sys.path.insert(0, str(repo / "src"))
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import build  # noqa: E402
import carried_programs  # noqa: E402
import common  # noqa: E402
from tinytransformer import TinyTransformer  # noqa: E402

torch.set_num_threads(4)
torch.cuda.set_per_process_memory_fraction(0.055)
assert common.ARGUMENT == "colour" and common.ARGUMENT_CARRY == 1
W = Path("/data/minjun_dev/toy-NEO/arc/external/mdl_work") / RUN
on_gpu, build.resolve_device = build.resolve_device, lambda *a, **k: torch.device("cpu")
spec = json.loads((W / f"specs/neo/{RUN}.json").read_text())
options = dict(spec["defaults"], epochs=330, checkpoint_path=None, num_workers=0, pin_memory=False, data_path=W / "assets/challenges.json", save_path=Path("/dev/null"), batch_size=8, d_model=96, n_heads=4, d_ff=192,
               num_task_embedding_latents=8)
torch.manual_seed(0)
model, dataset, loader, *_ = build.build_model_and_data(argparse.Namespace(**options))
assert dataset.argument_carry == 1


def batches(share, many=40, whole=False):
    dataset.argument_carry, carried_programs.ARGUMENT_WHOLE = share, whole
    loader.augmentor.prepare_training_schedule(loader.batch_sampler); loader.augmentor.set_epoch(EPOCH); loader.batch_sampler.set_epoch(EPOCH)
    return [b for _, b in zip(range(many), loader)]


def equal(a, b):
    if isinstance(a, torch.Tensor):
        return a.dtype == b.dtype and torch.equal(a, b)
    return a.keys() == b.keys() and all(equal(a[k], b[k]) for k in a) if isinstance(a, dict) else a == b


usual, carried, half, control = batches(0.0), batches(1.0), batches(0.5), batches(1.0, whole=True)
count = collections.Counter()
for old, new, some, both in zip(usual, carried, half, control):
    table = new["prefix_layout"]["code_once_plan"].pop("argument_table")
    some_table = some["prefix_layout"]["code_once_plan"].pop("argument_table")
    assert bool((both["prefix_layout"]["code_once_plan"].pop("argument_table") == torch.arange(11)).all())
    assert equal({k: v for k, v in old.items() if k != "input_ids"}, {k: v for k, v in both.items() if k != "input_ids"})
    assert equal({k: v for k, v in old.items() if k != "input_ids"}, {k: v for k, v in new.items() if k != "input_ids"})
    plan, ends = old["prefix_layout"]["code_once_plan"], old["cu_seqlens"].tolist()
    assert len(table) == len(plan["pair_sequence"])
    for s, (a, b) in enumerate(zip(ends[:-1], ends[1:])):
        before, after, sep = old["input_ids"][a:b], new["input_ids"][a:b], int(old["sep_indices"][s])
        mine = table[plan["pair_sequence"] == s]
        assert bool((mine == mine[0]).all()) and sorted(mine[0].tolist()) == list(range(11)) and mine[0, 10] == 10
        shown = int((before[:sep] == common.END_PAIR_TOKEN_ID).nonzero()[-1]) + 1
        names = torch.arange(common.VOCAB_SIZE); names[:10] = mine[0, :10]
        assert torch.equal(before[shown:], after[shown:]) and torch.equal(names[before[:shown]], after[:shown])
        assert torch.equal(both["input_ids"][a:b], names[before]) and torch.equal(both["input_ids"][a:a + shown], after[:shown])
        hidden = set(before[sep:].tolist()) - set(before[:sep].tolist()) - {common.END_PAIR_TOKEN_ID, common.IO_SEPARATOR_TOKEN_ID, common.NEXT_LINE_TOKEN_ID}
        assert all(mine[0, c] == c for c in hidden)
        half_mine = some_table[plan["pair_sequence"] == s][0]
        same = torch.equal(half_mine, torch.arange(11))
        assert same or torch.equal(half_mine, mine[0])
        assert torch.equal(some["input_ids"][a:b], before if same else after)
        count.update(sequences=1, pairs=len(mine), hidden=bool(hidden), renamed=not torch.equal(before, after), at_half=not same, colours=10, moved=int((mine[0, :10] != torch.arange(10)).sum()))
    new["prefix_layout"]["code_once_plan"]["argument_table"] = table
assert abs(count["at_half"] / count["sequences"] - 0.5) < 0.1
print(f"1. {count['sequences']} sequences of epoch {EPOCH}, {count['pairs']} demonstration pairs: the question and all else are the same, the demonstrations are the same after the table; "
      f"{count['moved'] / count['colours']:.0%} of the colours get another name, {count['hidden']} sequences whose answer holds a colour nobody shows keep it; at half the share {count['at_half']} are renamed; "
      f"in the control the demonstrations are those of the carried run, the question is renamed by the same table and every table handed over is the identity")

torch.manual_seed(1)
model.cuda().eval()
with torch.no_grad():
    for name, p in model.named_parameters():
        if p.dim() >= 1 and not name.startswith("program."):
            p.add_(torch.randn_like(p) * 0.05)              # the gate of the lookup starts closed
program = model.program
run, handed = TinyTransformer._programmer_codes, []


def noting(self, *a, **k):
    handed.append(run(self, *a, **k)[0])
    return handed[-1], {"code_raw": None}


def answer(batch, grad=False):
    move = lambda v: v.cuda() if isinstance(v, torch.Tensor) else v  # noqa: E731
    with torch.set_grad_enabled(grad), torch.autocast("cuda", torch.bfloat16):
        return model(**{k: move(batch[k]) for k in ("input_ids", "example_ids", "sep_indices", "positions_3d", "cu_seqlens", "max_seqlen", "dihedral_ids", "prefix_layout")})


def without(batch):
    """The same batch, its table lost."""
    plan = {k: v for k, v in batch["prefix_layout"]["code_once_plan"].items() if k != "argument_table"}
    return dict(batch, prefix_layout=dict(batch["prefix_layout"], code_once_plan=plan))


pick = program.pick


def copying(batch):
    """Place t of a pair names the colour of the t-th cell of the pair's own output, place 6 none."""
    plan, wanted = batch["prefix_layout"]["code_once_plan"], []
    for a, b in zip(plan["pair_cu"][:-1].tolist(), plan["pair_cu"][1:].tolist()):
        ids = batch["input_ids"][plan["demo_rows"][a:b]]
        output = ids[int((ids == common.IO_SEPARATOR_TOKEN_ID).nonzero()[0]) + 1:]
        cells = output[output < 10]
        wanted.append(cells[torch.linspace(0, len(cells) - 1, program.steps - 1).long()].tolist() + [10])
    wanted = torch.tensor(wanted).cuda()
    return lambda states, colours: (F.one_hot(wanted, 11).float(), F.one_hot(wanted, 11).float(), wanted)


TinyTransformer._programmer_codes = lambda self, *a, **k: (lambda got: (handed.append(got[0]) or got[0], got[1]))(run(self, *a, **k))
matrix = program.read.data.clone()
program.read.data.zero_(); program.centre.fill_(1.0)           # every end state gives the same vector, so the same code
apart, lost, looked = 0.0, 0.0, 0
for old, new in zip(usual[:8], carried[:8]):
    handed.clear()
    program.pick = copying(old); first = answer(without(old))["logits"]
    program.pick = copying(new); second = answer(new)["logits"]; without_table = answer(without(new))["logits"]
    assert torch.equal(handed[0], handed[1]) and torch.equal(first, second)
    lost = max(lost, float((first - without_table).abs().max())); looked += len(handed[0])
    assert not torch.equal(handed[0], handed[2]) and not torch.equal(first, without_table)
    program.pick = lambda states, colours: (F.one_hot(torch.full((len(states), program.steps), 10), 11).float().cuda(),) * 2 + (torch.full((len(states), program.steps), 10).cuda(),)
    handed.clear(); answer(new)
    code = F.normalize(program.codes.float(), dim=-1)[(F.normalize(-program.centre, dim=-1) @ F.normalize(program.codes.float(), dim=-1).t()).argmax(-1)] @ program.write
    plain = F.rms_norm(torch.cat((program.blank[None], code)), (program.width,))
    places = new["prefix_layout"]["code_once_plan"].get("code_place")
    want = plain.expand(len(handed[0]), -1, -1) if places is None else plain[places.cuda()]
    apart = max(apart, float((handed[0] - want).abs().max()))
assert apart < 1e-5
print(f"2. a network that copies: from the renamed demonstrations of {looked} pairs the executor gets the very same vectors and gives the very same logits; with the table left out the logits move by up to {lost:.1f}")

program.pick = pick
program.read.data.copy_(matrix); program.centre.zero_()
moves = []
for batch in carried[:4]:
    base = answer(batch)["logits"]
    for place in range(program.steps):
        def other(states, colours, place=place):
            share, likely, picked = pick(states, colours)
            picked = picked.clone(); picked[:, place] = (picked[:, place] + 1) % 10
            return F.one_hot(picked, 11).float(), likely, picked
        program.pick = other
        moves.append(float((answer(batch)["logits"] - base).abs().max()))
        program.pick = pick
assert min(moves) > 0.01
print(f"3. another colour at one place of the six, the codes kept: the logits move by {min(moves):.2f} to {max(moves):.2f}; none at every place gives the vectors of the tree without the switch within {apart:.0e}")

program.read.data.zero_()                                   # nothing goes back through the codes now
ends = []
forward = program.forward
program.forward = lambda states, *a, **k: forward(ends.append(states) or states.retain_grad() or states, *a, **k)
out = answer(carried[0], grad=True)
plan = carried[0]["prefix_layout"]["code_once_plan"]
ordinary = plan["pair_sequence"] < options["batch_size"]        # the added and the short sequences of spliced_programs.py stand behind and have losses of their own
out["output_loss"].backward(retain_graph=True)
assert torch.equal(ends[0].grad.abs().sum(1).cpu() > 0, ordinary), "the ordinary answers' loss must reach the ordinary pairs, all of them and no others"
rest = [out[k] for k in ("added_loss", "practice_loss") if out.get(k) is not None]
if rest:
    sum(rest).backward()
reached = (ends[0].grad.abs().sum(1) > 0)
grads = {n: float(getattr(program, n).grad.abs().sum()) for n in ("ask", "key", "none")}
assert bool(reached.all()) and all(v > 0 for v in grads.values()) and bool((program.ask.grad.abs().sum((1, 2)) > 0).all())
print(f"4. through the choice alone the answers' loss reaches the end states of all {len(reached)} pairs ({int((~ordinary).sum())} of added or short sequences) and the matrices of all six places {({k: f'{v:.1e}' for k, v in grads.items()})}")
print(f"argument checks passed: {RUN}, {common.GROUP_SEQUENCE_FORMAT}")
