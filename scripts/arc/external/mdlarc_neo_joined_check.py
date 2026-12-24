#!/usr/bin/env python3
"""Checks of a stream of joined tasks in the place of RE-ARC (mdlarc_neo_joined.patch, src/joined_stream.py). On the CPU, a minute for each form.

    <switches of the run> <venv>/bin/python mdlarc_neo_joined_check.py <code copy> <spec, twostage_rearc_b16.json> <assets of the form> [file to save the small network to, for a
    test of scripts/arc/mdl_joined.py]

The loader, the model and the losses are the run's own, built from its own spec with a small network. The stream is a made-up one whose grids tell where they come
from: the first row of a grid is its epoch, family, task and pair. Without MDLARC_NEO_JOINED the RE-ARC file is read, whole or cut to a few pairs a task.

  1. an epoch has as many sequences as in the form checked before, and of each kind as many: 3,800 of the stream or of RE-ARC beside the regular ones
  2. a question of the stream stands in the epoch of its family, and none is asked twice
  3. what is shown comes from the family: a source shows two to four other pairs of its own task, the asked task four of its own (own) or one of each source (beside, halves)
  4. own, beside and halves ask the same pairs in the same order, turned the same way
  5. with a program the losses after the earlier iterations are left out for every question of the stream or of RE-ARC and for no regular one, and the share of RE-ARC's
     questions that is named shows four pairs; without a program nothing is left out
  6. in a program put together from halves the executor is handed codes 1 to 3 of the front sources, codes 4 to 6 of the back sources and the blank elsewhere, in every other sequence
     the usual row
  7. a training step gives every parameter a finite gradient; the answer to a question asked in halves does not move when the codes that are not handed over change
"""
import argparse
import json
import os
import random
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

code, spec_path, assets = (Path(p) for p in sys.argv[1:4])
challenges, rearc = assets / "challenges.json", assets / "rearc_challenges.json"
EPOCHS, FAMILIES, TASKS, PAIRS = 3, 152, 5, 10
RECORD = Path(tempfile.gettempdir()) / "joined_check.json"                      # what the forms checked before have said
told = json.loads(RECORD.read_text()) if RECORD.exists() else {}
STREAM = "MDLARC_NEO_JOINED" in os.environ
if STREAM:                                                                     # a made-up stream, whatever folder the switch names
    folder = Path(tempfile.mkdtemp(prefix="joined_check_"))
    rng, cells, pairs, at = np.random.default_rng(0), [], [], 0
    for epoch in range(EPOCHS):
        for family in range(FAMILIES):
            for task in range(TASKS):
                for pair in range(PAIRS):
                    row = []
                    for side in range(2):
                        grid = rng.integers(0, 10, (int(rng.integers(2, 5)), 8), dtype=np.uint8)
                        grid[0] = [epoch, *(int(d) for d in f"{family:03d}"), task, pair, side, 0]
                        row += [at, *grid.shape]
                        cells.append(grid.ravel())
                        at += grid.size
                    pairs.append(row)
    np.save(folder / "cells.npy", np.concatenate(cells)), np.save(folder / "pairs.npy", np.array(pairs, dtype=np.int64))
    (folder / "about.json").write_text(json.dumps({"families an epoch": FAMILIES}))
    os.environ["MDLARC_NEO_JOINED"] = str(folder)

sys.path.insert(0, str(code / "src"))
import build  # noqa: E402
import common  # noqa: E402
import tinytransformer as tt  # noqa: E402

torch.set_num_threads(2)
torch.Tensor.cuda = torch.nn.Module.cuda = lambda self, *a, **k: self


def attention(self, queries, keys, values, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, dropout_p, is_causal):
    """The packed attention of the GPU kernel, one sequence after the other."""
    out, q_ends, k_ends = [], cu_seqlens_q.tolist(), cu_seqlens_k.tolist()
    for a, b, c, d in zip(q_ends[:-1], q_ends[1:], k_ends[:-1], k_ends[1:]):
        mask = torch.arange(d - c)[None] <= torch.arange(b - a)[:, None] + (d - c) - (b - a) if is_causal else None
        q, k, v = (part.transpose(0, 1)[None] for part in (queries[a:b], keys[c:d], values[c:d]))
        out.append(F.scaled_dot_product_attention(q, k, v, attn_mask=mask)[0].transpose(0, 1))
    return torch.cat(out)


tt.MultiHeadSelfAttention._apply_varlen_flash_attention = attention
tt.MultiHeadSelfAttention._has_selected_varlen_flash_attention = lambda self: True
tt.TinyTransformer._has_varlen_flash_attention = lambda self: True
build.resolve_device = lambda *a, **k: torch.device("cpu")

spec = json.loads(spec_path.read_text())
if not STREAM and rearc.stat().st_size > 5e7:
    small = Path(tempfile.mkdtemp(prefix="joined_check_")) / "rearc.json"
    small.write_text(json.dumps({t: {"train": v["train"][:40]} for t, v in json.loads(rearc.read_text()).items()}))
    rearc = small
options = dict(spec["defaults"], epochs=EPOCHS, seed=42, checkpoint_path=None, data_path=challenges, rearc_data_path=rearc, num_workers=0, d_model=48, n_heads=2, d_ff=96)
options["num_task_embedding_latents"] = 8
model, dataset, loader, _, _ = build.build_model_and_data(argparse.Namespace(**options))
sampler, ask, like = loader.batch_sampler, dataset.joined_ask, dataset.joined_like
loader.augmentor.prepare_training_schedule(sampler)
print("form:", f"stream asked {ask}" if STREAM else f"RE-ARC, {like:g} of it in the stream's form", "|", common.GROUP_SEQUENCE_FORMAT)

# 1 and 2
epochs, seen = [], set()
for epoch in range(EPOCHS):
    loader.augmentor.set_epoch(epoch), sampler.set_epoch(epoch)
    batches = list(sampler)
    every = [q for b in batches for q in b]
    epochs.append(every)
    of_stream, regular = [q for q in every if q[0] == "rearc"], sum(q[0] == "regular" for q in every)
    assert (len(of_stream), regular) == (3800, len(sampler.regular_train_indices)) and told.setdefault("regular", regular) == regular, (len(of_stream), regular, told["regular"])
    if STREAM:
        for q in of_stream:
            assert q[2] // (TASKS * PAIRS) == epoch
            assert (q[1], q[2]) not in seen
            seen.add((q[1], q[2]))
print(f"1, 2 ok: {len(epochs[0])} sequences an epoch, {regular} of them regular")


# 3 to 5: read the tags off the grids
def tag(grid):
    e, a, b, c, task, pair, side, _ = grid[0]
    return e, 100 * a + 10 * b + c, task, pair, side


counts = {"asked": 0, "source": 0, "early losses off": 0, "four shown": 0, "all": 0}
picked = random.Random(0).sample([q for q in epochs[1] if q[0] == "rearc"], 600)
asked_first = []
for q in picked:
    example = dataset[q]
    visit = int(example.augment_epoch_override or 0)
    shown = dataset.demonstration_indices(example, visit)
    _, _, _, places, early = dataset.build_training_parts(example, example.preselected_dihedral_index, None)
    counts["all"] += 1
    counts["early losses off"] += not early
    counts["four shown"] += len(shown) == 4
    assert early == (ask == "plain")
    if not STREAM:
        assert places is None and example.pair_index not in shown and 2 <= len(shown) <= 4 and (len(shown) == 4 or not dataset.in_form(example, visit))
        continue
    pairs = dataset.pairs_by_task[example.task_id]
    e, family, task, pair, side = tag(pairs[example.pair_index]["input"])
    assert (e, side) == (1, 0) and tag(pairs[example.pair_index]["output"]) == (e, family, task, pair, 1) and f"joined_{family:03d}" == example.task_id
    tags = [tag(pairs[i]["input"]) for i in shown]
    assert all(t[:2] == (e, family) for t in tags) and (task, pair) not in [t[2:4] for t in tags]
    counts["asked" if task == 0 else "source"] += 1
    if task == 0 and ask in ("beside", "halves"):
        assert [t[2] for t in tags] == [1, 2, 3, 4] and places == ([[0, 1, 2, 3, 0, 0, 0]] * 2 + [[0, 0, 0, 0, 4, 5, 6]] * 2 if ask == "halves" else None)
    else:
        assert {t[2] for t in tags} == {task} and places is None and len(set(shown)) == len(shown) and (len(shown) == 4 if task == 0 and ask == "own" else 2 <= len(shown) <= 4)
for q in random.Random(1).sample([q for q in epochs[1] if q[0] == "regular"], 50):
    assert dataset.build_training_parts(dataset[q], 0, None)[3:] == (None, True)
print("3, 5 ok:", counts)

if STREAM:                                                                     # 4: the questions and their order do not depend on how they are asked
    order = [[q[1], q[2], q[4]] for q in epochs[0] if q[0] == "rearc"]
    assert told.setdefault("order", order) == order, "another form asks other questions"
    print("4 ok: the same questions in the same order as in the forms checked before")
RECORD.write_text(json.dumps(told))

# 6 and 7: a batch with every kind of sequence through the network
loader.augmentor.set_epoch(1), sampler.set_epoch(1)
if STREAM:
    chosen = [q for q in epochs[1] if q[0] == "rearc" and q[2] % 50 < 10][:4] + [q for q in epochs[1] if q[0] == "rearc" and q[2] % 50 >= 10][:4]
else:
    small = lambda q: sum(len(g) * len(g[0]) for i in (*dataset.demonstration_indices(dataset[q], int(q[3])), q[2]) for g in dataset.pairs_by_task[dataset.task_ids[q[1]]][i].values()) < 500  # noqa: E731
    chosen = [q for q in epochs[1] if q[0] == "rearc" and small(q)][:8]
batch = common.collate_examples([dataset[q] for q in chosen], dataset, augment_selector=loader.augmentor.select_for_example)
plan = batch["prefix_layout"].get("code_once_plan")


def run(model, batch):
    return model(batch["input_ids"], batch["example_ids"], dihedral_ids=batch.get("dihedral_ids"), sep_indices=batch["sep_indices"], positions_3d=batch["positions_3d"],
                 cu_seqlens=batch["cu_seqlens"], max_seqlen=int(batch["max_seqlen"]), prefix_layout=batch["prefix_layout"])


if plan is not None and (ask in ("own", "beside", "halves") or like):
    rows = plan["code_place"].tolist()
    usual, many = list(range(7)), torch.bincount(plan["pair_sequence"], minlength=len(chosen)).tolist()
    want = [row for q, n in zip(chosen, many) for row in ([[0, 1, 2, 3, 0, 0, 0]] * 2 + [[0, 0, 0, 0, 4, 5, 6]] * 2 if ask == "halves" and q[2] % 50 < 10 else [usual] * n)]
    assert rows == want
    print("6 ok:", len(rows), "pairs,", sum(r != usual for r in rows), "of them in halves")
model.train()
torch.manual_seed(0)
out = run(model, batch)
loss = out["loss"] + sum(w * out[k] for k, w in (("loop_exit_loss", 0.3), ("code_loss", 1.0)) if out.get(k) is not None)
loss.backward()
without = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
assert torch.isfinite(loss) and all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
print(f"7 ok: loss {float(loss):.3f}, finite gradient; parameters without one: {without or 'none'}")
if ask == "halves":
    model.eval()
    with torch.no_grad():
        before = run(model, batch)["logits"]
        gather, handed = torch.Tensor.gather, []

        def other(self, dim, index, **more):
            """The rows a pair has written and that its sequence is not handed are replaced by noise before the hand-over."""
            if dim == 1 and self.dim() == 3 and index.shape[1] == 7 and self.shape[1] == 7:
                used = torch.zeros(self.shape[:2], dtype=torch.bool).scatter(1, index[:, :, 0], True)
                handed.append(int((~used).sum()))
                self = torch.where(used[:, :, None], self, torch.randn_like(self))
            return gather(self, dim, index, **more)
        torch.Tensor.gather = other
        after = run(model, batch)["logits"]
        torch.Tensor.gather = gather
    assert handed and handed[0] == 4 * 4 * 3 and torch.equal(before, after)
    print(f"7 ok: {handed[0]} codes that are not handed over were replaced, no logit moved")
if len(sys.argv) > 4:
    import train  # noqa: E402
    train.maybe_save_model(model, dataset, challenges, Path(sys.argv[4]), epoch=0)
print("all checks passed")
