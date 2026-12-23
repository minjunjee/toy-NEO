#!/usr/bin/env python3
"""The training sequences with one more operation on the outputs (output_rules.py) against the same sequences without it.

  dump      the batches of some epochs exactly as training draws them, by the code of one copy: <repo> <base|rearc> <out.pt> <epoch> ... [--no-scale] [--cpu]
  compare   <without.pt> <with.pt> <share>   in numpy only, nothing taken from the code under test

Compared: the same tasks in the same order; every input grid the same; a sequence is either the same token for token, or one and the same
operation, a turn or an exchange of two colours, takes every output of the one to that of the other; whatever other turn does the same to all
demonstrations also does the same to the target, and leaving them alone is not among them; both exchanged colours stand in the demonstrations'
outputs; no task meets a turn kept back from it, nor what that turn becomes in another orientation; the share of changed sequences and the kinds come out as drawn; positions of the inputs do not move. With the enlarging of grids on
(rearc), `with` is compared with a dump made with --no-scale: one factor has to fit every grid of a sequence.

    MDLARC_NEO_... [MDLARC_NEO_OUTPUT_RULES=0.5] <venv>/bin/python -I mdlarc_neo_output_rules_check.py dump <repo> base x.pt 1 2
"""
import argparse
import collections
import json
import sys
from pathlib import Path


def dump(repo: Path, setting: str, out: Path, epochs: list, scale: bool, cpu: bool = False) -> None:
    import torch
    sys.path.insert(0, str(repo / "src"))
    import build
    import common
    if cpu:
        build.resolve_device = lambda *a, **k: torch.device("cpu")
    else:
        torch.cuda.set_per_process_memory_fraction(0.03)
    work = Path("/data/minjun_dev/toy-NEO/arc/external/mdl_work")
    spec = json.loads(Path("/data/minjun_dev/toy-NEO/arc/external/mdlARC/specs/data_squeeze/arc1_d384x6.json" if setting == "base" else "/home/minjun_dev/toy-NEO/configs/arc_mdl/repro_rearc_b16.json").read_text())
    options = dict(spec["defaults"], epochs=330, seed=42, d_model=96, n_heads=4, d_ff=192, num_task_embedding_latents=8, checkpoint_path=None,
                   data_path=work / ("neo_on_arc_base_s42" if setting == "base" else "repro_rearc") / "assets/challenges.json")
    if setting == "rearc":
        options.update(rearc_data_path=work / "repro_rearc/assets/rearc_challenges.json")
        if not scale:
            options.update(scale_augmentation=False)
    _, dataset, loader, *_ = build.build_model_and_data(argparse.Namespace(**options))
    assert {e.split for e in dataset.examples} == {"train"}
    held = [t for t, pairs in dataset.test_pairs_by_task.items() if any("output" in p and p["output"] is not None for p in pairs)]
    print(f"{len(dataset.pairs_by_task)} tasks; test pairs that come with an output in the training file: {len(held)}")
    if hasattr(loader.augmentor, "prepare_training_schedule"):
        loader.augmentor.prepare_training_schedule(loader.batch_sampler)
    kept = {}
    for epoch in epochs:
        loader.augmentor.set_epoch(epoch); loader.batch_sampler.set_epoch(epoch)
        rows = []
        for batch in loader:
            cuts = batch["cu_seqlens"].tolist()
            for i, (a, b) in enumerate(zip(cuts[:-1], cuts[1:])):
                rows.append((batch["task_ids"][i], batch["input_ids"][a:b].numpy().copy(), int(batch["sep_indices"][i]), batch["positions_3d"][a:b].numpy().copy(), int(batch["dihedral_ids"][i])))
        kept[epoch] = rows
        print(f"epoch {epoch}: {len(rows)} sequences, {sum(len(r[1]) for r in rows)} tokens", flush=True)
    kept_back = {}
    if getattr(dataset, "output_rules", 0.0):
        import output_rules
        kept_back = {t: output_rules.kept_back(t) for t in dataset.pairs_by_task}
    torch.save({"epochs": kept, "kept back": kept_back, "line": common.NEXT_LINE_TOKEN_ID, "between": common.IO_SEPARATOR_TOKEN_ID, "end": common.END_PAIR_TOKEN_ID, "start": common.START_TOKEN_ID,
                "share": float(getattr(dataset, "output_rules", 0.0)), "longest": dataset.max_seq_len}, out)


def compare(without: Path, with_: Path, share: float) -> None:
    import numpy as np
    import torch
    old, new = (torch.load(p, weights_only=False) for p in (without, with_))
    assert old["share"] == 0 and new["share"] == share, (old["share"], new["share"])
    line, between, end, start = (new[k] for k in ("line", "between", "end", "start"))

    def grids(tokens):
        """The grids of a sequence, input and output in turn, and where each one starts and ends."""
        assert tokens[0] == start
        out, rows, row, at = [], [], [], 1
        for i, t in enumerate(tokens[1:].tolist(), 1):
            if t < 10:
                row.append(t)
            else:
                rows.append(row); row = []
                if t != line:
                    assert t == (between if len(out) % 2 == 0 else end) and len({len(r) for r in rows}) == 1
                    out.append((np.array(rows), at, i + 1)); rows, at = [], i + 1
        assert not row and not rows and len(out) % 2 == 0
        return out

    turns = {"as it is": lambda g: g, "quarter": lambda g: np.rot90(g, -1), "half": lambda g: np.rot90(g, 2), "three quarters": lambda g: np.rot90(g, 1),
             "left-right": np.fliplr, "up-down": np.flipud, "main diagonal": lambda g: g.T, "other diagonal": lambda g: np.rot90(g, 2).T}
    same = lambda a, b: a.shape == b.shape and bool((a == b).all())  # noqa: E731
    by_number, undo = list(turns.values()), [0, 3, 2, 1, 4, 5, 6, 7]                       # the order of the code under test; a quarter is undone by three
    probe = np.arange(6).reshape(2, 3)
    assert all(same(by_number[undo[i]](f(probe)), probe) for i, f in enumerate(by_number))
    held = new["kept back"]
    # What a turn becomes when the grids are first brought into the orientation w: undo w, turn, w again.
    looks = lambda t, w: next(n for n in range(8) if same(by_number[n](probe), by_number[w](by_number[t](by_number[undo[w]](probe)))))  # noqa: E731
    seen_as = {t: {looks(t, w) for w in range(8)} for t in range(1, 8)}
    if share:
        times = collections.Counter(t for some in held.values() for t in some)
        assert all(some and set(some) == set().union(*(seen_as[t] for t in some)) for some in held.values()), "a turn kept back, but not what it becomes in another orientation"
        assert len(times) == 7 and min(times.values()) > 0.7 * max(times.values()) and max(times.values()) < 0.4 * len(held)
    said, kinds, pairs_of, scaled = collections.Counter(), collections.Counter(), collections.Counter(), collections.Counter()
    tokens_old = tokens_new = 0
    assert old["epochs"].keys() == new["epochs"].keys()
    for epoch, rows in old["epochs"].items():
        others = new["epochs"][epoch]
        assert [r[0] for r in rows] == [r[0] for r in others], "other tasks or another order"
        for (task, a, sep_a, place_a, view_a), (_, b, sep_b, place_b, view_b) in zip(rows, others):
            assert view_a == view_b
            tokens_old += len(a); tokens_new += len(b)
            assert b[sep_b] == between and len(b) <= new["longest"]
            ga, gb = grids(a), grids(b)
            assert len(ga) == len(gb) and gb[-2][2] - 1 == sep_b, task
            tall, wide = (gb[0][0].shape[k] / ga[0][0].shape[k] for k in (0, 1))
            assert tall == int(tall) and wide == int(wide)
            tall, wide = int(tall), int(wide)
            small = []
            for g, *_ in gb:
                assert max(g.shape) <= 30 and g.shape[0] % tall == 0 and g.shape[1] % wide == 0
                small.append(g[::tall, ::wide]); assert same(np.kron(small[-1], np.ones((tall, wide), dtype=int)), g)
            scaled[tall, wide] += 1
            assert all(same(ga[i][0], small[i]) for i in range(0, len(ga), 2)), (task, "an input has changed")
            if (tall, wide) == (1, 1):
                for i in range(0, len(ga), 2):
                    pa, pb = place_a[ga[i][1]: ga[i][2]], place_b[gb[i][1]: gb[i][2]]
                    assert (pa == pb).all(), (task, "positions of an input have moved")
            before, after = [ga[i][0] for i in range(1, len(ga), 2)], small[1::2]
            if all(same(x, y) for x, y in zip(before, after)):
                assert (tall, wide) != (1, 1) or (a == b).all()
                said["unchanged"] += 1
                continue
            for t in {n for kept in held[task] for n in seen_as[kept]}:             # a turn kept back, in whatever orientation
                assert not all(same(by_number[t](x), y) for x, y in zip(before, after)), (task, "a turn kept back")
            fits = [n for n, f in turns.items() if all(same(f(x), y) for x, y in zip(before[:-1], after[:-1]))]
            if fits:
                assert "as it is" not in fits, (task, "the demonstrations do not show it")
                assert all(same(turns[n](before[-1]), after[-1]) for n in fits), (task, "the demonstrations leave the target open")
                if all(x.shape == y.shape for x, y in zip(before[:-1], after[:-1])):      # does an exchange fit the demonstrations as well?
                    differ = np.concatenate([np.stack([x[x != y], y[x != y]], 1) for x, y in zip(before[:-1], after[:-1])])
                    two = sorted(set(differ.flatten().tolist()))
                    if len(two) == 2:
                        swap = np.arange(10); swap[two] = two[::-1]
                        if all(same(swap[x], y) for x, y in zip(before[:-1], after[:-1])):
                            assert same(swap[before[-1]], after[-1]), (task, "a turn or an exchange, and the target tells them apart")
                said["turn"] += 1; kinds[fits[0] if len(fits) == 1 else "several alike"] += 1
                continue
            differ = np.concatenate([np.stack([x[x != y], y[x != y]], 1) for x, y in zip(before, after) if x.shape == y.shape])
            two = sorted(set(differ.flatten().tolist()))
            assert len(two) == 2, (task, two)
            swap = np.arange(10); swap[two] = two[::-1]
            assert all(same(swap[x], y) for x, y in zip(before, after)), task
            shown = set(np.concatenate([x.flatten() for x in before[:-1]]).tolist())
            assert set(two) <= shown, (task, "a colour the demonstrations do not show")
            said["exchange"] += 1; pairs_of[tuple(two)] += 1
    n = sum(said.values())
    print(f"{n} sequences: {dict(said)}; changed {100 * (1 - said['unchanged'] / n):.1f}% for a share of {100 * share:.0f}%; tokens {tokens_new / tokens_old:.4f} of what they were")
    print("turns", dict(kinds)); print("colour pairs exchanged", len(pairs_of), "of 45, each", min(pairs_of.values(), default=0), "to", max(pairs_of.values(), default=0), "times"); print("factors of enlarging", dict(scaled))
    if share:
        assert 0.8 * share < 1 - said["unchanged"] / n <= share + 0.03 and 0.35 < said["turn"] / (said["turn"] + said["exchange"]) < 0.65
        single = [kinds[k] for k in turns if k != "as it is"]
        assert min(single) > 0.5 * max(single)
    print("data checks passed")


if __name__ == "__main__":
    if sys.argv[1] == "dump":
        flags = [a for a in sys.argv[2:] if a.startswith("--")]
        repo, setting, out, *epochs = [a for a in sys.argv[2:] if not a.startswith("--")]
        dump(Path(repo), setting, Path(out), [int(e) for e in epochs], "--no-scale" not in flags, "--cpu" in flags)
    else:
        compare(Path(sys.argv[2]), Path(sys.argv[3]), float(sys.argv[4]))
