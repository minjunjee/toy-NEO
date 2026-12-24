#!/usr/bin/env python3
"""A sleep of its own for every task: from the same trained weights, train all parts on one task's demonstration pairs
seen through the views (symmetries and colour permutations), answer its tests, then throw the changed weights away.

Training on a task. A batch is `--batch` views of the task drawn at random; in each, every demonstration pair is
predicted from the mean of the programmer's codes of the other pairs, as in the run's own training. Nothing is replayed:
the weights are dropped after the task, so nothing can be forgotten. `--code` changes where the code comes from: `all`
uses the programmer's reading of all the pairs of the view, the predicted one included (what is used when answering);
`free` gives every view a code vector of its own, started from that reading and trained together with the weights, and
answers with it; `both` adds the losses of `others` and `all`.

Answering. For each of the first `--votes` views the code is the mean of the programmer's codes of all the demonstration
pairs (optionally moved by `--fit-steps` steps of Adam on them), the test inputs are executed under it, the predictions
are mapped back and voted. Reported: the first view alone, the most frequent grid (vote1), either of the two most
frequent (vote2); each a mean over tasks of the share of the task's tests solved. `--steps 0` answers with the trained
weights unchanged. Test answers are read only to score.

Scoring the guesses (`--scores`). A count only says how many views produced exactly this grid. Here every view also says how
probable it finds every guess: the guess is drawn the way the view sees the task, and the log-probabilities the view's
prediction gives to its cells are added up over the canvas. A guess's score is the mean of that over the views. Reported as
soft1 and soft2 (the best and the two best scored guesses), and saved next to the result (`.scores.npz`): the distinct
guesses, their counts, the view-by-guess table of log-probabilities, and for the three most frequent output shapes among
the guesses and the shape of the test input, every view's log-probability of each colour at each cell, so that a guess of
another run can be scored by this one later.

Checking the guesses against the demonstration pairs (`--check`, with `--scores`). A score asks how probable the model finds
a guess. The check asks the opposite question: if the guess were right, the test input and the guess would be one more
example of the task's rule. So the programmer reads (test input, guess) as a pair, and the executor runs the demonstration
inputs under that code alone; the check of a guess is the log-probability the demonstration outputs get, a mean over the
pairs and over the first `--check-views` views. A guess that follows another rule gives a code that does not reproduce
the demonstration pairs. Done for the `--check-guesses` most frequent guesses; saved as `check` (views, guesses, pairs).

    python scripts/arc/sleep_per_task.py --run runs/arc16_programmer_s0 --split evaluation --steps 200 --shard 0/4 --out runs/arc16_programmer_s0/per_task_s200.json
    python scripts/arc/sleep_per_task.py --merge 4 --out runs/arc16_programmer_s0/per_task_s200.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts" / "arc"))

from core.registry import DATASETS, METHODS, MODELS, build  # noqa: E402
from data.arc_tasks import transform  # noqa: E402
from evals.arc import autocast, crop, fit_codes, log_probabilities, predict, read_codes, score_guesses, undo, view  # noqa: E402
from evaluate import load_run  # noqa: E402


def enlarged(canvases: np.ndarray, symmetry: int, table: np.ndarray, scale: int) -> np.ndarray:
    """A view of the grids with every cell drawn as a scale x scale block (after the symmetry and the colour permutation)."""

    out = view(canvases, symmetry, table)
    if scale == 1:
        return out
    size = out.shape[-1]
    for i, canvas in enumerate(out):
        g = np.kron(crop(canvas), np.ones((scale, scale), dtype=np.uint8))
        out[i] = 10
        out[i, : g.shape[0], : g.shape[1]] = g
    return out


def shrunk(canvas: np.ndarray, symmetry: int, table: np.ndarray, scale: int) -> np.ndarray | None:
    """Undo `enlarged` on a predicted canvas; None when the prediction is not made of whole blocks of one colour."""

    if scale > 1:
        g = crop(canvas)
        if g is None or g.shape[0] % scale or g.shape[1] % scale:
            return None
        blocks = g.reshape(g.shape[0] // scale, scale, g.shape[1] // scale, scale)
        small = blocks[:, 0, :, 0]
        if not (blocks == small[:, None, :, None]).all():
            return None
        canvas = np.full_like(canvas, 10)
        canvas[: small.shape[0], : small.shape[1]] = small
    return undo(canvas, symmetry, table)


def fits(canvases: np.ndarray, scale: int) -> bool:
    size = canvases.shape[-1]
    return all(max(crop(c).shape) * scale <= size for c in canvases)


def seen_shape(canvas: np.ndarray, symmetry: int) -> tuple[int, int]:
    h, w = crop(canvas).shape
    return (h, w) if symmetry % 2 == 0 else (w, h)


def moved(xs: np.ndarray, ys: np.ndarray, symmetry: int, table: np.ndarray, rng: np.random.Generator, scale_max: int, also: np.ndarray | None = None,
          still: float = 0.25) -> tuple[np.ndarray, np.ndarray, int]:
    """The pairs seen through a symmetry and a colour permutation, enlarged by one factor for all of them and each placed at an offset of
    its own (the output where its input is), as the training data does it. `also`: more grids that must fit at the chosen enlargement."""

    size = xs.shape[-1]
    dx, dy = [seen_shape(c, symmetry) for c in xs], [seen_shape(c, symmetry) for c in ys]
    largest = max(max(d) for d in dx + dy + ([seen_shape(c, symmetry) for c in also] if also is not None else []))
    scale, shift = 1, False
    if rng.random() >= still:
        scale, shift = int(rng.integers(1, max(1, min(scale_max, size // largest)) + 1)), True
    out_x, out_y = np.empty_like(xs), np.empty_like(ys)
    for i in range(len(xs)):
        tall, wide = max(dx[i][0], dy[i][0]), max(dx[i][1], dy[i][1])
        offset = (int(rng.integers(0, size - scale * tall + 1)), int(rng.integers(0, size - scale * wide + 1))) if shift else (0, 0)
        gx, gy = crop(xs[i]), crop(ys[i])
        out_x[i] = transform(gx, gx.shape[0], gx.shape[1], symmetry, table, size, scale, offset)
        out_y[i] = transform(gy, gy.shape[0], gy.shape[1], symmetry, table, size, scale, offset)
    return out_x, out_y, scale


def moved_tests(tests: np.ndarray, ys: np.ndarray, symmetry: int, table: np.ndarray, rng: np.random.Generator, scale: int, offsets: list | None = None) -> np.ndarray:
    """Test inputs at the same enlargement, each at an offset that leaves room for an output as large as the largest demonstration output.
    The offsets are appended to `offsets` when given."""

    size = tests.shape[-1]
    outs = [seen_shape(c, symmetry) for c in ys]
    tall_out, wide_out = max(d[0] for d in outs), max(d[1] for d in outs)
    out = np.empty_like(tests)
    for i, canvas in enumerate(tests):
        g = crop(canvas)
        h, w = seen_shape(canvas, symmetry)
        offset = (int(rng.integers(0, size - scale * max(h, tall_out) + 1)), int(rng.integers(0, size - scale * max(w, wide_out) + 1)))
        out[i] = transform(g, g.shape[0], g.shape[1], symmetry, table, size, scale, offset)
        if offsets is not None:
            offsets.append(offset)
    return out


def merge(out: Path, shards: int) -> None:
    parts = [json.loads(out.with_suffix(f".shard{i}.json").read_text()) for i in range(shards)]
    tasks = sorted((task for part in parts for task in part["per_task"]), key=lambda task: task["index"])
    result = {**{k: v for k, v in parts[0].items() if k not in ("per_task", "shard")}, "tasks": len(tasks)}
    for key in ("first_view", "vote1", "vote2", "cell_vote", "cell_or_vote1", "cell_or_vote2", "soft1", "soft2"):
        if all(key in task for task in tasks):
            result[key] = float(np.mean([task[key] for task in tasks]))
    result["seconds_per_task"] = float(np.mean([task["seconds"] for task in tasks]))
    result["per_task"] = tasks
    saved = [out.with_suffix(f".shard{i}.scores.npz") for i in range(shards)]
    if all(path.exists() for path in saved):          # the guesses and their scores of all shards in one file
        together = {}
        for path in saved:
            with np.load(path) as f:
                together.update({key: f[key] for key in f.files})
        np.savez_compressed(out.with_suffix(".scores.npz"), **together)
        for path in saved:
            path.unlink()
    out.write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "per_task"}, indent=1))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--split", default="evaluation")
    parser.add_argument("--file", help="the task file of --split, when the run's config does not name one")
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--eval-batch", type=int, default=128)
    parser.add_argument("--max-pairs", type=int, default=64, help="at most this many pairs in a training step: tasks with many demonstration pairs use fewer views per step")
    parser.add_argument("--lr", type=float, default=1.0e-4)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--anchor", type=float, default=0.0, help="pull the weights back to where the task's training started: this times the summed "
                        "squared distance of every weight from its starting value is added to the loss (0: off)")
    parser.add_argument("--code", choices=("others", "all", "free", "both"), default="others",
                        help="where a pair's code comes from while training on the task: the programmer's reading of the other pairs (as in pretraining), its "
                             "reading of all the pairs, a free vector per view started from that reading and trained with the weights, or the first two together")
    parser.add_argument("--code-lr", type=float, default=0.01, help="learning rate of the free codes")
    parser.add_argument("--votes", type=int, default=64)
    parser.add_argument("--symmetries", type=int, help="symmetries used for the views, when the run was trained with fewer")
    parser.add_argument("--color-perms", type=int, help="colour permutations to draw the views from, when the run was trained with fewer")
    parser.add_argument("--code-init", choices=("read", "first", "random"), default="read",
                        help="start of a free code: the programmer's reading of that view, its reading of the task as given for every view, or a random "
                             "vector of the same length as the readings (no programmer: what a learned task token starts from)")
    parser.add_argument("--moved", action="store_true", help="for a run trained with enlarged and shifted episodes: train every step on views enlarged "
                        "and shifted at random, and answer with --copies such renderings of every view")
    parser.add_argument("--scale-max", type=int, default=3)
    parser.add_argument("--copies", type=int, default=4, help="with --moved: renderings of every view that vote (the first is the view as it is)")
    parser.add_argument("--scales", type=int, default=1, help="also use views with every cell enlarged up to this factor, for tasks whose grids then still fit the canvas")
    parser.add_argument("--colors", type=int, default=8, help="colour permutations used for the views (the first of the run's own)")
    parser.add_argument("--fit-steps", type=int, default=0)
    parser.add_argument("--fit-lr", type=float, default=0.05)
    parser.add_argument("--max-tasks", type=int)
    parser.add_argument("--every", type=int, default=1, help="use every k-th task only, for quick comparisons of settings")
    parser.add_argument("--offset", type=int, default=0, help="with --every k, which of the k interleaved subsets (0 to k-1)")
    parser.add_argument("--shard", default="0/1")
    parser.add_argument("--merge", type=int, help="combine this many shard files written under --out")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--loops", type=int, help="refining passes of the executor during the sleep and when answering, for a run trained with one pass")
    parser.add_argument("--passes", type=int, help="for a run trained with several refining passes: use this many while training on the task and when answering")
    parser.add_argument("--answer-passes", type=int, help="for a run trained with several refining passes: use this many when answering only")
    parser.add_argument("--dump", type=Path, help="folder to save, for every task, the test inputs, the answers and the most frequent guess of each test")
    parser.add_argument("--scores", action="store_true", help="score every distinct guess by the log-probability all the views give it (soft1, soft2) "
                        "and save the guesses, the scores and the per-cell tables next to the result")
    parser.add_argument("--check", action="store_true", help="with --scores: read (test input, guess) as a pair and score how well its code reproduces the demonstration pairs")
    parser.add_argument("--check-views", type=int, default=8)
    parser.add_argument("--check-guesses", type=int, default=64)
    parser.add_argument("--compile", action="store_true", help="compile the programmer and the executor once (weights are reset in place, so the compiled code stays valid)")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.merge:
        merge(args.out, args.merge)
        return
    shard, shards = (int(v) for v in args.shard.split("/"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, config, step = load_run(args.run, device, args.checkpoint)
    if args.loops:        # give a one-pass model refining passes for the sleep: they enter through a gate that starts at zero
        grown = build(MODELS, {**config["model"], "loops": args.loops, "loop_detach": False, "loop_gate": True}).to(device)
        missing = grown.load_state_dict(model.state_dict(), strict=False).missing_keys
        assert missing in ([], ["carry_gate"]), missing
        model = grown.eval()
    trained_passes = model.loops
    views_of_run = {"color_perms": len(build(DATASETS, {**config["data"], "evals": {}}).tables), "symmetries": config["data"].get("symmetries", 8)}
    block = {**config["data"], "color_perms": args.color_perms or views_of_run["color_perms"], "symmetries": args.symmetries or views_of_run["symmetries"]}
    if args.file:
        block["evals"] = {**block.get("evals", {}), args.split: args.file}
    data = build(DATASETS, block)
    method = build(METHODS, config["method"])
    file = data.eval_tasks(args.split)
    tasks = len(file["names"]) if args.max_tasks is None else min(args.max_tasks, len(file["names"]))
    plain_views = [(s, c, 1) for c in range(min(args.colors, len(data.tables))) for s in range(data.symmetries)]
    trained = {key: value.clone() for key, value in model.state_dict().items()}
    if args.compile and device.type == "cuda":
        for part in (model.programmer, model.executor):
            part.forward = torch.compile(part.forward)
    tensor = lambda a: torch.from_numpy(np.ascontiguousarray(a)).long().to(device)  # noqa: E731
    generator = torch.Generator(device="cpu").manual_seed(args.seed)
    rng = np.random.default_rng([args.seed, shard])
    per_task, saved = [], {}
    chosen = [t for t in range(tasks) if t % args.every == args.offset]
    for place, t in enumerate(chosen):
        if place % shards != shard:
            continue
        started = time.monotonic()
        demo_x, demo_y = file["demo_inputs"][file["demo_task"] == t], file["demo_outputs"][file["demo_task"] == t]
        test_x, test_y = file["test_inputs"][file["test_task"] == t], file["test_outputs"][file["test_task"] == t].astype(np.uint8)
        # views: the symmetries and colour permutations, and with --scales the same again with every cell enlarged, where everything fits
        views = list(plain_views)
        for scale in range(2, args.scales + 1):
            if fits(demo_x, scale) and fits(demo_y, scale) and fits(test_x, scale):
                views += [(s, c, scale) for s, c, _ in plain_views]
        seen_x = tensor(np.stack([enlarged(demo_x, s, data.tables[c], k) for s, c, k in views]))          # (V,n,S,S)
        seen_y = tensor(np.stack([enlarged(demo_y, s, data.tables[c], k) for s, c, k in views]))
        model.load_state_dict(trained)
        model.loops = args.passes or trained_passes
        free = None
        if args.code == "free":          # one code of its own for every view, started from what the trained programmer reads in all the pairs
            model.eval()
            pairs = len(demo_x)
            free = torch.cat([read_codes(model, seen_x[i: i + 16].flatten(0, 1), seen_y[i: i + 16].flatten(0, 1), args.eval_batch).view(-1, pairs, model.code_dim).mean(dim=1)
                              for i in range(0, len(views), 16)])
            if args.code_init == "first":
                free = free[:1].expand(len(views), -1).clone()
            elif args.code_init == "random":
                noise = torch.randn(free.shape, generator=generator).to(device)
                free = noise / noise.norm(dim=-1, keepdim=True) * free.norm(dim=-1, keepdim=True)
            free.requires_grad_(True)
        if args.steps:
            model.train()
            groups = [{"params": list(model.parameters()), "lr": args.lr, "weight_decay": args.weight_decay}]
            if free is not None:
                groups.append({"params": [free], "lr": args.code_lr, "weight_decay": 0.0})
            optimizer = torch.optim.AdamW(groups)
            anchored = [(p, trained[name].to(device)) for name, p in model.named_parameters() if name in trained] if args.anchor else []
            size = max(2, min(args.batch, args.max_pairs // len(demo_x)))
            for k in range(args.steps):
                pick = torch.randint(0, len(views), (size,), generator=generator).to(device)
                batch = {"inputs": seen_x[pick], "outputs": seen_y[pick], "task": torch.full((size,), -1, device=device), "variant": pick}
                if args.moved:
                    drawn = [moved(demo_x, demo_y, views[v][0], data.tables[views[v][1]], rng, args.scale_max) for v in pick.tolist()]
                    batch["inputs"], batch["outputs"] = tensor(np.stack([d[0] for d in drawn])), tensor(np.stack([d[1] for d in drawn]))
                optimizer.zero_grad(set_to_none=True)
                with autocast(device):
                    loss = torch.zeros((), device=device)
                    if args.code in ("others", "both"):       # every pair from the programmer's code of the other pairs, as in the run's own training
                        loss = loss + method.compute_loss(model, batch, k).total
                    if args.code in ("free", "all", "both"):  # every pair from one code for the whole view
                        x, y = batch["inputs"].flatten(0, 1), batch["outputs"].flatten(0, 1)
                        state = model.encoder(x)
                        if args.code == "free":
                            whole = free[pick]
                        else:                                 # the programmer's code of all the pairs, the predicted pair included: what is used to answer
                            whole = model.programmer(state, model.encoder(y)).flatten(1).float().view(size, len(demo_x), -1).mean(dim=1)
                        logits = model.run(state, whole.repeat_interleave(len(demo_x), dim=0))[-1]
                        loss = loss + torch.nn.functional.cross_entropy(logits.float().flatten(0, 2), y.flatten())
                if anchored:
                    loss = loss + args.anchor * sum((p.float() - start.float()).pow(2).sum() for p, start in anchored)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
        model.eval()
        model.loops = args.answer_passes or args.passes or trained_passes
        keep = list(range(min(args.votes, len(plain_views)))) + list(range(len(plain_views), len(views)))     # the views that vote
        used = [views[i] for i in keep]
        v, n = len(used), len(demo_x)
        vx, vy = seen_x[keep].flatten(0, 1), seen_y[keep].flatten(0, 1)
        owner = torch.arange(v, device=device).repeat_interleave(n)
        own = read_codes(model, vx, vy, args.eval_batch).view(v, n, -1)
        code = own.mean(dim=1) if free is None else free.detach()[keep]
        # checks that need no answers, on the first view: demonstration pairs reproduced from the other pairs' code, and from all pairs' code
        others = (own[0].sum(dim=0, keepdim=True) - own[0]) / max(n - 1, 1)
        demo_others = float(predict(model, seen_x[0], others, args.eval_batch).eq(seen_y[0]).flatten(1).all(dim=1).float().mean())
        demo_all = float(predict(model, seen_x[0], code[:1].expand(n, -1), args.eval_batch).eq(seen_y[0]).flatten(1).all(dim=1).float().mean())
        del own
        if args.fit_steps:
            code = fit_codes(model, vx, vy, owner, code, args.fit_steps, args.fit_lr, args.eval_batch)
        seen_tests = tensor(np.stack([enlarged(test_x, s, data.tables[c], k) for s, c, k in used]))        # (V,q,S,S)
        q = len(test_x)
        logp = more_logp = None             # with --scores: the log-probabilities of every view, to score the guesses
        if args.scores:
            logp = log_probabilities(model, seen_tests.flatten(0, 1), code.repeat_interleave(q, dim=0), args.eval_batch).view(v, q, *test_y.shape[1:], -1)
            guess = logp.argmax(dim=-1).cpu().numpy().astype(np.uint8)
        else:
            guess = predict(model, seen_tests.flatten(0, 1), code.repeat_interleave(q, dim=0), args.eval_batch).view(v, q, *test_y.shape[1:]).cpu().numpy().astype(np.uint8)
        more, more_guess, more_at = [], None, []          # further renderings of every voting view, enlarged and shifted at random
        if args.moved and args.copies > 1:
            mx, my, mt, of_view = [], [], [], []
            for i, (s_, c_, _) in enumerate(used):
                for _ in range(args.copies - 1):
                    x_, y_, k_ = moved(demo_x, demo_y, s_, data.tables[c_], rng, args.scale_max, also=test_x, still=0.0)
                    at: list = []
                    mx.append(x_); my.append(y_); mt.append(moved_tests(test_x, demo_y, s_, data.tables[c_], rng, k_, at)); more_at.append(at)
                    more.append((s_, c_, k_)); of_view.append(i)
            if free is None:
                read = read_codes(model, tensor(np.stack(mx)).flatten(0, 1), tensor(np.stack(my)).flatten(0, 1), args.eval_batch).view(len(more), n, -1).mean(dim=1)
            else:
                read = code[torch.tensor(of_view, device=device)]
            if args.scores:
                more_logp = log_probabilities(model, tensor(np.stack(mt)).flatten(0, 1), read.repeat_interleave(q, dim=0), args.eval_batch).view(len(more), q, *test_y.shape[1:], -1)
                more_guess = more_logp.argmax(dim=-1).cpu().numpy().astype(np.uint8)
            else:
                more_guess = predict(model, tensor(np.stack(mt)).flatten(0, 1), read.repeat_interleave(q, dim=0), args.eval_batch).view(len(more), q, *test_y.shape[1:]).cpu().numpy().astype(np.uint8)
        first, one, two, misses, ballots, by_cell, shown, soft, scored = [], [], [], [], [], [], [], [], []
        for j in range(q):
            answer = test_y[j].tobytes()
            back = [shrunk(guess[i, j], s, data.tables[c], k) for i, (s, c, k) in enumerate(used)]
            back += [shrunk(more_guess[i, j], s, data.tables[c], k) for i, (s, c, k) in enumerate(more)]
            # a vote cell by cell: among the views that agree on the most frequent output shape, the most frequent colour of every cell
            valid = [b for b in back if b is not None]
            cell_grid = None
            if valid:
                shapes = Counter(((b != 10).sum(axis=0)[0], (b != 10).sum(axis=1)[0]) for b in valid)
                shape = shapes.most_common(1)[0][0]
                same = np.stack([b for b in valid if ((b != 10).sum(axis=0)[0], (b != 10).sum(axis=1)[0]) == shape])
                counts_by_colour = np.stack([(same == colour).sum(axis=0) for colour in range(11)])
                cell_grid = counts_by_colour.argmax(axis=0).astype(np.uint8).tobytes()
            back = [None if b is None else b.tobytes() for b in back]
            tally = Counter(b for b in back if b is not None)
            counts = tally.most_common(2)
            top = [grid for grid, _ in counts]
            # the five most frequent guesses as (digest of the grid, number of views, is it the answer), so runs can be voted together later
            ballots.append([[hashlib.md5(grid).hexdigest()[:16], int(count), grid == answer] for grid, count in tally.most_common(5)])
            shown.append(np.frombuffer(top[0], dtype=np.uint8).reshape(test_y[j].shape) if top else np.full_like(test_y[j], 10))
            if args.scores:
                soft.append([False, False])
                scored.append([])
            if args.scores and tally:
                # every distinct guess scored by all the views: the mean, over the views that can hold it, of the log-probability they give it
                ordered = tally.most_common()
                grids = [np.frombuffer(grid, dtype=np.uint8).reshape(test_y[j].shape) for grid, _ in ordered]
                placed = [(s, c, k, (0, 0)) for s, c, k in used] + [(s, c, k, more_at[i][j]) for i, (s, c, k) in enumerate(more)]
                table, kept = score_guesses(logp[:, j] if more_logp is None else torch.cat([logp[:, j], more_logp[:, j]]), placed, data.tables, grids,
                                            also=(crop(test_x[j]).shape,))
                mean = np.nanmean(table, axis=0)
                ranked = np.argsort(-mean)
                best = [ordered[i][0] for i in ranked[:2]]
                soft[-1] = [best[0] == answer, answer in best]
                scored[-1] = [[hashlib.md5(ordered[i][0]).hexdigest()[:16], float(mean[i]), int(ordered[i][1]), ordered[i][0] == answer] for i in ranked[:5]]
                key = f"{t}_{j}_"
                saved[key + "grids"], saved[key + "table"], saved[key + "answer"] = np.stack(grids), table, test_y[j]      # the answer only to score later
                saved[key + "count"] = np.array([count for _, count in ordered], dtype=np.int32)
                saved[key + "right"] = np.array([grid == answer for grid, _ in ordered])
                for number, (shape, (colour, rest, holds)) in enumerate(kept.items()):
                    saved[f"{key}shape{number}"], saved[f"{key}cells{number}"], saved[f"{key}rest{number}"], saved[f"{key}holds{number}"] = np.array(shape), colour, rest, holds
                if args.check:
                    # the guess as one more example: the code the programmer reads in (test input, guess) has to reproduce the demonstration pairs
                    some = grids[: args.check_guesses]
                    check = np.zeros((min(args.check_views, v), len(some), n), dtype=np.float32)
                    for w in range(check.shape[0]):
                        s_, c_, k_ = used[w]
                        drawn = tensor(enlarged(np.stack(some), s_, data.tables[c_], k_))                                    # (C,S,S): the guesses as this view sees them
                        read = read_codes(model, seen_tests[w, j].expand(len(some), -1, -1), drawn, args.eval_batch)       # (C,D)
                        for i in range(n):
                            logp_demo = log_probabilities(model, seen_x[keep[w], i].expand(len(some), -1, -1), read, args.eval_batch)
                            check[w, :, i] = logp_demo.gather(-1, seen_y[keep[w], i].expand(len(some), -1, -1)[..., None]).sum(dim=(1, 2, 3)).cpu().numpy()
                    saved[key + "check"] = check
            first.append(back[0] == answer)
            one.append(bool(top) and top[0] == answer)
            two.append(answer in top)
            # [the cell-by-cell grid is right, it or the most frequent whole grid is right, either of those or the second most frequent is right]
            by_cell.append([cell_grid == answer, cell_grid == answer or (bool(top) and top[0] == answer), cell_grid == answer or answer in top])
            # how the most frequent guess misses: -1 no valid guess, -2 wrong shape, else the number of wrong cells; and how many views agree on it
            if not top:
                misses.append([-1, 0])
            else:
                best = np.frombuffer(top[0], dtype=np.uint8).reshape(test_y[j].shape)
                shape_right = ((best != 10) == (test_y[j] != 10)).all()
                misses.append([int((best != test_y[j]).sum()) if shape_right else -2, int(counts[0][1])])
        if device.type == "cuda":
            torch.cuda.synchronize()
        per_task.append({"index": t, "name": str(file["names"][t]), "pairs": int(n), "tests": int(q), "first_view": float(np.mean(first)),
                         "vote1": float(np.mean(one)), "vote2": float(np.mean(two)), "seconds": time.monotonic() - started, "top_guess": misses, "ballots": ballots,
                         "cell_vote": float(np.mean([b[0] for b in by_cell])), "cell_or_vote1": float(np.mean([b[1] for b in by_cell])),
                         "cell_or_vote2": float(np.mean([b[2] for b in by_cell])),
                         "demo_from_others": demo_others, "demo_from_all": demo_all})
        if args.scores:      # soft1, soft2: the best and the two best scored guesses; scored: the five best as (digest, score, views, is it the answer)
            per_task[-1].update({"soft1": float(np.mean([x[0] for x in soft])), "soft2": float(np.mean([x[1] for x in soft])), "scored": scored})
        if args.dump:
            args.dump.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(args.dump / f"task{t:03d}.npz", demo_inputs=demo_x, demo_outputs=demo_y, test_inputs=test_x, answers=test_y, guesses=np.stack(shown))
        if len(per_task) % 20 == 0:
            extra = f", soft2 {100 * np.mean([p['soft2'] for p in per_task]):.1f}%" if args.scores else ""
            print(f"{len(per_task)} tasks, vote2 so far {100 * np.mean([p['vote2'] for p in per_task]):.1f}%{extra}, {np.mean([p['seconds'] for p in per_task]):.1f} s per task", flush=True)
    result = {"run": args.run.name, "step": step, "split": args.split, "sleep_steps": args.steps, "batch": args.batch, "lr": args.lr, "votes": args.votes,
              "fit_steps": args.fit_steps, "every": args.every, "code": args.code, "code_init": args.code_init, "scales": args.scales, "loops": args.loops, "passes": args.passes, "answer_passes": args.answer_passes, "moved": args.moved, "copies": args.copies, "shard": args.shard, "per_task": per_task}
    target = args.out if shards == 1 else args.out.with_suffix(f".shard{shard}.json")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(result, indent=1) + "\n")
    if args.scores:
        np.savez_compressed(target.with_suffix(".scores.npz"), **saved)
    if shards == 1:
        merge_one = {key: float(np.mean([p[key] for p in per_task])) for key in ("first_view", "vote1", "vote2", "seconds") + (("soft1", "soft2") if args.scores else ())}
        print(json.dumps(merge_one, indent=1))


if __name__ == "__main__":
    main()
