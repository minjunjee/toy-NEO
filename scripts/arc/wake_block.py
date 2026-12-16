#!/usr/bin/env python3
"""The wake phase of the complete method on ARC tasks, for a step-program model (models/neo_arc_l2t.py). The model's weights
are the confirmed snapshot; every task is met once and handled in the order of the method:

  1. reuse   weights frozen, known codes only: in every view the programmer's program (codes of the codebook) is run on the
             demonstration pairs. The task is explained by known codes when the program reproduces every pair in at least
             `--accept` of the views.
  2. new     weights frozen, a fast memory of new codes: per view one free code per step, started at the programmer's
             proposals, is fitted to the demonstration pairs (Adam on the codes only). Accepted as in 1. The fitted codes of
             the plain view are the task's new codes, to be put into the codebook before the sleep.
  3. weights the benchmark protocol, for tasks no code explains (on ARC nearly every new task holds one unknown step): a copy
             of all parts is trained on the task's pairs through random views, then every view answers. The copy is thrown
             away; what stays is the task in the memory, for the sleep to consolidate.

Every stage is run for every task, so that one run shows what each stage alone would have answered; the answer of the method
is the first accepted stage's (stage 3 when none is). Answers of the views are mapped back and voted: two guesses. Test
answers are read only to score. Saved: per task the stage that answered, whether each stage's two guesses hold the answer,
its ballots (as scripts/arc/task_adapt.py), and the new codes; the demonstration pairs of the block as a train file.

    python scripts/arc/wake_block.py --run runs/x --checkpoint runs/x/ckpt/step-018000.pt --file data/arc/arc_evaluation_16.npz \
        --every 4 --offset 0 --out runs/stream/wake0.json
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts" / "arc"))
from data.arc_tasks import PAD, color_tables, transform  # noqa: E402
from evals.arc import autocast, crop  # noqa: E402
from evaluate import load_run  # noqa: E402
from search_eval import search, vote  # noqa: E402
from task_adapt import on30, shape, undo  # noqa: E402


@torch.no_grad()
def reading(model, dx, dy, qx):
    """The programmer's program in one view, with known codes: per step the mean proposal, the answers to the test inputs at
    the chosen length, that length, and whether the program reproduces every demonstration pair."""
    with autocast(dx.device):
        cur_d, tgt_d, cur_q = model.encoder(dx), model.encoder(dy), model.encoder(qx)
        outs_d, outs_q, losses, proposals = [], [], [], []
        for _ in range(model.max_steps):
            prop = model.proposals(cur_d, tgt_d, dx).mean(dim=0, keepdim=True)
            proposals.append(prop[0].float())
            cur_d, cur_q = model.step(cur_d, prop.expand(len(dx), -1), dx), model.step(cur_q, prop.expand(len(qx), -1), qx)
            if hasattr(model, "similarity"):               # a model whose programmer names a code: new codes start from the named code, not from its vector
                proposals[-1] = model.book.weight[model.last_indices[0, 0]].float()
            ld = model.decoder(cur_d)
            outs_d.append(ld.argmax(dim=-1)); outs_q.append(model.decoder(cur_q).argmax(dim=-1))
            if getattr(model, "reencode", False):          # only a grid passes to the next step
                cur_d, cur_q = model.encoder(outs_d[-1]), model.encoder(outs_q[-1])
            losses.append(float(F.cross_entropy(ld.float().flatten(1, 2).transpose(1, 2), dy.flatten(1))))
    exact = [bool((o == dy).flatten(1).all(dim=1).all()) for o in outs_d]
    length = exact.index(True) if any(exact) else int(np.argmin([l * model.mdl ** (t + 1) for t, l in enumerate(losses)]))
    return torch.stack(proposals), outs_q[length], length + 1, any(exact)


def free_rollout(model, x, codes, lengths):
    """Grids of K views (K,n,S,S) run through free codes, one per step and view: codes (K,T,D), of which view k uses the first
    lengths[k]. No codebook in between. Logits of each view's last step, (K,n,S,S,V). All views in one batch."""
    k, n = x.shape[:2]
    flat = x.flatten(0, 1)
    cur = model.encoder(flat)
    last = cur
    for t in range(codes.shape[1]):
        running = (lengths > t).repeat_interleave(n)[:, None, None]
        raw = model.executor(model.with_context(cur, flat), codes[:, t].repeat_interleave(n, dim=0)[:, None, :].to(cur.dtype))
        last = torch.where(running, raw, last)
        step = model.through_grid(model.decoder(raw)) if getattr(model, "reencode", False) else raw
        cur = torch.where(running, step, cur)
    logits = model.decoder(last)
    return logits.view(k, n, *logits.shape[1:])


def fit_new_codes(model, views, steps: int, lr: float):
    """Per view, free codes fitted to the view's demonstration pairs with the weights untouched. `views` is a list of
    (dx, dy, qx, start codes (T,D)) whose grids have the same counts. Returns per view the fitted codes, the test answers and
    whether every pair is reproduced. The views are fitted together in one batch; each has its own codes and its own loss."""
    device = views[0][0].device
    dx, dy, qx = (torch.stack([v[i] for v in views]) for i in range(3))
    lengths = torch.tensor([len(v[3]) for v in views], device=device)
    codes = torch.zeros(len(views), int(lengths.max()), views[0][3].shape[-1], device=device)
    for i, v in enumerate(views):
        codes[i, : len(v[3])] = v[3]
    codes.requires_grad_(True)
    optimizer = torch.optim.Adam([codes], lr=lr)
    for _ in range(steps):
        with torch.enable_grad(), autocast(device):
            logits = free_rollout(model, dx, codes, lengths)
            loss = F.cross_entropy(logits.float().flatten(0, 3), dy.flatten(), reduction="none").view(len(views), -1).mean(dim=1).sum()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    with torch.no_grad(), autocast(device):
        verified = (free_rollout(model, dx, codes, lengths).argmax(dim=-1) == dy).flatten(1).all(dim=1)
        guesses = free_rollout(model, qx, codes, lengths).argmax(dim=-1)
    return [(codes[i, : int(lengths[i])].detach().float(), guesses[i], bool(verified[i])) for i in range(len(views))]


def train_copy(model, ins, outs, size, tables, rng, device, at, steps: int, views: int, lr: float):
    """The benchmark protocol's per-task training: all parts, the task's pairs through random views, each pair from the others."""
    t = lambda a: torch.from_numpy(np.ascontiguousarray(a)).long().to(device)  # noqa: E731
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    model.train()
    # every symmetry and colour table of the task once, on the GPU; a step draws its views from them
    every = [(sym, tab) for sym in range(8) for tab in tables]
    all_x = t(np.stack([[transform(g, *shape(g), sym, tab, size) for g in ins] for sym, tab in every]))
    all_y = t(np.stack([[transform(g, *shape(g), sym, tab, size) for g in outs] for sym, tab in every]))
    for _ in range(steps):
        pick = torch.from_numpy(rng.integers(len(every), size=views)).to(device)
        batch = {"inputs": all_x[pick], "outputs": all_y[pick], "mask": torch.ones(views, len(ins), dtype=torch.bool, device=device),
                 "task": torch.full((views,), -1, device=device), "variant": torch.zeros(views, dtype=torch.long, device=device)}
        if hasattr(model, "try_codes") and not getattr(model, "whole_beam", 0):
            # a hard EM model that explains a whole task by one code: every view is an episode of one operation, its code chosen by
            # execution. A model that chooses programs by execution (whole_beam) is given the views as whole tasks instead.
            batch["source"] = torch.full((views,), model.one_step_sources[0], device=device)
        with autocast(device):
            out = model(batch, at)
            loss = sum(F.cross_entropy(lg[out.valid].float().flatten(0, 2), out.targets[out.valid].flatten()) for lg in out.logits_by_loop) / len(out.logits_by_loop)
            loss = loss + out.tie
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    model.eval()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--file", type=Path, required=True)
    parser.add_argument("--every", type=int, default=1, help="the block: tasks whose index is --offset modulo --every")
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--part", type=int, nargs=2, default=[0, 1], help="i n: the i-th of n parts of the block, for several processes")
    parser.add_argument("--votes", type=int, default=16)
    parser.add_argument("--accept", type=float, default=0.5, help="the share of views whose program must reproduce every pair")
    parser.add_argument("--fit-steps", type=int, default=100)
    parser.add_argument("--fit-lr", type=float, default=0.05)
    parser.add_argument("--train-steps", type=int, default=100)
    parser.add_argument("--train-views", type=int, default=16)
    parser.add_argument("--train-lr", type=float, default=1e-4)
    parser.add_argument("--held-out", type=int, default=0, help="accept new codes by a held-out pair: in this many views the codes are fitted without one "
                        "pair, for every pair in turn, and must reproduce the pair left out; 0 accepts on the fitted pairs themselves")
    parser.add_argument("--stages", default="reuse,new,weights", help="the stages to run; reuse alone measures a slept block with the weights frozen")
    parser.add_argument("--verified-weight", type=float, default=3.0)
    parser.add_argument("--compile", action="store_true", help="compile the programmer and the executor (no gain measured: the shapes change with every task)")
    parser.add_argument("--train-candidates", type=int, default=0, help="hard EM models: codes tried per view in the per-task training (half the programmer's "
                        "preferred, half random); 0 tries as the model was trained")
    parser.add_argument("--beam", type=int, default=64, help="the search stage: programs kept at every length")
    parser.add_argument("--branch", type=int, default=16)
    parser.add_argument("--search-length", type=int, default=6)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    device = torch.device("cuda")
    model, config, step = load_run(args.run, device, args.checkpoint)
    for p in model.parameters():
        p.requires_grad_(True)
    base = copy.deepcopy(model.state_dict())
    if args.compile:                # the same compiled parts as in training; the per-task training is most of the wake's time
        for name in ("programmer", "executor"):
            part = getattr(model, name)
            part.forward = torch.compile(part.forward)
    at = int(model.at) if hasattr(model, "at") else 0
    if getattr(model, "revive_every", 0) and at % model.revive_every == 0:
        at += 1
    stages = args.stages.split(",")
    f = np.load(args.file)
    size = f["demo_inputs"].shape[-1]
    tables = color_tables(8, 0)
    rng = np.random.default_rng(args.offset * 1000 + args.part[0])
    t = lambda a: torch.from_numpy(np.ascontiguousarray(a)).long().to(device)  # noqa: E731
    block = [k for k in range(len(f["names"])) if k % args.every == args.offset]
    block = [k for i, k in enumerate(block) if i % args.part[1] == args.part[0]]
    rows, memory = [], {"inputs": [], "outputs": [], "shapes": [], "task": [], "names": []}
    for k in block:
        d, q = np.flatnonzero(f["demo_task"] == k), np.flatnonzero(f["test_task"] == k)
        if len(d) < 2 or len(q) == 0:
            continue
        began = time.time()
        ins, outs, tests, truth = f["demo_inputs"][d], f["demo_outputs"][d], f["test_inputs"][q], f["test_outputs"][q]
        keys = []
        for i in range(len(q)):
            g = crop(truth[i])
            keys.append(g.astype(np.uint8).tobytes() + bytes(g.shape))

        def view(v):
            sym, tab = v % 8, tables[(v // 8) % len(tables)]
            return (sym, tab, t(np.stack([transform(g, *shape(g), sym, tab, size) for g in ins])),
                    t(np.stack([transform(g, *shape(g), sym, tab, size) for g in outs])), t(np.stack([transform(g, *shape(g), sym, tab, size) for g in tests])))

        def tally(answers):
            """answers: (sym, table, grids (tests,S,S), verified) per view -> ballots, right with one and two guesses, the saved ballots"""
            ballots = [Counter() for _ in q]
            for sym, tab, guess, verified in answers:
                guess = guess.cpu().numpy()
                for i in range(len(q)):
                    g = undo(guess[i], sym, tab)
                    if g is not None:
                        ballots[i][g.astype(np.uint8).tobytes() + bytes(g.shape)] += args.verified_weight if verified else 1
            top = [[x for x, _ in b.most_common(2)] for b in ballots]
            one = float(np.mean([top[i][:1] == [keys[i]] for i in range(len(q))]))
            two = float(np.mean([keys[i] in top[i] for i in range(len(q))]))
            saved = [[[hashlib.sha1(x).hexdigest()[:16], float(c), x == keys[i], on30(x)] for x, c in ballots[i].most_common(5)] for i in range(len(q))]
            return {"vote1": one, "vote2": two, "ballots": saved, "verified": float(np.mean([a[3] for a in answers]))}

        model.load_state_dict(base)
        model.eval()
        seen = [view(v) for v in range(args.votes)]
        row = {"task": k, "name": str(f["names"][k])}
        clock, spent = time.time(), {}

        def lap(stage: str) -> None:
            nonlocal clock
            torch.cuda.synchronize()
            spent[stage], clock = round(time.time() - clock, 2), time.time()
        # 1. reuse: known codes, weights frozen
        read = [reading(model, dx, dy, qx) for _, _, dx, dy, qx in seen]
        row["reuse"] = tally([(sym, tab, guess, ok) for (sym, tab, *_), (_, guess, _, ok) in zip(seen, read)])
        row["length"] = int(read[0][2])
        accepted = "reuse" if row["reuse"]["verified"] >= args.accept else None
        lap("reuse")
        # 1b. search: programs of known codes found by a beam ordered by the programmer's preference and verified on the pairs
        if "search" in stages:
            answers = []
            for (sym, tab, dx, dy, qx), (_, guess, _, _) in zip(seen, read):
                found = search(model, dx, dy, qx, args.beam, args.branch, args.search_length)
                best = [g[0] for g in vote(found, len(qx))] if found else None
                answers.append((sym, tab, torch.stack(best) if best else guess, bool(found)))
            row["search"] = tally(answers)
            if accepted is None and row["search"]["verified"] >= args.accept:
                accepted = "search"
            lap("search")
        # 2. new codes in a fast memory, weights frozen
        if "new" in stages:
            for p in model.parameters():
                p.requires_grad_(False)
            fitted = fit_new_codes(model, [(dx, dy, qx, props[:length]) for (_, _, dx, dy, qx), (props, _, length, _) in zip(seen, read)], args.fit_steps, args.fit_lr)
            for p in model.parameters():
                p.requires_grad_(True)
            row["new"] = tally([(sym, tab, guess, ok) for (sym, tab, *_), (_, guess, ok) in zip(seen, fitted)])
            row["new_codes"] = fitted[0][0].cpu().tolist()
            passed = row["new"]["verified"]
            if args.held_out and passed < args.accept:      # codes that do not even reproduce the pairs they were fitted to need no further check
                passed = 0.0
                row["new"]["held_out"] = 0.0
            elif args.held_out:            # fitting on every pair cannot verify anything: check each pair with codes fitted on the others
                for p in model.parameters():
                    p.requires_grad_(False)
                trials = [(dx[[j for j in range(len(dx)) if j != i]], dy[[j for j in range(len(dx)) if j != i]], dx[i: i + 1], props[:length])
                          for (_, _, dx, dy, _), (props, _, length, _) in list(zip(seen, read))[: args.held_out] for i in range(len(dx))]
                guesses = [g for _, g, _ in fit_new_codes(model, trials, args.fit_steps, args.fit_lr)]
                for p in model.parameters():
                    p.requires_grad_(True)
                truths = [dy[i] for (_, _, _, dy, _) in seen[: args.held_out] for i in range(len(dy))]
                hits = [bool((g[0] == y).all()) for g, y in zip(guesses, truths)]
                pairs = len(ins)
                passed = float(np.mean([all(hits[v * pairs: (v + 1) * pairs]) for v in range(args.held_out)]))
                row["new"]["held_out"] = passed
            if accepted is None and passed >= args.accept:
                accepted = "new"
            lap("new")
        # 3. weights: the benchmark protocol on a copy
        if "weights" in stages:
            if args.train_candidates and hasattr(model, "try_codes"):      # a hard EM model: fewer codes tried per view while it trains on one task
                kept = (model.candidates, model.e_screen)
                model.candidates, model.e_screen = args.train_candidates, max(1, args.train_candidates // 4)
            dreams = getattr(model, "dream_share", 0.0)
            if dreams:                                   # no dreams while one task is trained: every view is the task itself
                model.dream_share = 0.0
            train_copy(model, ins, outs, size, tables, rng, device, at, args.train_steps, args.train_views, args.train_lr)
            if dreams:
                model.dream_share = dreams
            if args.train_candidates and hasattr(model, "try_codes"):
                model.candidates, model.e_screen = kept
            trained = [reading(model, dx, dy, qx) for _, _, dx, dy, qx in seen]
            row["weights"] = tally([(sym, tab, guess, ok) for (sym, tab, *_), (_, guess, _, ok) in zip(seen, trained)])
            accepted = accepted or "weights"
            lap("weights")
        row["stage"] = accepted or "none"
        answer = row[accepted] if accepted else row["reuse"]
        row["vote1"], row["vote2"], row["ballots"] = answer["vote1"], answer["vote2"], answer["ballots"]
        row["seconds"], row["seconds_by_stage"] = time.time() - began, spent
        rows.append(row)
        for i in range(len(d)):
            memory["inputs"].append(ins[i]); memory["outputs"].append(outs[i])
            memory["shapes"].append([*shape(ins[i]), *shape(outs[i])]); memory["task"].append(len(memory["names"]))
        memory["names"].append(row["name"])
        torch.cuda.empty_cache()          # several of these processes share a GPU: give back what the largest task so far took
        print(f"{k} {row['name']} stage {row['stage']} vote2 {row['vote2']:.2f}  " + "  ".join(f"{s} {row[s]['vote2']:.2f}/{row[s]['verified']:.2f}" for s in stages if s in row)
              + f"  running {np.mean([r['vote2'] for r in rows]):.3f}  seconds {spent}", flush=True)
    out = {"run": args.run.name, "step": step, "file": args.file.name, "tasks": len(rows), "stages": stages,
           "vote1": float(np.mean([r["vote1"] for r in rows])), "vote2": float(np.mean([r["vote2"] for r in rows])), "per_task": rows}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out))
    np.savez_compressed(args.out.with_suffix(".memory.npz"), inputs=np.stack(memory["inputs"]), outputs=np.stack(memory["outputs"]),
                        shapes=np.asarray(memory["shapes"], dtype=np.int64), task=np.asarray(memory["task"], dtype=np.int64), names=np.asarray(memory["names"]))
    print(f"vote1 {out['vote1']:.3f} vote2 {out['vote2']:.3f} on {len(rows)} tasks; stages " + json.dumps(dict(Counter(r["stage"] for r in rows))))


if __name__ == "__main__":
    main()
