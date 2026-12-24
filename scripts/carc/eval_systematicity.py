#!/usr/bin/env python3
"""The systematicity task of Compositional-ARC answered with the weights frozen and no gradient step, by a hard EM step model.

An episode gives 12 study pairs and asks for the outputs of 10 query inputs. Of every pair only the attended object passes
through the model (scripts/carc/prepare_carc.py: the object that changed; for a query, the object the episode has not shown to
stay); the objects that stay are laid back over the answer. Then, per episode (scripts/carc/theory.py):

  1. every code of the codebook is run on every study pair; a code that reproduces a pair exactly explains it;
  2. the `--pool` codes that explain the most study pairs are the episode's codes, and every ordered pair of them is run on every
     study pair as well. With `--merge`, codes that make the same grids from every study input of the episode count as one code,
     so that several codes of one transformation do not fill the pool;
  3. a theory is a sequence of up to three different codes of the pool. It explains a study pair when one of its codes, or two
     of them in the theory's order, reproduce the pair. The theories that explain the most study pairs are kept, the shortest
     of those;
  4. each kept theory (at most `--keep`) is run on the query's attended object, and the answers vote.

Which of a theory's codes are run on a query in step 4:
  without `--prior`  all of them. That every rule of an episode applies to its query's object is how this benchmark's queries
                     are built; it is not inferred.
  with `--prior`     the codes the prior (scripts/carc/prior.py) says apply to the query's object, from the study pairs and
                     which codes each shows. Nothing of the benchmark's query format is used.

`--leave-one-out` asks the same of every study pair in turn instead of the queries: the pair is left out, the theories come from
the other eleven, and the model must give the pair's output. The benchmark does not ask this; it shows whether the codes that
apply are chosen per object (a pair that shows one transformation must get one code, not the whole theory).

Nothing uses which study pair shows which transformation, except to report the leave-one-out result in two groups.

    python scripts/carc/eval_systematicity.py --run runs/carc10_neo_em_k16_s0 --file data/carc/carc1860_test_episodes.npz --pool 12 --keep 12 --merge
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts" / "arc"))
sys.path.insert(0, str(REPO / "scripts" / "carc"))
from evaluate import load_run  # noqa: E402
from prior import Prior  # noqa: E402
from theory import cut, explain, member, own_frame, run, theories  # noqa: E402


@torch.no_grad()
def execute(model, grid, context, program):
    """(R,S,S) grids and contexts, (R,3) codes with -1 for a code that is not run -> the grids after the programs."""
    for step in range(program.shape[1]):
        code = program[:, step]
        on = code >= 0
        if on.any():
            grid = grid.clone()
            grid[on] = run(model, grid[on], context[on], code[on])
    return grid


def vote(block: np.ndarray) -> np.ndarray:
    """(T,S,S) answers of the kept theories -> the most common one."""
    return np.frombuffer(Counter(g.tobytes() for g in block).most_common(1)[0][0], dtype=block.dtype).reshape(block.shape[1:])


@torch.no_grad()
def applies(prior, examples, shows, asked, there=None):
    """Encoded study pairs of one episode (12,d), what they show for a theory (12,3), encoded objects asked about (q,d) ->
    (q,3) whether each of the theory's codes applies, by the prior."""
    q, length = asked.shape[0], shows.shape[1]
    labels = torch.where(shows < 0, torch.full_like(shows, 2), shows).long()                  # (12,3)
    rows_examples = examples[None, None].expand(q, length, -1, -1).reshape(q * length, *examples.shape)
    rows_labels = labels.T[None].expand(q, -1, -1).reshape(q * length, -1)
    rows_asked = asked[:, None].expand(-1, length, -1).reshape(q * length, -1)
    rows_there = torch.ones_like(rows_labels, dtype=torch.bool) if there is None else there[None].expand(q * length, -1)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return (prior.decide(rows_examples, rows_labels, rows_asked, rows_there).float() > 0).view(q, length)


@torch.no_grad()
def answer(model, prior, sl, st, sb, sc, ql, qb, qc, pool: int, keep: int, merge: bool):
    """-> answers for the queries' attended objects (E,q,S,S), study pairs the theory explains (E,), its length (E,), the code
    that explains each study pair alone (E,12), theories tied (E,), codes run on a query, mean (E,)."""
    e, n, size, q, device = sl.shape[0], sl.shape[1], sl.shape[-1], ql.shape[1], sl.device
    codes, live, one, two = explain(model, sl, st, sc, pool, merge)
    chosen, best = theories(one, two, live, keep)
    one_c, two_c = one.cpu().numpy(), two.cpu().numpy()
    if prior is not None:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            enc_s = prior.encode(own_frame(sl.flatten(0, 1)), sb.flatten(0, 1)).view(e, n, -1)
            enc_q = prior.encode(own_frame(ql.flatten(0, 1)), qb.flatten(0, 1)).view(e, q, -1)
    programs, owner = [], []
    for i, found in enumerate(chosen):
        for theory in found:
            program = torch.full((q, 3), -1, dtype=torch.long, device=device)
            program[:, : len(theory)] = codes[i][list(theory)]
            if prior is not None:
                shows = torch.from_numpy(member(one_c[i], two_c[i], theory)).to(device)[:, : len(theory)]
                program[:, : len(theory)] = torch.where(applies(prior, enc_s[i], shows, enc_q[i]), program[:, : len(theory)], torch.full_like(program[:, : len(theory)], -1))
            programs.append(program); owner.append(i)
    out, used = ql.clone(), torch.zeros(e)
    if programs:
        program = torch.cat(programs)                                                         # (T*q,3)
        ep = torch.tensor(owner, device=device)
        made = execute(model, ql[ep].reshape(-1, size, size), qc[ep].reshape(-1, size, size), program).view(len(owner), q, size, size).cpu().numpy()
        run_count = (program >= 0).sum(dim=1).float().view(len(owner), q).mean(dim=1).cpu()
        at = 0
        for i, found in enumerate(chosen):
            if found:
                block = made[at: at + len(found)]
                used[i] = run_count[at: at + len(found)].mean()
                at += len(found)
                out[i] = torch.from_numpy(np.stack([vote(block[:, j]) for j in range(q)]).copy()).to(device)
    alone = one.any(dim=2)
    single = torch.where(alone, codes.gather(1, one.float().argmax(dim=2)), torch.full_like(alone, -1, dtype=torch.long))
    lengths = torch.tensor([len(f[0]) if f else 0 for f in chosen])
    return out, best.cpu(), lengths, single.cpu(), torch.tensor([len(f) for f in chosen]), used


@torch.no_grad()
def left_out(model, prior, sl, st, sb, sc, pool: int, keep: int, merge: bool):
    """Every study pair in turn left out and asked: (E,12) whether the model gives its output, with the prior choosing the codes
    (or, with no prior, the whole theory run); and the mean number of codes run (E,12)."""
    e, n, size, device = sl.shape[0], sl.shape[1], sl.shape[-1], sl.device
    codes, live, one, two = explain(model, sl, st, sc, pool, merge)
    one_c, two_c = one.cpu().numpy(), two.cpu().numpy()
    if prior is not None:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            enc_s = prior.encode(own_frame(sl.flatten(0, 1)), sb.flatten(0, 1)).view(e, n, -1)
    right, used = torch.zeros(e, n, dtype=torch.bool), torch.zeros(e, n)
    for h in range(n):
        counted = torch.ones(e, n, dtype=torch.bool, device=device)
        counted[:, h] = False
        chosen, _ = theories(one, two, live, keep, counted)
        programs, owner = [], []
        for i, found in enumerate(chosen):
            for theory in found:
                program = torch.full((1, 3), -1, dtype=torch.long, device=device)
                program[:, : len(theory)] = codes[i][list(theory)]
                if prior is not None:
                    shows = torch.from_numpy(member(one_c[i], two_c[i], theory)).to(device)[:, : len(theory)]
                    on = applies(prior, enc_s[i], shows, enc_s[i, h][None], counted[i])
                    program[:, : len(theory)] = torch.where(on, program[:, : len(theory)], torch.full_like(program[:, : len(theory)], -1))
                programs.append(program); owner.append(i)
        if not programs:
            continue
        program, ep = torch.cat(programs), torch.tensor(owner, device=device)
        made = execute(model, sl[ep, h], sc[ep, h], program).cpu().numpy()
        goal, count = st[:, h].cpu().numpy(), (program >= 0).sum(dim=1).float().cpu()
        at = 0
        for i, found in enumerate(chosen):
            if found:
                right[i, h] = bool((vote(made[at: at + len(found)]) == goal[i]).all())
                used[i, h] = count[at: at + len(found)].mean()
                at += len(found)
    return right, used


@torch.no_grad()
def cut_learned(model, sx, sy, qx, supports: int = 5, seed: int = 0):
    """Study inputs and outputs (E,12,S,S), query inputs (E,10,S,S) -> what `cut` gives, with the model's own selector in place of
    the rule: every input is split into the cells the selector gives a weight above one half and the rest. The selector sees
    the input and `supports` other inputs of the same episode, drawn at random. No output is used to make a mask."""
    e, size = sx.shape[0], sx.shape[-1]
    every = torch.cat([sx, qx], dim=1)                                                        # (E,22,S,S)
    count = every.shape[1]
    generator = torch.Generator(device="cpu").manual_seed(seed)
    order = torch.stack([torch.stack([torch.tensor([j for j in torch.randperm(count, generator=generator).tolist() if j != i][:supports]) for i in range(count)]) for _ in range(e)]).to(sx.device)
    others = every[torch.arange(e, device=sx.device)[:, None, None], order]                   # (E,22,K,S,S)
    grids, beside = every.flatten(0, 1), others.flatten(0, 1)
    with torch.autocast("cuda", dtype=torch.bfloat16):                                         # in pieces: the selector's attention over a cell's views takes at most 65,535 sequences
        weight = torch.cat([model.select(grids[a: a + 256], beside[a: a + 256]) for a in range(0, len(grids), 256)]).view(e, count, size, size)
    keep = (weight > 0.5) & (every != 0)
    layer, rest = every * keep, every * (~keep)
    study = sx.shape[1]
    return layer[:, :study], torch.where(rest[:, :study] != 0, torch.zeros_like(sy), sy), rest[:, :study], layer[:, study:], rest[:, study:]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--selector", action="store_true", help="the model's own selector says what is attended (MODELS[neo_carc_masked]); no rule cuts the grids")
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--file", type=Path, required=True)
    parser.add_argument("--episodes", type=int)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--pool", type=int, default=6)
    parser.add_argument("--keep", type=int, default=6)
    parser.add_argument("--merge", action="store_true", help="codes that make the same grids from every study input of an episode count as one code of its pool")
    parser.add_argument("--prior", type=Path, help="a prior written by scripts/carc/train_prior.py: it chooses which of a theory's codes are run on an object")
    parser.add_argument("--leave-one-out", action="store_true", help="ask for every study pair in turn, left out of its episode, instead of the queries")
    parser.add_argument("--whole", action="store_true", help="whole grids, nothing cut out (for a model trained that way)")
    parser.add_argument("--no-context", action="store_true", help="a step sees nothing of the original input (for a model trained with empty contexts)")
    parser.add_argument("--processes", type=int, default=64)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    device = torch.device("cuda")
    model, config, step = load_run(args.run, device, args.checkpoint)
    prior = None
    if args.prior:
        prior = Prior().to(device).eval()
        prior.load_state_dict(torch.load(args.prior, map_location="cpu")["state"])
    with np.load(args.file) as f:
        sx, sy, qx, qy, true, names = (f[k][: args.episodes] if k != "names" else f[k] for k in ("study_x", "study_y", "query_x", "query_y", "transformations", "names"))
    parts = []
    if not args.selector:
        with Pool(args.processes) as pool:
            parts = pool.map(cut, [(a, b, c, args.whole) for a, b, c in zip(sx, sy, qx)], chunksize=32)
    t = lambda a: torch.from_numpy(np.ascontiguousarray(a)).long().to(device)  # noqa: E731
    context = (lambda a: torch.zeros_like(t(a))) if args.no_context else t  # noqa: E731

    def pieces(s: int):
        if args.selector:
            return cut_learned(model, t(sx[s: s + args.batch]), t(sy[s: s + args.batch]), t(qx[s: s + args.batch]), seed=s)
        block = parts[s: s + args.batch]
        return tuple(t(np.stack([b[i] for b in block])) for i in range(5))
    base = {"run": args.run.name, "step": step, "file": args.file.name, "episodes": len(sx), "pool": args.pool, "keep": args.keep, "merge": args.merge, "selector": args.selector, "no context": args.no_context,
            "prior": str(args.prior) if args.prior else None}
    if args.leave_one_out:
        right, used = [], []
        for s in range(0, len(sx), args.batch):
            sl, st, sb = pieces(s)[:3]
            r, u = left_out(model, prior, sl, st, sb, context(sx[s: s + args.batch]), args.pool, args.keep, args.merge)
            right.append(r); used.append(u)
        right, used = torch.cat(right).numpy(), torch.cat(used).numpy()
        out = {**base, "asked": "every study pair, left out of its episode",
               "pairs that show one transformation, right": float(right[:, :6].mean()), "codes run on them, mean": float(used[:, :6].mean()),
               "pairs that show two transformations, right": float(right[:, 6:].mean()), "codes run on those, mean": float(used[:, 6:].mean())}
        print(json.dumps(out, indent=1))
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(out))
        return
    right, explained, lengths, singles, ties, used = [], [], [], [], [], []
    for s in range(0, len(sx), args.batch):
        sl, st, sb, ql, qr = pieces(s)
        made, expl, length, single, tie, count = answer(model, prior, sl, st, sb, context(sx[s: s + args.batch]), ql, qr, context(qx[s: s + args.batch]), args.pool, args.keep, args.merge)
        final = torch.where(qr != 0, qr, made)
        right.append((final == t(qy[s: s + args.batch])).flatten(2).all(dim=2).cpu())
        explained.append(expl); lengths.append(length); singles.append(single); ties.append(tie); used.append(count)
    right, explained, lengths, singles = torch.cat(right).numpy(), torch.cat(explained).numpy(), torch.cat(lengths).numpy(), torch.cat(singles).numpy()
    ties, used = torch.cat(ties).numpy(), torch.cat(used).numpy()
    kinds = [" + ".join(sorted(str(names[k]).split(":")[0] for k in row)) for row in true]
    by_kind = defaultdict(list)
    for kind, r in zip(kinds, right):
        by_kind[kind].append(r.mean())
    # codes against the true transformation on the six pairs that show one transformation (two per indicator, in the file's order)
    table = defaultdict(Counter)
    for row, code in zip(true, singles[:, :6]):
        for slot in range(6):
            if code[slot] >= 0:
                table[int(code[slot])][int(row[slot // 2])] += 1
    seen = sum(sum(c.values()) for c in table.values())
    out = {**base, "queries right": float(right.mean()), "first query of an episode right": float(right[:, 0].mean()),
           "episodes with every query right": float(right.all(axis=1).mean()),
           "by the kinds of the three transformations": {k: float(np.mean(v)) for k, v in sorted(by_kind.items())},
           "study pairs the theory explains, mean of 12": float(explained.mean()), "episodes whose theory explains all 12": float((explained == 12).mean()),
           "length of the theory": {int(k): int(v) for k, v in sorted(Counter(lengths.tolist()).items())},
           "theories tied, mean": float(ties.mean()), "codes run on a query, mean": float(used.mean()),
           "pairs of one transformation explained by one code": float((singles[:, :6] >= 0).mean()),
           "codes used on them": len(table), "purity of those codes": float(sum(max(c.values()) for c in table.values()) / max(1, seen))}
    print(json.dumps(out, indent=1))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({**out, "right": right.astype(int).tolist()}))


if __name__ == "__main__":
    main()
