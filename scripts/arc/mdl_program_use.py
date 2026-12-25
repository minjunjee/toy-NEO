#!/usr/bin/env python3
"""Does a trained NEO on ARC use the codes of its program? (docs/reports/2026-12-23-neo-on-arc-design.md, section 4, third and fourth measure)

Every evaluation question is answered once, in one view and without a vote, by teacher forcing: each token of the true answer is predicted
from the ones before it. When all of them are the most likely token, greedy decoding would have written the answer, so the share of such
questions is the greedy score of one view. The same is asked again while codes of the program are replaced:

  as it is                nothing replaced
  step t replaced         the code of step t comes from another task's program
  first k kept            the codes of steps 1..k are the task's own, the others another task's (k = 0: the whole program is another task's)
  other order             the task's own six codes, in another order
  other order after 1     the same with code 1 left in its place
  told by code 1          code 1 is the task's own and every later code is the one that most often stands at its place under this code 1 in
                          tasks other than the evaluation tasks (--reading): what is left when the later codes say nothing of their own

In a run whose executor reads all codes at once (MDLARC_NEO_PROGRAM_READ=all) "step t" is the code at place t; it is replaced before the codes
are put together.

In a run with several codes an iteration (MDLARC_NEO_PROGRAM_CODES=n) a step is all n codes of its iteration, "other order" moves whole steps, and "told by
code 1" is called "told by the codes of iteration 1": every later code is told by the code of its own slot in iteration 1. Codes are replaced before they are put
together. Besides:

  step t, slot k replaced     only the code of slot k in step t comes from another task's program
  slot k replaced             the codes of slot k in all steps do: what the other slots carry without it
  slots exchanged             the task's own codes, those of every step in one another's slots: does it matter in which slot a code stands
  slots 2.. told by slot 1    slot 1 is the task's own and the codes of the other slots are those that most often stand beside it in tasks other than the
                              evaluation tasks (--reading): what is left when they say nothing of their own

Another task is drawn --deals times, never the task itself; its pairs' programs are handed to the pairs in turn. The answers of the
evaluation tasks are used here to measure and nothing is chosen by them.

Also reported: how many codes change between the numbers of training (full precision under autocast) and those of evaluation (half precision).

    MDLARC_NEO_... of the run <venv>/bin/python scripts/arc/mdl_program_use.py --code <copy>/src --checkpoint <run>/checkpoint.pt --out docs/reports/x.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mdl_model  # noqa: E402

ASSETS = Path("/data/minjun_dev/toy-NEO/arc/external/mdl_work/twostage_base/assets")


def dealt(tasks: list, rng) -> dict:
    """task -> another task, one round trip through all of them in random order, so that nobody gets itself and everybody gives once."""
    order = [tasks[i] for i in rng.permutation(len(tasks))]
    return dict(zip(order, order[1:] + order[:1]))


def moved(steps: int, rng) -> list:
    """An order of the steps in which none keeps its place."""
    while True:
        order = rng.permutation(steps).tolist()
        if all(s != i for i, s in enumerate(order)):
            return order


def mixed(own, other, keep):
    """Programs (pairs, 1 + steps, width), the blank first: own where `keep` holds, the donor's pairs taken in turn elsewhere."""
    import torch
    given = other[torch.arange(own.size(0)) % other.size(0)]
    mask = torch.tensor([True, *keep], device=own.device)[None, :, None]
    return torch.where(mask, own, given)


def followers(chosen, entries: int):
    """chosen (programs, steps) -> (steps, entries): the code that most often stands at each step under each code 1; under a code 1 that never
    came first, the most common code of the step."""
    import numpy as np
    out = np.tile(np.arange(entries), (chosen.shape[1], 1))
    for step in range(1, chosen.shape[1]):
        table = np.zeros((entries, entries), dtype=np.int64)
        np.add.at(table, (chosen[:, 0], chosen[:, step]), 1)
        out[step] = np.where(table.any(1), table.argmax(1), table.sum(0).argmax())
    return out


def conditions(steps: int, slots: int = 1) -> dict:
    """name -> the places that keep the task's own code: the steps, and with several codes a step all codes of a program, those of a step side by side."""
    if slots > 1:
        whole = {name: [k for k in keep for _ in range(slots)] for name, keep in conditions(steps // slots).items()}
        return {**whole, **{f"step {t + 1}, slot {k + 1} replaced": [s != t * slots + k for s in range(steps)] for t in range(steps // slots) for k in range(slots)},
                **{f"slot {k + 1} replaced": [s % slots != k for s in range(steps)] for k in range(slots)}}
    return {**{f"step {t + 1} replaced": [s != t for s in range(steps)] for t in range(steps)}, **{f"first {k} kept": [s < k for s in range(steps)] for k in range(steps)}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--code", type=Path, required=True, help="the src folder the run was trained with")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--assets", type=Path, default=ASSETS, help="priv_challenges.json and solutions.json of the 400 evaluation tasks")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--deals", type=int, default=3)
    parser.add_argument("--tokens", type=int, default=24000, help="a batch holds at most this many tokens")
    parser.add_argument("--reading", type=Path, help="the reading of this run by mdl_programs.py read, for `told by code 1`")
    parser.add_argument("--tasks", type=int, help="only the first so many tasks, for a test of the script")
    args = parser.parse_args()
    import numpy as np
    import torch
    common, model, checkpoint = mdl_model.load(args.code, args.checkpoint)
    challenges, solutions = (json.loads((args.assets / f"{n}.json").read_text()) for n in ("priv_challenges", "solutions"))
    batches = mdl_model.batches([mdl_model.sequence(common, challenges[n]["train"], {"input": test["input"], "output": answer}, model.config.max_seq_len, task=n)
                                 for n in sorted(challenges)[: args.tasks] for test, answer in zip(challenges[n]["test"], solutions[n])], args.tokens)
    programmer, counts, seen, book = model._programmer_codes, model._compute_training_metric_counts, {}, model.program
    at_once, slots = getattr(book, "at_once", 0), getattr(book, "slots", 1)
    apart = at_once or slots > 1                                        # codes are replaced one by one and then put together here

    def places(wrote):
        """(pairs, 1 + codes, size): the codes before they are put together, behind a row that stands where the blank does."""
        vectors = torch.nn.functional.normalize(wrote["code_raw"].float() - book.centre, dim=-1)
        if "code_chosen" in wrote:
            vectors = vectors + (torch.nn.functional.normalize(book.codes.float(), dim=-1)[wrote["code_chosen"]] - vectors)
        return torch.cat((torch.zeros_like(vectors[:, :1]), vectors), dim=1)

    def put_together(codes):
        """What the lookup reads of them (pairs, 1 + iterations, width), as in Program.forward."""
        with torch.autocast("cuda", enabled=False):
            whole = torch.einsum("ptkc,kcw->ptw", codes[:, 1:].unflatten(1, (-1, slots)), book.write.float()) if slots > 1 else torch.einsum("psc,scw->pw", codes[:, 1:], book.write.float())[:, None].expand(-1, at_once, -1)
            return torch.nn.functional.rms_norm(torch.cat((book.blank.float().expand(len(codes), 1, book.width), whole), dim=1), (book.width,))

    def per_question(logits, targets, valid, sequence_ids=None, num_sequences=None):
        wrong = valid & (logits.argmax(-1) != targets)
        seen["wrong"] = torch.zeros(num_sequences, dtype=torch.long, device=targets.device).scatter_add(0, sequence_ids, wrong.long()).cpu()
        nll = torch.nn.functional.cross_entropy(logits.float(), targets, ignore_index=-100, reduction="none") * valid
        size = torch.zeros(num_sequences, device=targets.device).scatter_add(0, sequence_ids, valid.float())
        seen["loss"] = (torch.zeros(num_sequences, device=targets.device).scatter_add(0, sequence_ids, nll) / size).cpu()
        return counts(logits, targets, valid, sequence_ids, num_sequences)

    model._compute_training_metric_counts = per_question

    def answered(programs=None, autocast=True):
        """Right or not and the loss of every question; `programs`: question number -> (pairs, 1 + steps, width) instead of the programmer's own."""
        right, loss, passed, chosen, at = [], [], [], [], 0
        for batch in batches:
            if programs is None:
                def write(*a, **k):
                    got = programmer(*a, **k)
                    passed.append(places(got[1]) if apart else got[0].float()); chosen.append(got[1].get("code_chosen"))
                    return got
            else:
                given = torch.cat([programs[at + i] for i in range(len(batch))])
                given = put_together(given) if apart else given

                def write(*a, given=given, **k):
                    return given, {}
            model._programmer_codes = write
            mdl_model.forward(model, batch, autocast, compute_training_metrics=True)
            right.append(seen["wrong"] == 0); loss.append(seen["loss"]); at += len(batch)
        return torch.cat(right).float().numpy(), torch.cat(loss).numpy(), torch.cat(passed) if passed else None, torch.cat(chosen) if chosen and chosen[0] is not None else None

    right, loss, passed, chosen = answered()
    cuts = np.cumsum([0] + [q["pairs"] for b in batches for q in b])
    if cuts[-1] != len(passed):
        raise RuntimeError(f"{cuts[-1]} pairs and {len(passed)} programs")
    names = [q["task"] for b in batches for q in b]
    own = [passed[a:b] for a, b in zip(cuts[:-1], cuts[1:])]
    first = {n: i for i, n in reversed(list(enumerate(names)))}                             # a task's programs do not depend on its test input
    steps = passed.size(1) - 1                                          # all codes of a program, slots together
    again, loss_again, *_ = answered(dict(enumerate(own)))
    if (again != right).any() or np.abs(loss_again - loss).max() > 0.02:
        raise RuntimeError(f"handing the same programs back changed {int((again != right).sum())} answers and a loss by {np.abs(loss_again - loss).max():.4f}")
    print(f"handing the same programs back changes no answer and no loss by more than {np.abs(loss_again - loss).max():.1e}", flush=True)
    share = lambda r: round(100 * float(np.mean(r)), 2)  # noqa: E731
    result = {"questions": len(names), "as it is": {"right %": share(right), "loss": round(float(loss.mean()), 4)}}
    if slots > 1:
        result["codes an iteration"] = slots
    print("as it is", result["as it is"], flush=True)
    tasks = sorted(first)
    for name, keep in conditions(steps, slots).items():
        got = []
        for deal in range(args.deals):
            to = dealt(tasks, np.random.default_rng(deal))
            r, l, *_ = answered({i: mixed(own[i], own[first[to[n]]], keep) for i, n in enumerate(names)})
            got.append((r, l))
        result[name] = {"right %": share([r for r, _ in got]), "loss": round(float(np.mean([l for _, l in got])), 4), "of those right before, still right %": share([r[right == 1] for r, _ in got]) if right.any() else None}
        print(name, result[name], flush=True)
    for name, fixed in (("other order", 0), ("other order after 1", 1), *((("slots exchanged", None),) if slots > 1 else ())):
        got = []
        if fixed is None:                                               # two slots can be exchanged in one way only
            for deal in range(args.deals if slots > 2 else 1):
                order = [0] + [1 + t * slots + k for t in range(steps // slots) for k in moved(slots, np.random.default_rng(deal))]
                got.append(answered({i: p[:, order] for i, p in enumerate(own)})[:2])
        for deal in range(args.deals if fixed is not None and steps // slots > fixed + 1 else 0):
            order = [*range(fixed + 1)] + [fixed + 1 + s for s in moved(steps // slots - fixed, np.random.default_rng(deal))]
            order = order if slots == 1 else [0] + [1 + (t - 1) * slots + k for t in order[1:] for k in range(slots)]
            got.append(answered({i: p[:, order] for i, p in enumerate(own)})[:2])
        if got:
            result[name] = {"right %": share([r for r, _ in got]), "loss": round(float(np.mean([l for _, l in got])), 4), "of those right before, still right %": share([r[right == 1] for r, _ in got]) if right.any() else None}
            print(name, result[name], flush=True)
    if args.reading and chosen is not None and steps > 1:
        read = np.load(args.reading, allow_pickle=False)
        if (int(read["slots"]) if "slots" in read else 1) != slots:
            raise SystemExit(f"{args.reading} was not read from a run with {slots} codes an iteration")
        other = np.repeat([str(n) not in challenges for n in read["names"]], np.diff(read["starts"]))
        others = read["chosen"][:, other].reshape(-1, steps).astype(np.int64)

        def guessed_by(name, by, word):
            """by: place -> the place whose code tells the code there; a place that tells itself keeps the task's own code."""
            guessed = chosen.clone()
            for first in sorted(set(by)):
                told_here = [s for s in range(steps) if by[s] == first and s != first]
                if told_here:
                    follow = torch.from_numpy(followers(others[:, [first, *told_here]], len(book.codes))).to(chosen.device)
                    guessed[:, told_here] = torch.stack([row[chosen[:, first]] for row in follow[1:]], 1)
            with torch.no_grad(), torch.autocast("cuda", enabled=False):
                codes = torch.nn.functional.normalize(book.codes.float(), dim=-1)
                row = lambda c: codes[c] if apart else torch.nn.functional.rms_norm(codes[c] @ book.write.float(), (book.width,))  # noqa: E731
                if (row(chosen) - passed[:, 1:]).abs().max() > 1e-3:
                    raise RuntimeError("the codes written again are not what the programmer passed on")
                told = torch.cat((passed[:, :1], row(guessed)), 1)
            r, l, *_ = answered({i: told[a:b] for i, (a, b) in enumerate(zip(cuts[:-1], cuts[1:]))})
            asked = [s for s in range(steps) if by[s] != s]
            result[name] = {"right %": share(r), "loss": round(float(l.mean()), 4), "of those right before, still right %": share(r[right == 1]) if right.any() else None,
                            word: round(100 * float((guessed[:, asked] == chosen[:, asked]).float().mean()), 1)}
            print(name, result[name], flush=True)
        if slots == 1:
            guessed_by("told by code 1", [0] * steps, "later codes guessed right %")
        else:
            guessed_by("told by the codes of iteration 1", [s % slots for s in range(steps)], "later codes guessed right %")
            guessed_by("slots 2.. told by slot 1", [s - s % slots for s in range(steps)], "their codes guessed right %")
    if chosen is not None:
        model = model.bfloat16()
        half = answered(autocast=False)
        changed = (half[3] != chosen).float()
        result["half precision"] = {"codes that change %": round(100 * float(changed.mean()), 2), "programs that change %": round(100 * float(changed.any(1).float().mean()), 2), "right %": share(half[0])}
    args.out.write_text(json.dumps({"checkpoint": str(args.checkpoint), "epoch": checkpoint.get("epoch"), "deals": args.deals, "result": result, "right": dict(zip([f"{n}:{i}" for i, n in enumerate(names)], right.astype(int).tolist()))}, indent=1))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
