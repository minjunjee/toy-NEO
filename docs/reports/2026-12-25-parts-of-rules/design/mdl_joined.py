#!/usr/bin/env python3
"""Can a NEO on ARC carry out a program put together from the readings of other tasks, and is a part the same codes in every task that has it?

Read on the test families of scripts/arc/joined_tasks.py (test_packed/). A question is answered once, in one view and without a vote, by teacher forcing: it is right when every
token of the true answer is the most likely one after those before it, which is what greedy decoding would write. The asked task is a front b and a back a; ASKED of its pairs are
asked, each in these forms:

  own                  with four other pairs of the asked task itself, each handing over its six codes
  own, other order     the same, but every pair hands over its six codes from the last to the first
  own, first kept      the same, but the first code stays where it is and the other five are turned round: a model that uses the place of the first code alone loses nothing here
  beside               with a pair of each of four other tasks, two that have its front and two that have its back, each handing over its six codes
  beside, wrong front  the same, with the front sources of another family of the group, of the same kind of value where there is one
  beside, wrong back   the same, with the back sources of such a family
  halves               the pairs of `beside`, but codes 1 to 3 of the front sources and codes 4 to 6 of the back sources alone
  fixed                families with many sources only: one program for all four pairs. Every place holds the code that most pairs of the front sources, or of the back sources, have
                       there; which places are the front's and which the back's is told by other families (see `places`)
  fixed, wrong front   the same, with the codes that stand for the front of another family; and `fixed, wrong back`

A model without a program is asked `own` alone. Beside the shares right, all with a 95% interval over families, or over the kept-out programs where these bring what is new:

  <form> of own        of the questions that are right with the task's own pairs, the share that stays right in this form. For the wrong sources also on inputs that do not come from
                       the part that is wrong ("not told by the input"): RE-ARC's inputs look like their task, so the input can name one of the two parts
  places               for each of the six places how often pairs of two tasks have the same code there: tasks with the same front, with the same back, with nothing in common but the
                       kind of value handed over. Only tasks with inputs of different programs are compared, so that a code for the look of the input does not count, and only groups
                       whose parts are all known. A place is the front's or the back's by the larger gain over nothing in common, told on every second family; `same front` and `same
                       back` count on the others, at the place with the largest gain on the first

    <switches of the run> <venv>/bin/python scripts/arc/mdl_joined.py --code <copy>/src --checkpoint <run>/pretrain/tiny.pt --tasks <dir>/test_packed --out x.json
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mdl_model  # noqa: E402

ASKED = 3                                                                      # pairs of the asked task
KNOWN = "as trained", "pairing never met"                                      # groups for the codes of a part
NEW = {"new front": "front", "new back": "back", "whole new task": "front"}    # group -> whose program was kept out


class Families:
    """The packed families: group -> [family], a family being its tasks in the order of the roles, a task a list of pairs, and their notes."""

    def __init__(self, folder: Path) -> None:
        cells, pairs, tasks = (np.load(folder / f"{n}.npy") for n in ("cells", "pairs", "tasks"))
        notes = json.loads((folder / "notes.json").read_text())
        grid = lambda at, rows, columns: cells[at: at + rows * columns].reshape(rows, columns).tolist()  # noqa: E731
        self.groups: dict = collections.OrderedDict()
        last = None
        for (first, many, family, role, _), note in zip(tasks.tolist(), notes):
            task = [{"input": grid(*p[:3]), "output": grid(*p[3:])} for p in pairs[first: first + many].tolist()]
            if family != last:
                self.groups.setdefault(note["group"], []).append({"tasks": [], "notes": []})
                last = family
            got = self.groups[note["group"]][-1]
            assert role == len(got["tasks"])
            got["tasks"].append(task), got["notes"].append(note)


def lent(family: dict) -> tuple:
    """The numbers of the tasks that share the front of the asked one, and of those that share its back."""
    many = (len(family["tasks"]) - 1) // 2
    return tuple(range(1, 1 + many)), tuple(range(1 + many, 1 + 2 * many))


def rows(form: str, steps: int, pairs: int) -> list:
    """For every pair shown, which of its codes the executor reads in iterations 0 (the blank), 1, .., last."""
    usual, half = list(range(steps + 1)), steps // 2
    if form == "own, other order":
        return [[0, *usual[:0:-1]]] * pairs
    if form == "own, first kept":
        return [[0, 1, *usual[:1:-1]]] * pairs
    if form != "halves":
        return [usual] * pairs
    front, back = [t if t <= half else 0 for t in usual], [t if t > half else 0 for t in usual]
    return [front] * (pairs // 2) + [back] * (pairs - pairs // 2)


def strangers(families: list, number: int) -> list:
    """The numbers of the families whose sources can stand in as wrong ones: both parts are others, and the value handed over is of the same kind where there is such a family."""
    note, others = families[number]["notes"][0], [n for n, f in enumerate(families) if n != number and len(f["tasks"]) >= 5]
    alike = [n for n in others if families[n]["notes"][0]["kind"] == note["kind"] and all(x != y for x, y in zip(families[n]["notes"][0]["classes"], note["classes"]))]
    return alike or others


def asked_of(families: list, number: int, rng) -> list:
    """[(form, pairs shown, asked pair)] of one family. An evaluation task is asked its test inputs and shows its own demonstrations."""
    family = families[number]
    asked, own = family["tasks"][0], family["notes"][0].get("demonstrations")
    if own is None:
        order = rng.permutation(len(asked)).tolist()
        questions = [(asked[i], [asked[j] for j in order[ASKED: ASKED + 4]]) for i in order[:ASKED]]
    else:
        questions = [(t, asked[:own]) for t in asked[own:]]
    out = [(form, shown, t) for t, shown in questions for form in ("own", "own, other order", "own, first kept")]
    if len(family["tasks"]) >= 5:
        others = strangers(families, number)

        def one_each(f):
            return [f["tasks"][int(t)][int(rng.integers(len(f["tasks"][int(t)])))] for side in lent(f) for t in rng.choice(side, 2, replace=False)]
        for t, _ in questions:
            true = one_each(family)
            out += [("beside", true, t), ("halves", true, t)]
            if others:
                wrong = one_each(families[others[int(rng.integers(len(others)))]])
                out += [("beside, wrong front", wrong[:2] + true[2:], t), ("beside, wrong back", true[:2] + wrong[2:], t)]
            if len(lent(family)[0]) > 2:
                out += [(form, true, t) for form in ("fixed", *(("fixed, wrong front", "fixed, wrong back") if others else ()))]
    return out


def interval(values: np.ndarray, families: np.ndarray, rng, weights: np.ndarray | None = None, draws: int = 1000) -> list:
    """Share in percent, its 95% interval, families drawn with replacement, and the number of questions; weights 0 leave a question out."""
    weights = np.ones(len(values)) if weights is None else weights.astype(float)
    if not weights.sum():
        return [None, None, None, 0]
    names, place = np.unique(families, return_inverse=True)
    top, bottom = np.bincount(place, values * weights), np.bincount(place, weights)
    drawn = rng.integers(len(names), size=(draws, len(names)))
    t, b = top[drawn].sum(1), bottom[drawn].sum(1)
    low, high = np.percentile(t[b > 0] / b[b > 0], [2.5, 97.5])
    return [*(round(100 * float(v), 1) for v in (top.sum() / bottom.sum(), low, high)), int(weights.sum())]


def places_of(codes: dict, groups: dict, steps: int, rng) -> dict:
    """codes: (group, family, task) -> (pairs, steps). What `places` and `same part` of the header are."""
    seen = {half: {"front": [], "back": [], "nothing": []} for half in (0, 1)}  # (family, same code at each place) of pairs of tasks
    number = 0
    for group, families in groups.items():
        for f, family in enumerate(families):
            notes, number = family["notes"], number + 1
            if len(notes) < 5:
                continue
            for side, tasks in zip(("front", "back"), lent(family)):
                two = [(a, b) for a in (0, *tasks) for b in (0, *tasks) if a != b and notes[a]["inputs of"] != notes[b]["inputs of"]]
                if two:
                    a, b = two[int(rng.integers(len(two)))]
                    seen[f % 2][side].append((number, codes[group, f, a][0] == codes[group, f, b][1]))
            others = [o for o in range(f % 2, len(families), 2) if families[o]["notes"][0]["kind"] == notes[0]["kind"]
                      and families[o]["notes"][0]["inputs of"] != notes[0]["inputs of"] and not set(families[o]["notes"][0]["classes"]) & set(notes[0]["classes"])]
            if others:
                seen[f % 2]["nothing"].append((number, codes[group, f, 0][0] == codes[group, others[int(rng.integers(len(others)))], 0][1]))
    share = {half: {k: np.mean([v for _, v in got], axis=0) if got else np.zeros(steps) for k, got in by.items()} for half, by in seen.items()}
    gain = {side: share[0][side] - share[0]["nothing"] for side in ("front", "back")}
    front = [s for s in range(steps) if gain["front"][s] > gain["back"][s]]
    back = [s for s in range(steps) if s not in front]

    def at(k, s):
        return interval(np.array([v[s] for _, v in seen[1][k]]), np.array([n for n, _ in seen[1][k]]), rng) if seen[1][k] else [None, None, None, 0]
    told = {"places": {k: [round(100 * float(v), 1) for v in share[1][k]] for k in share[1]}, "front": [s + 1 for s in front], "back": [s + 1 for s in back]}
    for side, own in (("front", front), ("back", back)):
        best = max(own, key=lambda s: gain[side][s], default=None)
        told[f"same {side}"] = None if best is None else {"place": best + 1, "same part": at(side, best), "nothing": at("nothing", best),
                                                          "mean of its places": round(100 * float(np.mean([share[1][side][s] for s in own])), 1)}
    return told


def most_common(rows_of: list) -> int:
    return collections.Counter(int(v) for v in rows_of).most_common(1)[0][0]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--code", type=Path, required=True, help="the src folder the run was trained with")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--tasks", type=Path, required=True, help="test_packed/ of joined_tasks.py")
    parser.add_argument("--practice", type=Path, help="practice.json of the packed stream: how many tasks of it have each part")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tokens", type=int, default=24000, help="a batch holds at most this many tokens")
    parser.add_argument("--families", type=int, help="only the first so many of every group")
    parser.add_argument("--cpu", type=int, metavar="THREADS", help="for a test of the script without a GPU")
    args = parser.parse_args()
    import torch
    import torch.nn.functional as F
    if args.cpu:
        sys.path.insert(0, str(args.code))
        from mdl_primitives import without_a_gpu
        without_a_gpu(args.cpu)
    common, model, checkpoint = mdl_model.load(args.code, args.checkpoint)
    groups = {g: f[: args.families] for g, f in Families(args.tasks).groups.items()}
    book = model.program if hasattr(model, "program") else None
    steps, seen = model.config.loop_iterations if book is not None else 0, {}
    counts, programmer = model._compute_training_metric_counts, getattr(model, "_programmer_codes", None)
    longest, rng = model.config.max_seq_len, np.random.default_rng(0)
    result: dict = {"checkpoint": str(args.checkpoint), "epoch": checkpoint.get("epoch"), "groups": {}}

    fixed: dict = {}                                                            # (group, family, form) -> the program of six codes that stands for front and back
    if book is not None and hasattr(book, "codes"):                             # first the codes of two pairs of every task
        asked, order, chosen = [], [], []
        for group, families in groups.items():
            for f, family in enumerate(families):
                for t, task in enumerate(family["tasks"]):
                    asked.append(mdl_model.sequence(common, task[:2], task[-1], longest, key=(group, f, t)))
                    assert asked[-1]["pairs"] == 2

        def noted(*a, **k):
            got = programmer(*a, **k)
            chosen.append(got[1]["code_chosen"].cpu())
            return got
        model._programmer_codes = noted
        for batch in mdl_model.batches(asked, args.tokens):
            mdl_model.forward(model, batch, not args.cpu)
            order += [q["key"] for q in batch]
        model._programmer_codes = programmer
        codes = dict(zip(order, torch.cat(chosen).view(len(order), 2, steps).numpy()))
        used = torch.cat(chosen).numpy()
        result["codes used"] = [int(len(np.unique(used[:, s]))) for s in range(steps)]
        result["parts and places"] = told = places_of(codes, {g: groups[g] for g in KNOWN if g in groups}, steps, rng)
        print("parts and places", json.dumps(told), flush=True)
        many, stands = groups.get("many sources", []), []
        for f, family in enumerate(many):
            sides = {side: np.concatenate([codes["many sources", f, t] for t in tasks]) for side, tasks in zip(("front", "back"), lent(family))}
            stands.append([most_common(sides["front" if s + 1 in told["front"] else "back"][:, s]) for s in range(steps)])
        for f in range(len(many)):
            fixed["many sources", f, "fixed"] = stands[f]
            others = strangers(many, f)
            other = stands[others[int(rng.integers(len(others)))]] if others else None
            for side in ("front", "back") if others else ():
                fixed["many sources", f, f"fixed, wrong {side}"] = [(other if s + 1 in told[side] else stands[f])[s] for s in range(steps)]

    def per_question(logits, targets, valid, sequence_ids=None, num_sequences=None):
        wrong = valid & (logits.argmax(-1) != targets)
        seen["wrong"] = torch.zeros(num_sequences, dtype=torch.long, device=targets.device).scatter_add(0, sequence_ids, wrong.long()).cpu()
        return counts(logits, targets, valid, sequence_ids, num_sequences)
    model._compute_training_metric_counts = per_question
    questions = []
    for group, families in groups.items():
        for f in range(len(families)):
            for form, shown, target in asked_of(families, f, rng):
                if form == "own" or book is not None and (not form.startswith("fixed") or (group, f, form) in fixed):
                    questions.append(mdl_model.sequence(common, shown, target, longest, group=group, family=f, form=form))
                    assert questions[-1]["pairs"] == len(shown)
    right = {}
    for batch in mdl_model.batches(questions, args.tokens):
        if book is not None:
            place = torch.tensor([row for q in batch for row in rows(q["form"], steps, q["pairs"])]).cuda()
            given = torch.tensor([fixed.get((q["group"], q["family"], q["form"]), [-1] * steps) for q in batch for _ in range(q["pairs"])]).cuda()

            def handed(*a, place=place, given=given, **k):
                read, written = programmer(*a, **k)
                read = read.gather(1, place[:, :, None].expand(-1, -1, read.size(-1)))
                at = given[:, 0] >= 0
                if at.any():
                    values = F.normalize(book.codes.float(), dim=-1)[given[at]]
                    step = torch.einsum("psc,scw->pw", values, book.write.float())[:, None].expand(-1, read.size(1) - 1, -1) if getattr(book, "at_once", False) else values @ book.write.float()
                    read = read.clone()
                    read[at, 1:] = F.rms_norm(step, (book.width,)).to(read.dtype)
                return read, written
            model._programmer_codes = handed
        mdl_model.forward(model, batch, not args.cpu, compute_training_metrics=True)
        right.update({id(q): bool(w == 0) for q, w in zip(batch, seen["wrong"])})
    if programmer is not None:
        model._programmer_codes = programmer

    keep = collections.defaultdict(lambda: collections.defaultdict(list))
    for q in questions:
        keep[q["group"]][q["form"]].append((q["family"], right[id(q)]))
    practice = json.loads(args.practice.read_text()) if args.practice else {}
    about = {}
    for group, forms in keep.items():
        notes = [family["notes"] for family in groups[group]]
        side = [("front" if n[0]["inputs of"] == n[0]["front"][0] else "") + ("back" if n[0]["inputs of"] == n[0]["back"][0] else "") for n in notes]
        about[group] = [[n[0]["kind"], *n[0]["parts"], *n[0]["lines"], s, int(len(n) > 1 and n[1]["back"][0] == "drawn"), *(practice.get(p, 0) for p in n[0]["parts"])] for n, s in zip(notes, side)]
        told = {"families": len(groups[group])}
        family, own = (np.array(v) for v in zip(*forms["own"]))
        unit = np.array([n[0][NEW[group]][0] for n in notes])[family] if group in NEW else family
        told["programs"] = {str(u): round(100 * float(own[unit == u].mean()), 1) for u in np.unique(unit)} if group in NEW else {}
        for form, got in forms.items():
            ok = np.array([o for _, o in got])
            assert [f for f, _ in got] == family.tolist()                       # question for question the same as `own`
            told[form] = interval(ok, unit, rng)
            if form != "own":
                told[f"{form} of own"] = interval(ok, unit, rng, own)
            if "wrong" in form:                                                 # the input comes from the program of the part that is right
                told[f"{form} of own, not told by the input"] = interval(ok, unit, rng, own & np.array([side[f] == ("back" if "front" in form else "front") for f in family]))
        result["groups"][group] = told
        print(group, json.dumps(told), flush=True)
    result["right"] = {g: {form: [[int(f), int(ok)] for f, ok in got] for form, got in forms.items()} for g, forms in keep.items()}
    result["families"] = {"of each": ["kind", "front", "back", "front lines", "back lines", "inputs of", "a source shows the value", "front in the stream", "back in the stream"], **about}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result))


if __name__ == "__main__":
    main()
