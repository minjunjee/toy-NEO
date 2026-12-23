#!/usr/bin/env python3
"""Rules of 2, then 3, then 4 steps, three pairs each: does what was learned from short rules bring long ones within reach?

Every learner starts from the same executor (scripts/steps/train.py) that knows the 58 one-step operations. A new rule is met with frozen
weights: programs of at most two items (--most for `more`) are run on the three pairs, and of those that reproduce all three the one with
the fewest items, then the least loss, is taken; when none does, the one that gets most pairs right. An item is an operation or something
the learner has made of the rules it met. The learners differ only in what they do with a program they have found:

  forget   nothing: the items stay the 58 operations
  more     nothing, but it may put three operations in a row, which is more search than `note` and `fold` ever do
  note     the program is kept as one item, run operation by operation when it is used
  fold     as note, and in the sleep after the stage a new code is trained, with all weights, on what the program makes of stored inputs;
           it replaces the noted program when it does the same on at least 95% of other stored inputs. Every code there was before, those
           of earlier nights too, is replayed beside it
  direct   no program is looked for: a new code and all weights are trained in the sleep on the three given pairs beside the replay

Every rule reports how many programs reproduce its pairs, whether one of them is right (at least 95% of 64 new inputs), and whether the one
taken is.

    python scripts/steps/stream.py --seed 0 --share 100 --learner note --out runs/steps/note_share100_s0.json
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE)]
import train  # noqa: E402  (also puts scripts/rules on the path)
import world  # noqa: E402
from pretrain import optimizer  # noqa: E402

SIZES = (256, 2048, 16384)                                               # the executor is compiled for these numbers of grids and filled up to one
CHUNK = SIZES[-1]
STAGES = ("2", "3", "4")
TESTS = ("test holding", "test not holding")


class Items:
    """Things a program can be made of: each a sequence of rows of the code table, and the operations it stands for as far as known."""

    def __init__(self, count: int) -> None:
        self.rows, self.means = [(i,) for i in range(count)], [(i,) for i in range(count)]

    def add(self, rows, means) -> None:
        self.rows.append(tuple(rows)); self.means.append(tuple(means))

    def table(self, device):
        """(items, longest) rows, -1 where a sequence has ended, and the lengths."""
        most = max(map(len, self.rows))
        return torch.tensor([r + (-1,) * (most - len(r)) for r in self.rows], device=device), torch.tensor([len(r) for r in self.rows], device=device)

    def tree(self, device):
        """The sequences as a tree of their beginnings, so that a shared beginning is drawn once: for every length the parents (numbers of
        nodes, -1 for the start) and rows of its nodes, and for every item the number of the node where it ends."""
        number, levels = {(): -1}, []
        for length in range(1, max(map(len, self.rows)) + 1):
            nodes = list(dict.fromkeys(r[:length] for r in self.rows if len(r) >= length))
            for node in nodes:
                number[node] = len(number) - 1
            levels.append((torch.tensor([number[node[:-1]] for node in nodes], device=device), torch.tensor([node[-1] for node in nodes], device=device)))
        return levels, torch.tensor([number[r] for r in self.rows], device=device)


class Machine:
    """Runs items on grids and counts how many grids the executor drew."""

    def __init__(self, model, device) -> None:
        self.model, self.device, self.drawn = model, device, 0

    @torch.no_grad()
    def draw(self, rows, grid):
        """Grids (N,100), N at most CHUNK, each drawn with one row of the code table (N,): scores (N,100,10)."""
        n = len(grid)
        size = next(v for v in SIZES if v >= n)
        code = self.model.codes(rows)
        if n < size:
            grid, code = torch.cat([grid, grid[:1].expand(size - n, -1)]), torch.cat([code, code[:1].expand(size - n, -1)])
        self.drawn += n
        with torch.autocast(self.device.type, dtype=torch.bfloat16):
            return self.model.net(grid, code)[:n].float()

    @torch.no_grad()
    def through(self, rows, lengths, grid, goal=None):
        """Each grid (N,100) through its own sequence of rows (N,L). -> the grids, and with a goal the loss of the last drawing (N,)."""
        out, loss = grid.clone(), torch.zeros(len(grid), device=self.device)
        for step in range(rows.shape[1]):
            for part in torch.nonzero(lengths > step).flatten().split(CHUNK):
                if not len(part):                                         # no sequence here is that long
                    continue
                z = self.draw(rows[part, step], out[part])
                out[part] = z.argmax(-1)
                if goal is not None:
                    last = lengths[part] == step + 1
                    if last.any():
                        loss[part[last]] = F.cross_entropy(z[last].flatten(0, 1), goal[part[last]].flatten(), reduction="none").view(-1, world.CELLS).sum(1)
        return out, loss

    @torch.no_grad()
    def every(self, tree, grid, goal):
        """Every item on every grid: (N,100) and goals (N,100) -> the grids (N,items,100) and the loss of the last drawing (N,items)."""
        (levels, ends), n = tree, len(grid)
        outs, losses, all_out = grid[:, None], [], []
        done = 0                                                               # numbers of the nodes of the level before start here
        for depth, (parents, rows) in enumerate(levels):
            before = outs.expand(-1, len(parents), -1) if depth == 0 else outs[:, parents - done]
            done = 0 if depth == 0 else done + outs.shape[1]
            flat, code, want = before.flatten(0, 1), rows.repeat(n), goal.repeat_interleave(len(rows), 0)
            made, loss = [], []
            for part in torch.arange(len(flat), device=self.device).split(CHUNK):
                z = self.draw(code[part], flat[part])
                made.append(z.argmax(-1)); loss.append(F.cross_entropy(z.flatten(0, 1), want[part].flatten(), reduction="none").view(-1, world.CELLS).sum(1))
            outs = torch.cat(made).view(n, len(rows), -1)
            all_out.append(outs); losses.append(torch.cat(loss).view(n, -1))
        return torch.cat(all_out, 1)[:, ends], torch.cat(losses, 1)[:, ends]

    def program(self, items: Items, chosen, grid):
        """The answers of one program, a tuple of item numbers, to grids (m,100)."""
        rows = sum((items.rows[i] for i in chosen), ())
        return self.through(torch.tensor(rows, device=self.device).expand(len(grid), -1), torch.full((len(grid),), len(rows), device=self.device), grid)[0]


@torch.no_grad()
def search(machine: Machine, items: Items, x, y, most: int):
    """Programs of at most `most` items on the pairs x, y (n,100): [(right pairs, items used, loss, program, how many)] best first, all that
    reproduce every pair or, when there is none, the best one. The last item of the longest programs is tried on the first pair, and on the
    others only where it gets that one right. Before a third item the programs that have come to the same grids go on as one, the first of
    them; `how many` counts them all."""
    tree, (rows, lengths) = items.tree(machine.device), items.table(machine.device)
    n, k, found, best = len(x), len(rows), [], None

    def note(right, loss, program, many):
        nonlocal best
        if right == n:
            found.append((n, len(program), round(loss, 5), program, many))
        if best is None or (right, -len(program), -loss) > (best[0], -best[1], -best[2]):
            best = (right, len(program), loss, program, 1)
    states, tails, many = x[None], [()], [1]                                # (programs, n, 100)
    for length in range(1, most + 1):
        if length < most:
            p = len(states)
            out, loss = machine.every(tree, states.flatten(0, 1), y.repeat(p, 1))
            out, loss = out.view(p, n, k, -1).transpose(1, 2).flatten(0, 1), loss.view(p, n, k).sum(1).flatten()
            right = (out == y).all(2).sum(1)
            top = int((right.float() * 1e6 - loss).argmax())
            for i in {top, *torch.nonzero(right == n).flatten().tolist()}:
                note(int(right[i]), float(loss[i]), tails[i // k] + (i % k,), many[i // k])
            states, tails, many = out, [t + (i,) for t in tails for i in range(k)], [v for v in many for _ in range(k)]
            if length > 1:
                _, same, counts = torch.unique(states.flatten(1).to(torch.uint8), dim=0, return_inverse=True, return_counts=True)
                first = torch.full((len(counts),), len(states), device=machine.device).scatter_reduce_(0, same, torch.arange(len(states), device=machine.device), "amin")
                weight = torch.zeros(len(counts), dtype=torch.long, device=machine.device).index_add_(0, same, torch.tensor(many, device=machine.device))
                states, tails, many = states[first], [tails[i] for i in first.tolist()], weight.tolist()
            continue
        for at in torch.arange(len(states), device=machine.device).split(256):
            out, loss = machine.every(tree, states[at, 0], y[:1].expand(len(at), -1))
            right = (out == y[0]).all(2)
            top = int((right.float() * 1e6 - loss).argmax())
            i, j = torch.nonzero(right, as_tuple=True) if right.any() else (torch.tensor([top // k], device=machine.device), torch.tensor([top % k], device=machine.device))
            rest = n - 1
            more, cost = machine.through(rows[j].repeat_interleave(rest, 0), lengths[j].repeat_interleave(rest), states[at[i], 1:].flatten(0, 1), y[1:].repeat(len(i), 1))
            total = right[i, j].long() + (more.view(len(i), rest, -1) == y[1:]).all(2).sum(1)
            cost = loss[i, j] + cost.view(len(i), rest).sum(1)
            for a, b, r, c in zip(at[i].tolist(), j.tolist(), total.tolist(), cost.tolist()):
                note(r, c, tails[a] + (b,), many[a])
    return sorted(found, key=lambda f: (f[1], f[2])) if found else [best]


def sleep(machine: Machine, new_x, new_y, old_x, old_y, first: int, steps: int, lr: float, batch: int):
    """All weights and codes on the new codes' pairs (R,m,100), numbered from `first`, half of a batch, and on the pairs of every code there
    was before (first,k,100)."""
    model, device = machine.model, machine.device
    if len(old_x) != first:
        raise RuntimeError(f"{first} codes to keep and pairs of {len(old_x)}")
    model.train().requires_grad_(True)
    opt, schedule = optimizer(model, lr, steps, steps // 20 + 1)
    half = batch // 2
    with torch.compiler.set_stance("force_eager"):                        # a graph compiled with fixed weights passes them no gradient
        for step in range(steps):
            a, i = torch.randint(len(new_x), (half,), device=device), torch.randint(new_x.shape[1], (half,), device=device)
            b, j = torch.randint(len(old_x), (batch - half,), device=device), torch.randint(old_x.shape[1], (batch - half,), device=device)
            x, y = torch.cat([new_x[a, i], old_x[b, j]]).long(), torch.cat([new_y[a, i], old_y[b, j]]).long()
            with torch.autocast(device.type, dtype=torch.bfloat16):
                code = model.codes(torch.cat([a + first, b]), 0.1)
                loss = model.loss(x, y, code)[0].mean() / world.CELLS + 1e-3 * code.square().mean()
            opt.zero_grad(set_to_none=True); loss.backward()
            if step == 0 and any(p.grad is None for p in model.parameters()):
                raise RuntimeError("the sleep does not reach every weight")
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); schedule.step()
    model.eval().requires_grad_(False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--share", type=int, required=True)
    parser.add_argument("--learner", choices=("forget", "more", "note", "fold", "direct"), required=True)
    parser.add_argument("--base", type=Path, help="runs/steps/base_s<seed> when not given")
    parser.add_argument("--data", type=Path, default=Path("data/steps"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--support", type=int, default=3)
    parser.add_argument("--steps", type=int, default=4000, help="updates of a sleep")
    parser.add_argument("--batch", type=int, default=512)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--made", type=int, default=1024, help="stored inputs a found program is run on for its code")
    parser.add_argument("--rules", type=int, help="only the first so many rules of each group, to try things out")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    device = torch.device(args.device)
    torch.manual_seed(args.seed); torch.set_float32_matmul_precision("high")
    saved = torch.load((args.base or Path(f"runs/steps/base_s{args.seed}")) / "model.pt", map_location=device, weights_only=False)
    count = len(world.OPS)
    model = train.Executor(count).to(device)
    model.load_state_dict(saved["model"]); model.eval().requires_grad_(False)
    if device.type == "cuda":
        model.net.compile(dynamic=False)
    machine, items, most = Machine(model, device), Items(count), 3 if args.learner == "more" else 2
    with np.load(args.data / f"s{args.seed}_share{args.share}.npz") as f:
        X, Y, groups, programs = torch.from_numpy(f["x"]).to(device).long(), torch.from_numpy(f["y"]).to(device).long(), f["groups"], f["programs"]
    old_x, old_y = train.pool(2048, 10 + args.seed, device)               # the start of what the executor was trained on
    stored = world.patterns(8 * args.made, device, torch.Generator(device).manual_seed(5 + args.seed)).flatten(1)
    held_x, held_y = train.pool(64, 950 + args.seed, device)
    known = lambda: round(100 * float(train.exact(model, held_x, held_y).mean()), 2)  # noqa: E731
    rows, started, nights = [], time.time(), [{"operations exact %": known()}]
    n = args.support
    for stage in (*STAGES, *TESTS):
        numbers = np.nonzero(groups == stage)[0][: args.rules]
        solved = []
        for r in numbers:
            x, y, qx, qy = X[r, :n], Y[r, :n], X[r, n:], Y[r, n:]
            truth, drawn = tuple(int(o) for o in programs[r] if o >= 0), machine.drawn
            row = {"group": stage, "depth": len(truth), "program": [world.OPS[o] for o in truth]}
            if args.learner == "direct":
                right = items.rows and search(machine, items, x, y, 1)[0]
                solved.append((int(r), right[3], right[0] == n))
                row["right"] = round(float((machine.program(items, right[3], qx) == qy).all(1).float().mean()), 4)
            else:
                ranked = search(machine, items, x, y, most)
                row["drawn to search"] = machine.drawn - drawn
                holds = ranked[0][0] == n
                answers = torch.stack([machine.program(items, f[3], qx) for f in ranked[:64]])
                each = (answers == qy).all(2).float().mean(1)
                same = (answers[:, None] == answers[None]).all(3).sum(1).argmax(0)                             # the answer most programs give
                vote = answers[same, torch.arange(len(qx), device=device)]
                row |= {"programs that hold": sum(f[4] for f in ranked) if holds else 0, "a right one among them": bool(holds and each.max() >= 0.95), "right": round(float(each[0]), 4),
                        "right by vote": round(float((vote == qy).all(1).float().mean()), 4), "found": [world.OPS[o] for i in ranked[0][3] for o in items.means[i]], "items used": len(ranked[0][3])}
                solved.append((int(r), ranked[0][3], holds))
            rows.append(row)
        if stage in STAGES and args.learner in ("note", "fold", "direct"):
            start = len(items.rows)
            news = [s for s in solved if args.learner == "direct" or (s[2] and len(s[1]) > 1)]
            night = {"stage": stage, "new items": len(news)}
            if args.learner == "note":
                for _, chosen, _ in news:
                    items.add(sum((items.rows[i] for i in chosen), ()), sum((items.means[i] for i in chosen), ()))
            elif news:
                first, before = len(model.codes.table), copy.deepcopy(model.state_dict())
                if args.learner == "direct":
                    new_x, new_y = (torch.stack([t[r, :n] for r, _, _ in news]) for t in (X, Y))
                    fresh = torch.stack([model.codes.table[list(items.rows[c[0]])].mean(0) for _, c, _ in news])
                else:
                    pick = torch.randint(len(stored), (len(news), args.made + 128), device=device)
                    new_x = stored[pick]
                    made = torch.stack([machine.program(items, c, g) for (_, c, _), g in zip(news, new_x)])
                    new_x, new_y, test_x, test_y = new_x[:, : args.made], made[:, : args.made], new_x[:, args.made:], made[:, args.made:]
                    fresh = torch.stack([model.codes.table[[q for i in c for q in items.rows[i]]].mean(0) for _, c, _ in news])
                model.codes.table = torch.nn.Parameter(torch.cat([model.codes.table.detach(), fresh]), requires_grad=False)
                was = known()
                sleep(machine, new_x, new_y, old_x, old_y, first, args.steps, args.lr, args.batch)
                again = -(-old_x.shape[1] // new_x.shape[1])                                                     # their pairs join the replay
                old_x, old_y = (torch.cat([o, m.repeat(1, again, 1)[:, : o.shape[1]].to(o.dtype)]) for o, m in ((old_x, new_x), (old_y, new_y)))
                night["operations exact %, before and after"] = [was, known()]
                kept = night["operations exact %, before and after"][0] - night["operations exact %, before and after"][1] <= 2.0
                night["sleep kept"] = kept
                if not kept:
                    model.load_state_dict({**before, "codes.table": model.codes.table.detach()})
                same = torch.ones(len(news)) if args.learner == "direct" else train.exact(model, test_x, test_y, first)
                night["folded codes that do what their program did %"] = round(100 * float((same >= 0.95).float().mean()), 1)
                night["agreement of a folded code with its program %"] = round(100 * float(same.mean()), 2)
                for k, (r, chosen, _) in enumerate(news):
                    means = sum((items.means[i] for i in chosen), ())
                    if args.learner == "direct" or (kept and same[k] >= 0.95):
                        items.add((first + k,), means)
                    else:
                        items.add(sum((items.rows[i] for i in chosen), ()), means)
                if args.learner == "direct":
                    for k, r in enumerate(numbers):
                        rows[len(rows) - len(numbers) + k]["right after the sleep"] = round(float((machine.program(items, (start + k,), X[r, n:]) == Y[r, n:]).all(1).float().mean()), 4)
            nights.append(night)
        mine = [w for w in rows if w["group"] == stage]
        mean = lambda key: round(100 * float(np.mean([w[key] for w in mine])), 1) if mine and key in mine[0] else None  # noqa: E731
        print(json.dumps({"group": stage, "rules": len(mine), "answers right %": mean("right"), "after the sleep %": mean("right after the sleep"), "by vote %": mean("right by vote"), "a right program holds %": mean("a right one among them"),
                          "programs that hold, median": float(np.median([w.get("programs that hold", 0) for w in mine])), "grids drawn to search, a rule": round(float(np.mean([w.get("drawn to search", 0) for w in mine]))),
                          "items": len(items.rows), "seconds": round(time.time() - started), **({k: v for k, v in nights[-1].items() if k != "stage"} if nights[-1].get("stage") == stage else {})}), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"seed": args.seed, "share": args.share, "learner": args.learner, "support": n, "rows": rows, "nights": nights, "seconds": round(time.time() - started)}))


if __name__ == "__main__":
    main()
