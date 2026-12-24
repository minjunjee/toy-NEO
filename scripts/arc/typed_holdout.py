#!/usr/bin/env python3
"""What a perfect programmer could reach on tasks the step model never saw.

The 400 ARC training tasks are cut into folds (runs/typed_hold/folds.json: np.random.default_rng(0).permutation(400), np.array_split
into 7, each sorted). For a fold, a step model is trained on the re-ARC steps of every other task
(scripts/arc/typed_executor.py --hold-tasks). `eval` takes that model and the fold's tasks and, with the true plan of every task
given (scripts/arc/typed_chain_b.py), measures

  transfer   known operations on the held-out tasks' own steps (examples of tasks the model never saw), beside the same
             operations on unseen examples of the training tasks
  chain      the plan run on the ARC pairs of a held-out task whose every pair can be encoded. An operation is known when a
             training task has it in the step file, new otherwise. A task with only known operations is run as it is. For a task
             with new operations the code rows of those operations are first set by
               reuse   the known operation of the same type with the lowest loss on the fitting rows; no gradient
               row     gradient descent on the code row alone, the weights frozen, once from the reuse row and once from the
                       mean row of the type; the start with the lower final loss on the fitting rows is kept
               tune    as row, then every weight for --tune-steps steps on the fitting rows mixed one to one with training rows
             The fitting rows of a new operation are its steps in the task's demonstration pairs (the true intermediate values of
             the plan, every object), or its steps in the first K re-ARC examples of the task
  late       exactness of a new operation on the task's last re-ARC examples, which are never fitting rows
  control    operations that one training task alone has: the code row is forgotten and fitted again from K examples of that
             task. This is what fitting can find when the step model does hold the computation

A checkpoint without held-out tasks is the reference: every encodable task is run as it is.

`report` joins the folds.

    python scripts/arc/typed_holdout.py eval --run runs/typed_hold_f0 --folds runs/typed_hold/folds.json --fold 0
    python scripts/arc/typed_holdout.py eval --run runs/typed_exec_bc_s0
    python scripts/arc/typed_holdout.py report --runs runs/typed_hold_f0 ... --reference runs/typed_exec_bc_s0 --out runs/typed_hold
"""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import typed_chain_b  # noqa: E402
import typed_steps_b  # noqa: E402

SOURCES = (("demo", None), ("k3", 3), ("k10", 10), ("k30", 30), ("k100", 100), ("all", 10 ** 9))
TUNED = ("demo", "k30", "all")
TYPE_NAMES = {0: "select", 1: "query", 2: "transform", 3: "next object"}
OP, TYP = 3, 4                                                # places of the operation and the type in typed_executor.FIELDS
GROUP_CAP = 2048                                             # fitting rows kept for one operation


def take(batch, idx):
    return [x[idx] for x in batch]


def cat(batches):
    import torch
    return [torch.cat(xs) for xs in zip(*batches)]


def with_op(batch, op_ids):
    out = list(batch)
    out[OP] = op_ids
    return out


def score(model, batch, chunk: int = 2048):
    """Loss and exactness of every row, without gradient."""
    import torch
    from typed_executor import row_loss_and_right
    losses, rights = [], []
    with torch.no_grad():
        for s in range(0, len(batch[0]), chunk):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                l, r = row_loss_and_right(model, [x[s: s + chunk] for x in batch])
            losses.append(l.float()); rights.append(r)
    return torch.cat(losses), torch.cat(rights)


def best_known(model, batch, candidates, gen, cap: int = 24, chunk: int = 2048):
    """The candidate operation whose code row gives the lowest mean loss on a sample of at most `cap` of the rows: (op, loss)."""
    import torch
    n = len(batch[0])
    if n > cap:
        batch = take(batch, torch.randperm(n, generator=gen)[:cap].to(batch[0].device))
    m = len(batch[0])
    per = max(1, chunk // m)
    means = []
    for s in range(0, len(candidates), per):
        cs = candidates[s: s + per]
        tiled = [x.repeat(len(cs), *([1] * (x.dim() - 1))) for x in batch]
        l, _ = score(model, with_op(tiled, cs.repeat_interleave(m)), chunk=len(cs) * m)
        means.append(l.view(len(cs), m).mean(dim=1))
    means = torch.cat(means)
    k = int(means.argmin())
    return int(candidates[k]), float(means[k])


def fit_rows(model, groups, starts, steps: int, lr: float, per_op: int, gen, max_rows: int = 1024):
    """One code row a group, by gradient descent with the weights frozen. groups: batches, one new operation of one task each;
    starts: (G, d). Every group has a row of its own appended to the code table, so two tasks may fit the same operation
    differently, and the loss is the sum over groups of the mean loss of the group's rows, so a row's gradient comes from its own
    group alone. Returns the rows (G, d) and the mean loss and exactness of every group on all of its rows."""
    import torch
    from typed_executor import row_loss_and_right
    device = starts.device
    old = model.code
    n_ops, d = old.weight.shape
    g_all = len(groups)
    big = torch.nn.Embedding(n_ops + g_all, d).to(device)
    with torch.no_grad():
        big.weight[:n_ops] = old.weight
        big.weight[n_ops:] = starts
    asked = [p.requires_grad for p in model.parameters()]
    for p in model.parameters():
        p.requires_grad_(False)
    model.code = big
    big.weight.requires_grad_(True)
    opt = torch.optim.Adam([big.weight], lr=lr)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, s / max(1, steps)))))
    sizes = [min(len(b[0]), per_op) for b in groups]
    chunks, now, rows_now = [], [], 0                         # groups that go through the model together, at most max_rows rows
    for g, n in enumerate(sizes):
        if now and rows_now + n > max_rows:
            chunks.append(now); now, rows_now = [], 0
        now.append(g); rows_now += n
    if now:
        chunks.append(now)
    try:
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            for chunk in chunks:
                parts, owner = [], []
                for slot, g in enumerate(chunk):
                    b = groups[g]
                    n = len(b[0])
                    idx = torch.randint(n, (per_op,), generator=gen).to(device) if n > per_op else torch.arange(n, device=device)
                    parts.append(with_op(take(b, idx), torch.full((len(idx),), n_ops + g, device=device, dtype=b[OP].dtype)))
                    owner.append(torch.full((len(idx),), slot, device=device))
                batch, owner = cat(parts), torch.cat(owner)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    rows, _ = row_loss_and_right(model, batch)
                sums = torch.zeros(len(chunk), device=device).index_add_(0, owner, rows.float())
                (sums / torch.bincount(owner, minlength=len(chunk))).sum().backward()
            opt.step(); sched.step()
        with torch.no_grad():
            if not torch.equal(big.weight[:n_ops], old.weight):
                raise RuntimeError("a known code row moved while new rows were fitted")
            out = big.weight[n_ops:].detach().clone()
        stats = []
        for g, b in enumerate(groups):
            l, r = score(model, with_op(b, torch.full_like(b[OP], n_ops + g)))
            stats.append((float(l.mean()), float(r.float().mean())))
    finally:
        model.code = old
        for p, a in zip(model.parameters(), asked):
            p.requires_grad_(a)
    return out, stats


def tune(model, groups, gpu, replay_idx, steps: int, lr: float, gen, new_rows: int = 128, replay_rows: int = 128) -> None:
    """Every weight, on the fitting rows of the task's new operations and as many rows of the training tasks, equal weight."""
    import torch
    from typed_executor import row_loss_and_right
    device = gpu[0].device
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    per = max(1, new_rows // len(groups))
    for _ in range(steps):
        parts = []
        for b in groups:
            n = len(b[0])
            parts.append(take(b, torch.randint(n, (per,), generator=gen).to(device) if n > per else torch.arange(n, device=device)))
        new = cat(parts)
        m = len(new[0])
        j = replay_idx[torch.randint(len(replay_idx), (replay_rows,), generator=gen)].to(device)
        batch = cat([new, [x[j].long() for x in gpu]])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            rows, _ = row_loss_and_right(model, batch)
        rows = rows.float()
        loss = rows[:m].mean() + rows[m:].mean()
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()


@contextlib.contextmanager
def code_rows(model, rows: dict):
    """The given operations' code rows replaced for the time of the block."""
    w = model.code.weight.data
    kept = {o: w[o].clone() for o in rows}
    for o, v in rows.items():
        w[o] = v.to(w.dtype)
    try:
        yield
    finally:
        for o, v in kept.items():
            w[o] = v


def demo_rows(pre: dict, task: int) -> list:
    """(operation index, row) of the task's demonstration pairs in the step file's form (typed_steps_b.trace_b), every object of
    every list and every position of every split."""
    typed_steps_b.ARGS.update(per_object=10 ** 9, per_split=10 ** 9)
    out = []
    demos = [j for j in pre["jobs"] if j[0] == task and j[1] == "demo"]
    for e, (_, _, _, grid, _) in enumerate(demos):
        rows, _, _ = typed_steps_b.trace_b((pre["names"][task], task, e, grid))
        for r in rows:
            k = pre["index"].get((int(r[0]), str(r[1])))
            if k is not None:
                out.append((k, r))
    return out


def rows_to_batch(items: list, device):
    """trace_b rows to tensors in the order of typed_executor.FIELDS."""
    import torch
    cols = [np.stack([r[5] for _, r in items]), np.stack([r[6] for _, r in items]), np.stack([r[7] for _, r in items]),
            np.array([k for k, _ in items], dtype=np.int64), np.array([r[0] for _, r in items], dtype=np.int64),
            np.stack([r[9] for _, r in items]), np.stack([r[10] for _, r in items]), np.stack([r[11] for _, r in items]),
            np.stack([r[8] for _, r in items])]
    return [torch.from_numpy(np.ascontiguousarray(c)).long().to(device) for c in cols]


def cmd_eval(args) -> None:
    pre = typed_chain_b.prepare(args.arc, args.dsl, args.steps, True, args.processes)      # the pool runs before CUDA starts
    import torch
    from typed_executor import FIELDS, build, held_out
    assert FIELDS[OP] == "op" and FIELDS[TYP] == "type"
    started = time.time()
    device = torch.device("cuda")
    torch.manual_seed(args.seed)
    gen = torch.Generator().manual_seed(args.seed)
    saved = torch.load(args.run / "executor.pt", map_location=device)
    held = sorted(int(t) for t in saved.get("held_tasks", []))
    if args.folds is not None:
        if held != sorted(json.loads(args.folds.read_text())["folds"][args.fold]):
            raise ValueError("the checkpoint's held-out tasks are not the fold's")
    held_set = set(held)
    model = build(saved).to(device)
    model.load_state_dict(saved["state"]); model.eval()
    state0 = {k: v.clone() for k, v in model.state_dict().items()}

    with np.load(args.steps) as f:
        d = {k: f[k] for k in (*FIELDS, "task", "example", "op_type")}
    n_ops = len(d["op_type"])
    if n_ops != saved["ops"]:
        raise ValueError("the step file is not the one the model was trained on")
    task_arr, ex_arr, op_arr, row_type, op_type = d["task"], d["example"], d["op"], d["type"], d["op_type"]
    gpu = [torch.from_numpy(np.ascontiguousarray(d[k])).to(device) for k in FIELDS]
    held_rows = np.isin(task_arr, held)
    late = held_out(task_arr, ex_arr, 10)                     # the last examples of every task, as typed_executor's gate 1
    known = np.zeros(n_ops, dtype=bool)
    known[np.unique(op_arr[~held_rows])] = True
    weights = model.code.weight.data
    type_mean = {ty: weights[torch.from_numpy(known & (op_type == ty)).to(device)].mean(dim=0) for ty in range(4) if (known & (op_type == ty)).any()}
    candidates = {ty: torch.from_numpy(np.flatnonzero(known & (op_type == ty))).to(device) for ty in range(4)}

    def exact(idx: np.ndarray) -> np.ndarray:
        if len(idx) == 0:
            return np.zeros(0, dtype=bool)
        out = []
        for s in range(0, len(idx), 2048):
            j = torch.from_numpy(idx[s: s + 2048]).to(device)
            out.append(score(model, [x[j] for x in gpu])[1].cpu().numpy())
        return np.concatenate(out)

    run = typed_chain_b.chain_runner(model, pre["index"], device)
    by_task = defaultdict(list)
    for p in pre["ready"]:
        by_task[p[0]].append(p)

    def chain(t: int) -> dict:
        out = {"demo": [], "test": []}
        for p in by_task[t]:
            out[p[1]].append(run(p)[0])
        return out

    result: dict = {"run": str(args.run), "fold": args.fold if held else None, "held-out tasks": len(held), "tasks": {}, "control": {}}
    tasks = [t for t in pre["encodable"] if t in held_set or not held]
    new_of = {t: sorted(int(o) for o in pre["ops_of"][t] if not known[o]) for t in tasks}
    for t in tasks:
        result["tasks"][str(t)] = {"name": pre["names"][t], "operations": len(pre["ops_of"][t]), "new operations": new_of[t],
                                   "pairs": {k: sum(p[1] == k for p in by_task[t]) for k in ("demo", "test")}, "fit": {}}
        if not new_of[t]:
            result["tasks"][str(t)]["as it is"] = chain(t)
    print(json.dumps({"tasks": len(tasks), "with new operations": sum(bool(new_of[t]) for t in tasks), "seconds": round(time.time() - started)}), flush=True)

    if held:
        # ---- transfer of known operations to tasks never seen
        a = np.flatnonzero(held_rows & known[op_arr])
        b = np.flatnonzero(~held_rows & late)
        ra, rb = exact(a), exact(b)
        sum_a, n_a = np.bincount(op_arr[a], weights=ra, minlength=n_ops), np.bincount(op_arr[a], minlength=n_ops)
        sum_b, n_b = np.bincount(op_arr[b], weights=rb, minlength=n_ops), np.bincount(op_arr[b], minlength=n_ops)
        both = (n_a > 0) & (n_b > 0)
        transfer = {}
        for ty, name in TYPE_NAMES.items():
            ma, mb, mo = row_type[a] == ty, (row_type[b] == ty) & both[op_arr[b]], both & (op_type == ty)
            transfer[name] = {"held-out tasks, rows": int(ma.sum()), "held-out tasks, exact %": round(100 * float(ra[ma].mean()), 2) if ma.any() else None,
                              "training tasks' unseen examples, same operations, exact %": round(100 * float(rb[mb].mean()), 2) if mb.any() else None,
                              "operations in both": int(mo.sum()),
                              "mean over operations, held-out tasks %": round(100 * float((sum_a[mo] / n_a[mo]).mean()), 2) if mo.any() else None,
                              "mean over operations, training tasks %": round(100 * float((sum_b[mo] / n_b[mo]).mean()), 2) if mo.any() else None}
        result["transfer"] = transfer
        print(json.dumps({"transfer": transfer, "seconds": round(time.time() - started)}), flush=True)

        # ---- the operations to fit: the new ones of every task, and control operations of training tasks
        rng = np.random.default_rng(args.seed)
        late_n = np.bincount(op_arr[late & ~held_rows], minlength=n_ops)
        one = [o for o in range(n_ops) if known[o] and len(pre["op_task"][o]) == 1 and late_n[o] >= 5]
        control = sorted(int(o) for o in rng.choice(one, size=min(args.control, len(one)), replace=False)) if one else []
        keys = [("task", t, o) for t in tasks for o in new_of[t]] + [("control", next(iter(pre["op_task"][o])), o) for o in control]
        late_of = {key: np.flatnonzero((task_arr == key[1]) & (op_arr == key[2]) & late) for key in keys}
        demo_of = {t: demo_rows(pre, t) for t in sorted({key[1] for key in keys})}
        replay_idx = torch.from_numpy(np.flatnonzero(~held_rows & ~late))
        for o in control:
            t = next(iter(pre["op_task"][o]))
            result["control"][str(o)] = {"task": int(t), "type": TYPE_NAMES[int(op_type[o])], "late rows": int(len(late_of[("control", t, o)])),
                                         "trained %": round(100 * float(exact(late_of[("control", t, o)]).mean()), 2), "fit": {}}

        def late_exact(key) -> list:
            idx = late_of[key]
            return [int(exact(idx).sum()), int(len(idx))]

        for source, k_examples in SOURCES:
            groups, group_keys = [], []
            for key in keys:
                _, t, o = key
                if k_examples is None:
                    items = [(k, r) for k, r in demo_of[t] if k == o]
                    if not items:
                        continue
                    batch = rows_to_batch(items, device)
                else:
                    idx = np.flatnonzero((task_arr == t) & (op_arr == o) & ~late & (ex_arr < k_examples))
                    if len(idx) == 0:
                        continue
                    if len(idx) > GROUP_CAP:
                        idx = np.sort(rng.choice(idx, size=GROUP_CAP, replace=False))
                    j = torch.from_numpy(idx).to(device)
                    batch = [x[j].long() for x in gpu]
                groups.append(batch); group_keys.append(key)
            place = {key: g for g, key in enumerate(group_keys)}
            reuse_op, reuse_loss = [], []
            for key, batch in zip(group_keys, groups):
                ty = int(op_type[key[2]])
                cands = candidates[ty][candidates[ty] != key[2]]                    # a control operation may not find itself
                o_best, l_best = best_known(model, batch, cands, gen)
                reuse_op.append(o_best); reuse_loss.append(l_best)
            if groups:
                start_reuse = weights[torch.tensor(reuse_op, device=device)].clone()
                start_mean = torch.stack([type_mean[int(op_type[key[2]])] for key in group_keys])
                rows_a, stats_a = fit_rows(model, groups, start_reuse, args.fit_steps, args.fit_lr, args.per_op, gen)
                rows_b, stats_b = fit_rows(model, groups, start_mean, args.fit_steps, args.fit_lr, args.per_op, gen)
                pick_a = torch.tensor([sa[0] <= sb[0] for sa, sb in zip(stats_a, stats_b)], device=device)
                fitted = torch.where(pick_a[:, None], rows_a, rows_b)
                stats = [sa if sa[0] <= sb[0] else sb for sa, sb in zip(stats_a, stats_b)]
            print(json.dumps({"source": source, "groups": len(groups), "seconds": round(time.time() - started)}), flush=True)

            def vectors(t: int, how: str) -> dict:
                """Code rows for the task's new operations; an operation without fitting rows from this source gets its type's mean row."""
                out = {}
                for o in new_of[t]:
                    g = place.get(("task", t, o))
                    out[o] = type_mean[int(op_type[o])] if g is None else (weights[reuse_op[g]].clone() if how == "reuse" else fitted[g])
                return out

            for key in group_keys:
                if key[0] != "control":
                    continue
                g, o = place[key], key[2]
                entry = {"rows": int(len(groups[g][0])), "reuse operation": int(reuse_op[g]), "fit loss": round(stats[g][0], 4), "fit exact %": round(100 * stats[g][1], 2)}
                with code_rows(model, {o: weights[reuse_op[g]].clone()}):
                    entry["reuse"] = late_exact(key)
                with code_rows(model, {o: fitted[g]}):
                    entry["row"] = late_exact(key)
                result["control"][str(o)]["fit"][source] = entry

            for t in tasks:
                if not new_of[t]:
                    continue
                entry = {"rows": {str(o): int(len(groups[place[("task", t, o)]][0])) if ("task", t, o) in place else 0 for o in new_of[t]},
                         "fit exact %": {str(o): round(100 * stats[place[("task", t, o)]][1], 2) for o in new_of[t] if ("task", t, o) in place}}
                for how in ("reuse", "row"):
                    with code_rows(model, vectors(t, how)):
                        entry[how] = {"chain": chain(t), "late": {str(o): late_exact(("task", t, o)) for o in new_of[t]}}
                mine = [groups[place[("task", t, o)]] for o in new_of[t] if ("task", t, o) in place]
                if source in TUNED and mine:
                    for o, v in vectors(t, "row").items():
                        weights[o] = v
                    tune(model, mine, gpu, replay_idx, args.tune_steps, args.tune_lr, gen)
                    model.eval()
                    entry["tune"] = {"chain": chain(t), "late": {str(o): late_exact(("task", t, o)) for o in new_of[t]}}
                    model.load_state_dict(state0); model.eval()
                    weights = model.code.weight.data
                result["tasks"][str(t)]["fit"][source] = entry
            print(json.dumps({"source": source, "evaluated": True, "seconds": round(time.time() - started)}), flush=True)

    for k, v in model.state_dict().items():
        if not torch.equal(v, state0[k]):
            raise RuntimeError(f"the model was left changed: {k}")
    result["seconds"] = round(time.time() - started)
    (args.run / args.out_name).write_text(json.dumps(result, indent=1))
    print(json.dumps({"written": str(args.run / args.out_name), "seconds": result["seconds"]}), flush=True)


def cmd_paired(args) -> None:
    """The last re-ARC examples of every held-out task, steps of known operations only, run by the fold's model (task never seen)
    and by the reference model (task seen, these examples not): the same rows, so a difference is the task being new."""
    import torch
    from typed_executor import FIELDS, build, held_out
    device = torch.device("cuda")
    with np.load(args.steps) as f:
        d = {k: f[k] for k in (*FIELDS, "task", "example")}
    gpu = [torch.from_numpy(np.ascontiguousarray(d[k])).to(device) for k in FIELDS]
    late = held_out(d["task"], d["example"], 10)

    def load(run: Path):
        saved = torch.load(run / "executor.pt", map_location=device)
        model = build(saved).to(device)
        model.load_state_dict(saved["state"]); model.eval()
        return model, sorted(int(t) for t in saved.get("held_tasks", []))

    def exact(model, idx: np.ndarray) -> np.ndarray:
        out = []
        for s in range(0, len(idx), 2048):
            j = torch.from_numpy(idx[s: s + 2048]).to(device)
            out.append(score(model, [x[j] for x in gpu])[1].cpu().numpy())
        return np.concatenate(out)

    reference, none = load(args.reference)
    if none:
        raise ValueError("the reference model has held-out tasks")
    n_ops = int(d["op"].max()) + 1
    sums = {name: np.zeros(3) for name in TYPE_NAMES.values()}                # rows, fold model right, reference right
    for run in args.runs:
        model, held = load(run)
        held_rows = np.isin(d["task"], held)
        known = np.zeros(n_ops, dtype=bool)
        known[np.unique(d["op"][~held_rows])] = True
        idx = np.flatnonzero(held_rows & late & known[d["op"]])
        mine, theirs = exact(model, idx), exact(reference, idx)
        for ty, name in TYPE_NAMES.items():
            m = d["type"][idx] == ty
            sums[name] += (m.sum(), mine[m].sum(), theirs[m].sum())
        del model
    out = {name: {"rows": int(v[0]), "task never seen, exact %": round(100 * v[1] / v[0], 2), "task seen, exact %": round(100 * v[2] / v[0], 2)} for name, v in sums.items() if v[0]}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "holdout_paired.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def all_right(c: dict, kinds=("demo", "test")) -> bool:
    return all(all(c[k]) for k in kinds)


def cmd_report(args) -> None:
    folds = [json.loads((r / args.name).read_text()) for r in args.runs]
    ref = json.loads((args.reference / args.name).read_text())["tasks"] if args.reference else {}
    tasks = {}
    for f in folds:
        for t, v in f["tasks"].items():
            if t in tasks:
                raise ValueError(f"task {t} is held out in two folds")
            tasks[t] = v
    plain = [t for t, v in tasks.items() if not v["new operations"]]
    new = [t for t, v in tasks.items() if v["new operations"]]

    def count(ts, get) -> dict:
        got = [get(t) for t in ts]
        return {"tasks": len(ts), "demonstrations and test": sum(g is not None and all_right(g) for g in got), "test": sum(g is not None and all_right(g, ("test",)) for g in got)}

    def ref_of(t):
        return ref[t]["as it is"] if t in ref else None

    out = {"folds": len(folds), "held-out tasks": sum(f["held-out tasks"] for f in folds), "encodable": len(tasks),
           "only known operations": {"never seen, as it is": count(plain, lambda t: tasks[t]["as it is"]), "seen in training (reference)": count(plain, ref_of)},
           "with new operations": {"seen in training (reference)": count(new, ref_of)}}
    curves = defaultdict(dict)
    for source, _ in SOURCES:
        for how in ("reuse", "row", "tune"):
            got = [tasks[t]["fit"].get(source, {}).get(how) for t in new]
            if not any(g is not None for g in got):
                continue
            c = count(new, lambda t: (tasks[t]["fit"].get(source, {}).get(how) or {}).get("chain"))
            late = [(e, n) for g in got if g is not None for e, n in g["late"].values() if n]
            c["new operations, late examples exact %"] = round(100 * float(np.mean([e / n for e, n in late])), 2) if late else None
            c["new operations measured"] = len(late)
            out["with new operations"][f"{source}, {how}"] = c
            curves[how][source] = c
    control = [v for f in folds for v in f["control"].values()]
    ctrl = {"operations": len(control), "trained %": round(float(np.mean([v["trained %"] for v in control])), 2) if control else None}
    for source, _ in SOURCES:
        for how in ("reuse", "row"):
            vals = [v["fit"][source][how] for v in control if source in v["fit"]]
            if vals:
                ctrl[f"{source}, {how} %"] = round(100 * float(np.mean([e / n for e, n in vals])), 2)
                ctrl[f"{source}, operations"] = len(vals)
    out["control: operations of one training task, code row fitted again"] = ctrl
    transfer = {}
    for name in TYPE_NAMES.values():
        rows = [f["transfer"][name] for f in folds if f.get("transfer") and f["transfer"][name]["operations in both"]]
        if rows:
            w = np.array([r["operations in both"] for r in rows], dtype=float)
            transfer[name] = {"operations": int(w.sum()),
                              "mean over operations, held-out tasks %": round(float(np.average([r["mean over operations, held-out tasks %"] for r in rows], weights=w)), 2),
                              "mean over operations, training tasks %": round(float(np.average([r["mean over operations, training tasks %"] for r in rows], weights=w)), 2)}
    out["transfer of known operations"] = transfer
    demo_best = max((curves[how]["demo"]["test"] for how in curves if "demo" in curves[how]), default=0)
    out["ceiling from the demonstrations alone"] = {"test right": out["only known operations"]["never seen, as it is"]["test"] + demo_best,
                                                    "of encodable": len(tasks), "of all": 400,
                                                    "reference, trained on every task": count(list(tasks), ref_of)["test"]}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "holdout_report.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    labels = [s for s, _ in SOURCES]
    names = {"demo": "demos", "k3": "3", "k10": "10", "k30": "30", "k100": "100", "all": "all"}
    fig, all_axes = plt.subplots(1, 3, figsize=(16.5, 4.4))
    bars, axes = all_axes[0], all_axes[1:]
    known_row, new_row = out["only known operations"], out["with new operations"]
    groups = [("every operation known\n(n = %d)" % len(plain), [("task seen in training", known_row["seen in training (reference)"]["test"], "#b0b0b0"),
                                                               ("task never seen", known_row["never seen, as it is"]["test"], "#1f6fb4")], len(plain)),
              ("with new operations\n(n = %d)" % len(new), [("task seen in training", new_row["seen in training (reference)"]["test"], "#b0b0b0")]
               + [("never seen, new operation from the demos: " + title_, new_row[f"demo, {how}"]["test"], col) for how, title_, col in
                  (("reuse", "nearest known code", "#8a8a8a"), ("row", "new code row", "#6aa5d8"), ("tune", "code row, then weights", "#c2452d")) if f"demo, {how}" in new_row], len(new))]
    x, ticks, seen_labels = 0.0, [], set()
    for name, items, n in groups:
        first = x
        for label, value, col in items:
            bars.bar(x, 100 * value / max(1, n), width=0.8, color=col, label=None if label in seen_labels else label)
            bars.text(x, 100 * value / max(1, n) + 1.5, str(value), ha="center", fontsize=9)
            seen_labels.add(label); x += 1
        ticks.append(((first + x - 1) / 2, name)); x += 0.8
    bars.set_xticks([t for t, _ in ticks]); bars.set_xticklabels([n for _, n in ticks])
    bars.set_ylabel("tasks with every test pair right (%)"); bars.set_ylim(0, 100); bars.grid(alpha=0.3, axis="y")
    bars.set_title("True plan given: tasks solved (number above the bar)", fontsize=10); bars.legend(fontsize=7.5)
    colours = {"reuse": "#8a8a8a", "row": "#1f6fb4", "tune": "#c2452d"}
    title = {"reuse": "nearest known code", "row": "new code row, weights frozen", "tune": "new code row, then all weights"}
    for how in ("reuse", "row", "tune"):
        xs = [i for i, s in enumerate(labels) if s in curves[how]]
        if not xs:
            continue
        axes[0].plot(xs, [100 * curves[how][labels[i]]["test"] / max(1, len(new)) for i in xs], marker="o", color=colours[how], label=title[how])
        axes[1].plot(xs, [curves[how][labels[i]]["new operations, late examples exact %"] for i in xs], marker="o", color=colours[how], label=title[how])
    if ref:
        axes[0].axhline(100 * count(new, ref_of)["test"] / max(1, len(new)), color="black", linestyle="--", linewidth=1, label="operation trained on 300 examples")
    xs = [i for i, s in enumerate(labels) if f"{s}, row %" in ctrl]
    if xs:
        axes[1].plot(xs, [ctrl[f"{labels[i]}, row %"] for i in xs], marker="s", linestyle=":", color="#2a8a4a", label="control: known operation, code row forgotten")
        axes[1].axhline(ctrl["trained %"], color="#2a8a4a", linestyle="--", linewidth=1, label="control as trained")
    for ax, ylabel, head in ((axes[0], "tasks with every test pair right (%)", f"Held-out tasks with new operations (n = {len(new)})"),
                             (axes[1], "step exact on unseen examples (%)", "The new operation alone")):
        ax.set_xticks(range(len(labels))); ax.set_xticklabels([names[s] for s in labels])
        ax.set_xlabel("examples the new operation is fitted on"); ax.set_ylabel(ylabel); ax.set_title(head, fontsize=10)
        ax.set_ylim(0, 100); ax.grid(alpha=0.3); ax.legend(fontsize=7.5)
    fig.tight_layout()
    fig.savefig(args.out / "holdout_report.png", dpi=200)
    print(f"figure {args.out / 'holdout_report.png'}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("eval")
    e.add_argument("--run", type=Path, required=True)
    e.add_argument("--folds", type=Path)
    e.add_argument("--fold", type=int, default=0)
    e.add_argument("--steps", type=Path, default=Path("data/arc/typed_steps16_bc.npz"))
    e.add_argument("--arc", type=Path, default=Path("data/arc/arc_training_30.npz"))
    e.add_argument("--dsl", type=Path, default=Path("/data/minjun_dev/toy-NEO/arc/re-arc"))
    e.add_argument("--processes", type=int, default=32)
    e.add_argument("--seed", type=int, default=0)
    e.add_argument("--control", type=int, default=40, help="operations of one training task whose code row is fitted again")
    e.add_argument("--fit-steps", type=int, default=300)
    e.add_argument("--fit-lr", type=float, default=0.03)
    e.add_argument("--per-op", type=int, default=16, help="rows of one operation in a fitting step")
    e.add_argument("--tune-steps", type=int, default=300)
    e.add_argument("--tune-lr", type=float, default=1e-4)
    e.add_argument("--out-name", default="holdout.json")
    e.set_defaults(fn=cmd_eval)
    r = sub.add_parser("report")
    r.add_argument("--runs", type=Path, nargs="+", required=True)
    r.add_argument("--reference", type=Path)
    r.add_argument("--name", default="holdout.json")
    r.add_argument("--out", type=Path, required=True)
    r.set_defaults(fn=cmd_report)
    q = sub.add_parser("paired")
    q.add_argument("--runs", type=Path, nargs="+", required=True)
    q.add_argument("--reference", type=Path, required=True)
    q.add_argument("--steps", type=Path, default=Path("data/arc/typed_steps16_bc.npz"))
    q.add_argument("--out", type=Path, required=True)
    q.set_defaults(fn=cmd_paired)
    args = parser.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
