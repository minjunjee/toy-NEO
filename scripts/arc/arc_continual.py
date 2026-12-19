"""Continual learning on real 16x16 ARC tasks (re-ARC, pairs whose change touches an input object) with the where/what model of
neo_arc_v2.py. Tasks arrive in phases; old tasks are kept by one of five recipes, and every task is measured on held-out pairs.

  select   train one model on all object tasks (train split), measure each task on its validation pairs, write the best tasks.
  run      phases of tasks with one recipe:
             joint     every task from the start, as many steps as all phases together (upper reference)
             finetune  phases one after another, nothing kept
             derpp     a memory of pairs per old task replayed with their stored code, mask and colour; cross-entropy plus the
                       squared difference to the stored executor logits (DER++)
             derpp_keep  derpp, and the selector is pulled to the masks it gave the memory pairs when they were stored
             ours      memory episodes of each old task go through the same hard-EM E step as new data (codes re-assigned by
                       execution), the selector is pulled to its stored masks, straight-through masks, and a two-way gate: a phase is
                       kept only if the mean validation accuracy over all seen tasks, old and new, does not fall
Measurement: a query from the held-out (test) pairs of a task, four demonstrations from its training pairs, frozen weights, the code
searched to reproduce the demonstrations; with the selector's mask and with the observed target as the mask.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import neo_arc_v2 as A  # noqa: E402

S, V, PAD = A.S, A.V, A.PAD


def load_tasks(path, min_rows=20, split_seed=0):
    """re-ARC same-size partial-edit tasks, object pairs only; per task a fixed split of rows into train 70%, val 15%, test 15%."""
    from scipy import ndimage
    with np.load(path) as f:
        x, y, task = f["inputs"].astype(np.int64), f["outputs"].astype(np.int64), f["task"].astype(np.int64)
    keep = np.array([A.same_size_partial(a, b) for a, b in zip(x, y)])
    touched = np.zeros(x.shape, dtype=np.uint8)
    tasks = {}
    rng = np.random.default_rng(split_seed)
    for t in np.unique(task):
        rows = np.flatnonzero((task == t) & keep)
        if not (len(rows) >= 10 and len(rows) >= 0.8 * (task == t).sum()):
            continue
        obj = []
        for r in rows:
            g, ch = x[r], (x[r] != y[r]) & (x[r] != PAD)
            vals, cnt = np.unique(g[g != PAD], return_counts=True); bgc = vals[cnt.argmax()]
            for c in vals:
                if c == bgc:
                    continue
                lab, n = ndimage.label(g == c)
                for i in range(1, n + 1):
                    if ch[lab == i].any():
                        touched[r][lab == i] = 1
            if touched[r].any():
                obj.append(r)
        if len(obj) < min_rows:
            continue
        obj = rng.permutation(np.array(obj))
        n_val = n_test = max(3, int(0.15 * len(obj)))
        tasks[int(t)] = {"train": obj[: len(obj) - n_val - n_test], "val": obj[len(obj) - n_val - n_test: len(obj) - n_test], "test": obj[len(obj) - n_test:]}
    return x, y, touched, tasks


def make_model(args, device):
    return A.build(args.kt, args.d, args.layers_read, args.layers_sel, args.layers_exe, zdim=args.zdim, context=True, rich=True,
                   reader_objects=True, coords=True, exe_coords=bool(args.exe_coords), exe_loops=args.exe_loops, colour_in=args.colour_in, sel_loops=args.sel_loops).to(device)


def batch_from_rows(x, y, touched, row_sets, rng, perm_on, aug=True):
    """row_sets: list of 5-row arrays -> tensors (B,5,S,S) of inputs, outputs, observed targets, with a symmetry and colour permutation
    per episode when aug; also the symmetry of each episode (to transform stored masks the same way)."""
    b = len(row_sets)
    xb, yb, tb = (np.empty((b, 5, S, S), dtype=np.int64) for _ in range(3))
    syms = np.zeros(b, dtype=np.int64)
    for i, rows in enumerate(row_sets):
        on = aug[i] if isinstance(aug, (list, tuple)) else aug                # aug may be one flag or a flag per episode
        sym = int(rng.integers(8)) if on else 0
        perm = np.arange(V)
        if on and perm_on:
            perm[1:10] = 1 + rng.permutation(9)
        syms[i] = sym
        for k, r in enumerate(rows):
            xb[i, k], yb[i, k] = A.transform(x[r], sym, perm), A.transform(y[r], sym, perm)
            tb[i, k] = (A.transform(np.where(x[r] == PAD, PAD, touched[r]), sym, np.arange(V)) == 1).astype(np.int64)
    return xb, yb, tb, syms


def colour_of(xb, yb, kind):
    if kind == "none":
        return None
    cnt = A.new_colour_counts(xb, yb)
    return A.colour_input(cnt.sum(1, keepdim=True) - cnt, kind).flatten(0, 1)


def episode_loss(model, xb, yb, tb, args, step, use, device, keep_target=None, price_step=None):
    """the training loss of neo_arc_v2.train for a batch of 5-pair episodes; keep_target (B,5,S,S) or None: stored masks the selector is
    pulled to (mask keeping), with nan where nothing is stored."""
    import torch
    xb, yb = torch.as_tensor(xb, device=device), torch.as_tensor(yb, device=device)
    b, n = xb.shape[:2]
    xf, yf = xb.flatten(0, 1), yb.flatten(0, 1)
    bg = A.background(xf); there = (xf != PAD).float()
    col = colour_of(xb, yb, args.colour_in)
    price = args.price * max(0.0, 1 - (step if price_step is None else price_step) / args.price_until)   # the price restarts each phase
    with torch.autocast("cuda", dtype=torch.bfloat16):
        z = model.leave_one_out(xb, yb).flatten(0, 1).float()
        soft = torch.sigmoid(model.selector(xf, z).float()) * there
    m = ((soft > 0.5).float() + soft - soft.detach()) if step >= args.hard_from else soft
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        md = m.detach(); cost = []
        for t in range(args.kt):
            tt = torch.full((len(xf),), t, device=device)
            cost.append(A.nll(A.recompose(model.executor(xf, bg, md, tt, col), md, xf, bg), yf).view(b, n).sum(1))
        cost = torch.stack(cost, 1) + price * torch.as_tensor(use / use.sum(), device=device) * 100
        t_star = cost.argmin(1)
    for v in t_star.tolist():
        use[v] += 1
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logp = A.recompose(model.executor(xf, bg, m, t_star.repeat_interleave(n), col), m, xf, bg)
        loss = A.nll(logp, yf).mean() / (S * S) + args.m_size * (soft.sum((1, 2)) / there.sum((1, 2)).clamp(min=1)).mean()
        want = torch.as_tensor(tb, device=device).float().flatten(0, 1)
        sc = soft.clamp(1e-6, 1 - 1e-6)
        loss = loss + (-(args.pos_weight * want * sc.log() + (1 - want) * (1 - sc).log()) * there).sum() / there.sum()
        if keep_target is not None:
            kt_ = torch.as_tensor(keep_target, device=device).float().flatten(0, 1)
            on = ~torch.isnan(kt_[:, 0, 0])
            if on.any():
                k = kt_[on]
                loss = loss + args.keep * (-(k * sc[on].log() + (1 - k) * (1 - sc[on]).log()) * there[on]).sum() / there[on].sum().clamp(min=1)
    right = (logp.argmax(-1) == yf).flatten(1).all(1).float().mean().item()
    return loss, right


def store_memory(model, x, y, touched, task_rows, args, device):
    """for a finished task: up to --memory training rows, with (for DER++) the code, mask, colour and executor logits the model gives them
    now, read in episodes of 5 rows without augmentation."""
    import torch
    rows = np.array(task_rows[: args.memory])
    rows = rows[: (len(rows) // 5) * 5]
    items = {"rows": rows, "mask": [], "code": [], "colour": [], "logits": []}
    rng = np.random.default_rng(0)
    xb, yb, tb, _ = batch_from_rows(x, y, touched, [rows[i:i + 5] for i in range(0, len(rows), 5)], rng, False, aug=False)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        xt, yt = torch.as_tensor(xb, device=device), torch.as_tensor(yb, device=device)
        b, n = xt.shape[:2]; xf, yf = xt.flatten(0, 1), yt.flatten(0, 1); bg = A.background(xf); there = (xf != PAD).float()
        col = colour_of(xt, yt, args.colour_in)
        z = model.leave_one_out(xt, yt).flatten(0, 1).float()
        m = (torch.sigmoid(model.selector(xf, z).float()) > 0.5).float() * there
        cost = torch.stack([A.nll(A.recompose(model.executor(xf, bg, m, torch.full((len(xf),), t, device=device), col), m, xf, bg), yf).view(b, n).sum(1)
                            for t in range(args.kt)], 1)
        code = cost.argmin(1).repeat_interleave(n)
        logits = model.executor(xf, bg, m, code, col).float()
    items["mask"], items["code"], items["logits"] = m.cpu(), code.cpu(), logits.cpu()
    items["colour"] = col.cpu() if col is not None else None
    return items


def heldout_accuracy(model, x, y, touched, tasks, task_ids, split, args, device, n_ep=24, mask_mode="selector"):
    """per task: n_ep episodes, a query from the split's rows and four demonstrations from the training rows, no augmentation; the code is
    searched to reproduce the demonstrations; returns {task: accuracy}"""
    import torch
    out = {}
    rng = np.random.default_rng(7)
    for t in task_ids:
        sets = [np.concatenate([rng.choice(tasks[t]["train"], 4, replace=False), [q]]) for q in rng.choice(tasks[t][split], n_ep, replace=True)]
        xb, yb, tb, _ = batch_from_rows(x, y, touched, sets, rng, False, aug=False)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            xt, yt = torch.as_tensor(xb, device=device), torch.as_tensor(yb, device=device)
            b = len(xt)
            dx, dy = xt[:, :4], yt[:, :4]
            zq = model.read_batch(dx, dy).float()                              # (b,zdim) from the 4 demonstrations
            zd = model.leave_one_out(dx, dy).float()                           # (b,4,zdim)
            z = torch.cat([zd, zq[:, None]], 1).flatten(0, 1)
            xf, yf = xt.flatten(0, 1), yt.flatten(0, 1); bg = A.background(xf); there = (xf != PAD).float()
            if mask_mode == "observed":
                m = torch.as_tensor(tb, device=device).float().flatten(0, 1)
            else:
                m = (torch.sigmoid(model.selector(xf, z).float()) > 0.5).float() * there
            col = None
            if args.colour_in != "none":
                cnt = A.new_colour_counts(dx, dy)                              # (b,4,10)
                cd = A.colour_input(cnt.sum(1, keepdim=True) - cnt, args.colour_in)
                cq = A.colour_input(cnt.sum(1, keepdim=True), args.colour_in)
                col = torch.cat([cd, cq], 1).flatten(0, 1)
            best_cost, best_pred = None, None
            for tcode in range(args.kt):
                tt = torch.full((len(xf),), tcode, device=device)
                logp = A.recompose(model.executor(xf, bg, m, tt, col), m, xf, bg)
                c = A.nll(logp, yf).view(b, 5)[:, :4].sum(1)
                pred = logp.argmax(-1).view(b, 5, S, S)[:, 4]
                if best_cost is None:
                    best_cost, best_pred = c, pred
                else:
                    better = c < best_cost
                    best_cost = torch.where(better, c, best_cost); best_pred = torch.where(better[:, None, None], pred, best_pred)
            out[t] = float((best_pred == yt[:, 4]).flatten(1).all(1).float().mean().item())
    return out


def train_steps(model, opt, sched, x, y, touched, tasks, active, memory, args, device, steps, step0, use, rng, recipe):
    """steps of training on the active tasks; memory replay by the recipe. Every replay recipe sees the same data a step: batch minus
    n_mem new episodes and n_mem memory episodes. Memory episodes are augmented (symmetry) only for the hard-EM recipes and only with
    --mem-aug 1: stored codes and logits belong to the stored orientation, so DER++ cannot use a rotated memory pair."""
    import torch
    rights = []
    old = [t for t in memory]
    em_replay = recipe in ("ours", "ours_nokeep")
    replay = bool(old) and (em_replay or recipe in ("derpp", "derpp_keep"))
    n_mem = max(1, int(round(args.batch * args.replay_share))) if replay else 0
    n_new = args.batch - n_mem
    for s in range(steps):
        step = step0 + s
        sets = [rng.choice(tasks[active[rng.integers(len(active))]]["train"], 5, replace=False) for _ in range(n_new)]
        aug = [True] * n_new
        keep_target = None
        if replay:
            mem_tasks = [old[rng.integers(len(old))] for _ in range(n_mem)]
            mem_sets = [rng.choice(len(memory[t]["rows"]), 5, replace=False) for t in mem_tasks]
        if replay and em_replay:
            sets = sets + [memory[t]["rows"][ix] for t, ix in zip(mem_tasks, mem_sets)]
            aug = aug + [bool(args.mem_aug)] * n_mem
        xb, yb, tb, syms = batch_from_rows(x, y, touched, sets, rng, args.perm, aug=aug)
        if replay and recipe == "ours" and args.keep > 0:
            keep_target = np.full((len(sets), 5, S, S), np.nan, dtype=np.float32)
            for i in range(n_new, len(sets)):
                t, ix = mem_tasks[i - n_new], mem_sets[i - n_new]
                for k, j in enumerate(ix):
                    stored = memory[t]["mask"][j].numpy()
                    tg = np.where(x[memory[t]["rows"][j]] == PAD, PAD, stored.astype(np.int64))
                    keep_target[i, k] = (A.transform(tg, int(syms[i]), np.arange(V)) == 1).astype(np.float32)
        loss, right = episode_loss(model, xb, yb, tb, args, step, use, device, keep_target, price_step=s)
        if replay and not em_replay:                                           # DER++ on stored episodes of old tasks, no augmentation
            pick = [(t, int(j)) for t, ix in zip(mem_tasks, mem_sets) for j in ix]
            rows = [memory[t]["rows"][j] for t, j in pick]
            xm = torch.as_tensor(np.stack([x[r] for r in rows]), device=device); ym = torch.as_tensor(np.stack([y[r] for r in rows]), device=device)
            mm = torch.stack([memory[t]["mask"][j] for t, j in pick]).to(device)
            cm = torch.stack([memory[t]["code"][j] for t, j in pick]).to(device)
            lm = torch.stack([memory[t]["logits"][j] for t, j in pick]).to(device)
            colm = torch.stack([memory[t]["colour"][j] for t, j in pick]).to(device) if memory[old[0]]["colour"] is not None else None
            with torch.autocast("cuda", dtype=torch.bfloat16):
                bgm = A.background(xm)
                lg = model.executor(xm, bgm, mm, cm, colm).float()
                lp = A.recompose(lg, mm, xm, bgm)
                loss = loss + args.der_beta * A.nll(lp, ym).mean() / (S * S) + args.der_alpha * ((lg - lm) ** 2).mean()
                if args.der_sel_mem or recipe == "derpp_keep":
                    zm = model.leave_one_out(xm.view(n_mem, 5, S, S), ym.view(n_mem, 5, S, S)).flatten(0, 1).float()
                    th = (xm != PAD).float()
                    softm = torch.sigmoid(model.selector(xm, zm).float()) * th
                    scm = softm.clamp(1e-6, 1 - 1e-6)
                if args.der_sel_mem:                                           # the selecting side learns from the memory pairs as in the hard-EM recipes:
                    wantm = torch.as_tensor(np.stack([touched[r] for r in rows]), device=device).float()   # their observed target and the size cost
                    loss = loss + (-(args.pos_weight * wantm * scm.log() + (1 - wantm) * (1 - scm).log()) * th).sum() / th.sum() \
                        + args.m_size * (softm.sum((1, 2)) / th.sum((1, 2)).clamp(min=1)).mean()
                if recipe == "derpp_keep" and args.keep > 0:                   # and is pulled to its stored masks
                    loss = loss + args.keep * (-(mm * scm.log() + (1 - mm) * (1 - scm).log()) * th).sum() / th.sum()
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
        rights.append(right)
        if (s + 1) % 200 == 0:
            use *= 0.9
    return float(np.mean(rights[-200:])) if rights else None


def cmd_select(args):
    import torch
    torch.manual_seed(args.seed); rng = np.random.default_rng(args.seed); device = torch.device("cuda")
    x, y, touched, tasks = load_tasks(args.rearc)
    ids = sorted(tasks)
    print(json.dumps({"object tasks with enough pairs": len(ids)}), flush=True)
    model = make_model(args, device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 500) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / args.steps))))
    use = np.ones(args.kt)
    t0 = time.time()
    for k in range(0, args.steps, 1000):
        r = train_steps(model, opt, sched, x, y, touched, tasks, ids, {}, args, device, min(1000, args.steps - k), k, use, rng, "finetune")
        print(json.dumps({"step": min(k + 1000, args.steps), "train pairs exact": round(r, 3), "seconds": round(time.time() - t0)}), flush=True)
    model.eval()
    acc = heldout_accuracy(model, x, y, touched, tasks, ids, "val", args, device)
    best = sorted(ids, key=lambda t: -acc[t])
    args.out.mkdir(parents=True, exist_ok=True)
    res = {"val accuracy by task": {str(t): round(acc[t], 3) for t in best}, "best": best[: args.n_tasks],
           "mean of the best": round(float(np.mean([acc[t] for t in best[: args.n_tasks]])), 3)}
    (args.out / "select.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "val accuracy by task"}), flush=True)


def cmd_run(args):
    import torch
    torch.manual_seed(args.seed); rng = np.random.default_rng(args.seed); device = torch.device("cuda")
    x, y, touched, tasks = load_tasks(args.rearc)
    ids = json.load(open(args.tasks_from))["best"][: args.n_tasks]
    order = np.random.default_rng(args.order_seed).permutation(ids).tolist()
    phases = [order[i * len(order) // args.phases:(i + 1) * len(order) // args.phases] for i in range(args.phases)]
    model = make_model(args, device)
    total = args.phase_steps * args.phases
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 500) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total))))
    use = np.ones(args.kt)
    args.out.mkdir(parents=True, exist_ok=True)
    log = open(args.out / "phases.jsonl", "w")
    t0 = time.time()
    memory = {}
    if args.recipe == "joint":
        r = train_steps(model, opt, sched, x, y, touched, tasks, order, {}, args, device, total, 0, use, rng, "finetune")
        model.eval()
        acc = heldout_accuracy(model, x, y, touched, tasks, order, "test", args, device)
        rec = {"phase": "joint", "train pairs exact": round(r, 3), "test by task": {str(t): round(acc[t], 3) for t in order},
               "test mean": round(float(np.mean(list(acc.values()))), 3), "seconds": round(time.time() - t0)}
        log.write(json.dumps(rec) + "\n"); print(json.dumps(rec), flush=True)
    else:
        seen = []
        em_family = args.recipe in ("ours", "ours_nokeep")
        retries_used, rejected = 0, 0

        def run_phase(p_, ph_, steps_, rng_):
            # every phase is its own training run: a fresh optimiser and a warm-up and cosine schedule over the phase
            model.train()
            opt_ = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
            sched_ = torch.optim.lr_scheduler.LambdaLR(opt_, lambda s_: min(1.0, (s_ + 1) / 200) * 0.5 * (1 + math.cos(math.pi * min(1.0, s_ / steps_))))
            r_ = train_steps(model, opt_, sched_, x, y, touched, tasks, ph_, memory, args, device, steps_, p_ * args.phase_steps, use, rng_, args.recipe)
            model.eval()
            return r_

        for p, ph in enumerate(phases):
            before = copy.deepcopy(model.state_dict()) if em_family else None
            use_before = use.copy()
            r = run_phase(p, ph, args.phase_steps, rng)
            seen_now = seen + ph
            gate, kept = None, True
            if em_family and p > 0 and not args.no_gate:
                # two-way gate on validation pairs of every seen task, old and new. A phase passes when the mean over all of them does not
                # fall by more than --gate-tol, or when the old tasks lose at most 3 points while the new ones gain at least 15. A phase that
                # fails is slept once more from the weights before it (1.5 times the steps, another random stream); of two failed attempts
                # the better is taken only if it beats the weights before. A rejected phase leaves the weights as they were and stores
                # no memory.
                def val_means():
                    v = heldout_accuracy(model, x, y, touched, tasks, seen_now, "val", args, device, n_ep=12)
                    return (float(np.mean([v[t] for t in seen_now])), float(np.mean([v[t] for t in seen])), float(np.mean([v[t] for t in ph])))

                def passes(a_, b_):
                    return a_[0] >= b_[0] - args.gate_tol or (a_[1] >= b_[1] - 0.03 and a_[2] >= b_[2] + 0.15)

                after = val_means(); after_state = copy.deepcopy(model.state_dict()); use_after = use.copy()
                model.load_state_dict(before); b4 = val_means()
                attempts = [{"all": round(after[0], 3), "old": round(after[1], 3), "new": round(after[2], 3), "passes": bool(passes(after, b4))}]
                chosen = ("first", after_state, use_after) if passes(after, b4) else None
                if chosen is None and args.gate_retries > 0:
                    retries_used += 1
                    use[:] = use_before
                    torch.manual_seed(args.seed * 1000 + 17 + p)
                    run_phase(p, ph, int(1.5 * args.phase_steps), np.random.default_rng(args.seed * 1000 + 17 + p))
                    again = val_means(); again_state = copy.deepcopy(model.state_dict()); use_again = use.copy()
                    attempts.append({"all": round(again[0], 3), "old": round(again[1], 3), "new": round(again[2], 3), "passes": bool(passes(again, b4))})
                    if passes(again, b4):
                        chosen = ("retry", again_state, use_again)
                    else:
                        best = ("first, best of two failed", after_state, use_after, after[0]) if after[0] >= again[0] else ("retry, best of two failed", again_state, use_again, again[0])
                        if best[3] > b4[0]:
                            chosen = best[:3]
                if chosen is None:
                    model.load_state_dict(before); use[:] = use_before; kept = False; rejected += 1
                else:
                    model.load_state_dict(chosen[1]); use[:] = chosen[2]
                gate = {"before": {"all": round(b4[0], 3), "old": round(b4[1], 3), "new": round(b4[2], 3)}, "attempts": attempts, "kept": kept,
                        "chosen": chosen[0] if chosen else None}
            if args.recipe in ("ours", "ours_nokeep", "derpp", "derpp_keep") and kept:   # a rejected phase stores nothing: its tasks were not learned
                for t in ph:
                    memory[t] = store_memory(model, x, y, touched, tasks[t]["train"], args, device)
            seen = seen_now
            acc = heldout_accuracy(model, x, y, touched, tasks, seen, "test", args, device)
            rec = {"phase": p + 1, "tasks": ph, "train pairs exact": round(r, 3) if r is not None else None, "gate": gate,
                   "test seen mean": round(float(np.mean(list(acc.values()))), 3),
                   "test old mean": round(float(np.mean([acc[t] for t in seen if t not in ph])), 3) if p > 0 else None,
                   "test new mean": round(float(np.mean([acc[t] for t in ph])), 3), "seconds": round(time.time() - t0)}
            log.write(json.dumps(rec) + "\n"); log.flush(); print(json.dumps(rec), flush=True)
        acc_obs = heldout_accuracy(model, x, y, touched, tasks, seen, "test", args, device, mask_mode="observed")
        rec = {"final": True, "test by task": {str(t): round(acc[t], 3) for t in seen}, "test mean": round(float(np.mean(list(acc.values()))), 3),
               "test mean with the observed mask": round(float(np.mean(list(acc_obs.values()))), 3),
               "test by phase": [round(float(np.mean([acc[t] for t in ph])), 3) for ph in phases],
               "gate retries used": retries_used, "phases rejected": rejected}
        log.write(json.dumps(rec) + "\n"); print(json.dumps(rec), flush=True)
    torch.save({"state": model.state_dict(), "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}}, args.out / "model.pt")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("select", "run"):
        q = sub.add_parser(name)
        q.add_argument("--rearc", type=Path, default=Path("data/arc/rearc_train_16.npz"))
        q.add_argument("--kt", type=int, default=32)
        q.add_argument("--d", type=int, default=256)
        q.add_argument("--zdim", type=int, default=32)
        q.add_argument("--layers-read", type=int, default=4)
        q.add_argument("--layers-sel", type=int, default=4)
        q.add_argument("--layers-exe", type=int, default=6)
        q.add_argument("--exe-loops", type=int, default=3)
        q.add_argument("--sel-loops", type=int, default=1)
        q.add_argument("--colour-in", choices=["none", "arg", "hist"], default="arg")
        q.add_argument("--perm", type=int, default=1, help="1: colour permutation of training episodes")
        q.add_argument("--exe-coords", type=int, default=0, help="1: the executor gets row, column and coordinate positions")
        q.add_argument("--batch", type=int, default=16)
        q.add_argument("--lr", type=float, default=3e-4)
        q.add_argument("--m-size", type=float, default=0.4)
        q.add_argument("--pos-weight", type=float, default=8.0)
        q.add_argument("--price", type=float, default=1.0)
        q.add_argument("--price-until", type=int, default=3000)
        q.add_argument("--hard-from", type=int, default=1500)
        q.add_argument("--n-tasks", type=int, default=16)
        q.add_argument("--seed", type=int, default=0)
        q.add_argument("--out", type=Path, required=True)
    q = sub.choices["select"]
    q.add_argument("--steps", type=int, default=8000)
    q = sub.choices["run"]
    q.add_argument("--tasks-from", type=Path, required=True)
    q.add_argument("--recipe", choices=["joint", "finetune", "derpp", "derpp_keep", "ours", "ours_nokeep"], required=True)
    q.add_argument("--mem-aug", type=int, default=0, help="1: memory episodes of the hard-EM recipes get a random symmetry (DER++ cannot: stored codes and logits belong to one orientation)")
    q.add_argument("--der-sel-mem", type=int, default=1, help="1: DER++ recipes train the reader and selector on memory pairs with the observed target and size cost, as the hard-EM recipes do; 0: the first version, the selector never sees memory")
    q.add_argument("--gate-tol", type=float, default=0.02)
    q.add_argument("--gate-retries", type=int, default=1)
    q.add_argument("--phases", type=int, default=4)
    q.add_argument("--phase-steps", type=int, default=2000)
    q.add_argument("--order-seed", type=int, default=0)
    q.add_argument("--memory", type=int, default=30, help="training pairs kept per finished task")
    q.add_argument("--replay-share", type=float, default=0.5, help="ours: share of each batch drawn from memory episodes of old tasks")
    q.add_argument("--keep", type=float, default=1.0, help="weight of pulling the selector to its stored masks (mask keeping)")
    q.add_argument("--no-gate", action="store_true", help="ours without the two-way gate: every phase is kept")
    q.add_argument("--der-alpha", type=float, default=0.5)
    q.add_argument("--der-beta", type=float, default=1.0)
    args = p.parse_args()
    {"select": cmd_select, "run": cmd_run}[args.cmd](args)


if __name__ == "__main__":
    main()
