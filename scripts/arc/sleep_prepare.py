#!/usr/bin/env python3
"""Between a wake block and its sleep, in the complete method on ARC (scripts/arc/wake_block.py): the memory, the new codes,
the dreams and the config of the sleep.

1. Memory. The demonstration pairs of every task met so far (this block's wake files and the memory before it) as one train
   file: what the sleep consolidates.
2. New codes. The codes fitted while awake for the tasks the fast memory explained (stage "new") are appended to the codebook,
   except those closer than `--near` times the codebook's median nearest-neighbour distance to a code already there. The
   grown model is saved as a checkpoint; nothing else in it changes.
3. Dreams, made by the grown model from grids it has seen and nothing else:
   a. programs: one to `--dream-steps` known codes, drawn in proportion to their use, are run from the inputs of one seen task
      (grids are decoded and re-encoded between steps). The inputs and the results are a new task whose program is known by
      construction. Kept when every result is a full rectangle and at least half of them differ from their input.
   b. its own augmentation: a known code that undoes itself (run twice it returns the grid, on at least `--involution` of a
      sample of seen grids, and changes it) is run on the inputs and on the outputs of a task in the memory. When running it
      again returns every one of those grids, the changed pairs are a new task: the old task seen through an operation the
      model already knows. No hand-written transformation is used.
4. The config of the sleep for scripts/train.py: the grown checkpoint trained on the old world's train files (half), the
   memory and the dreams, codes closed in the codebook, no code revived.

    python scripts/arc/sleep_prepare.py --checkpoint runs/x/ckpt/step-018000.pt --wake runs/s/wake0_p*.json --out-dir runs/s/sleep0 \
        --config-out runs/s/configs/s_sleep0.yaml
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts" / "arc"))
from core.registry import MODELS, build, import_all  # noqa: E402
from data.arc_tasks import PAD  # noqa: E402
from evals.arc import autocast, crop  # noqa: E402


def top_left(canvas: np.ndarray) -> tuple[np.ndarray, tuple[int, int]] | None:
    """A decoded canvas as a train file holds it: the grid in the top left corner, and its shape. None when it is no rectangle."""
    g = crop(canvas)
    if g is None:
        return None
    out = np.full_like(canvas, PAD)
    out[: g.shape[0], : g.shape[1]] = g
    return out, g.shape


@torch.no_grad()
def run_codes(model, grids: torch.Tensor, codes: torch.Tensor) -> torch.Tensor:
    """Grids (n,S,S) through a program of codebook codes (L,D), decoded and re-encoded between steps; each grid is its own context."""
    current = grids
    with autocast(grids.device):
        for code in codes:
            state = model.step(model.encoder(current), code[None].expand(len(current), -1), grids)
            current = model.decoder(state).argmax(dim=-1)
    return current


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--wake", type=Path, nargs="+", required=True)
    parser.add_argument("--memory-in", type=Path)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--config-out", type=Path, required=True)
    parser.add_argument("--near", type=float, default=0.5)
    parser.add_argument("--dreams", type=int, default=600, help="dreamed programs to try")
    parser.add_argument("--dream-steps", type=int, default=3)
    parser.add_argument("--dream-pairs", type=int, default=6)
    parser.add_argument("--involution", type=float, default=0.75)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--shares", type=float, nargs=3, default=[0.5, 0.3, 0.2], help="old world, memory, dreams")
    parser.add_argument("--no-dreams", action="store_true")
    parser.add_argument("--color-perms", type=int, help="colour permutations of the sleep's data (the base config's when not given)")
    parser.add_argument("--shift", action="store_true", help="move every pair to a random place on the canvas in the sleep's data")
    parser.add_argument("--em-candidates", type=int, default=0, help="hard EM models: codes tried per episode in the sleep; 0 keeps the model's own setting")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    device = torch.device("cuda")

    # 1. memory
    parts = [np.load(p.with_suffix(".memory.npz")) for p in args.wake]
    before = np.load(args.memory_in) if args.memory_in else None
    inputs, outputs, shapes, task, names = ([] if before is None else [before[k]] for k in ("inputs", "outputs", "shapes", "task", "names"))
    count = 0 if before is None else len(before["names"])
    for part in parts:
        inputs.append(part["inputs"]); outputs.append(part["outputs"]); shapes.append(part["shapes"]); task.append(part["task"] + count); names.append(part["names"])
        count += len(part["names"])
    memory = {"inputs": np.concatenate(inputs), "outputs": np.concatenate(outputs), "shapes": np.concatenate(shapes), "task": np.concatenate(task), "names": np.concatenate(names)}
    np.savez_compressed(args.out_dir / "memory.npz", **memory)

    # 2. new codes into the codebook
    import_all()
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = copy.deepcopy(saved["config"])
    state = saved["model"]
    book = state["book.weight"].float()
    rows = [r for p in args.wake for r in json.loads(p.read_text())["per_task"]]
    new = [torch.tensor(c) for r in rows if r.get("stage") == "new" for c in r["new_codes"]]
    spacing = torch.cdist(book, book).fill_diagonal_(float("inf")).min(dim=1).values.median()
    added = []
    for code in new:
        have = torch.cat([book, torch.stack(added)]) if added else book
        if torch.cdist(code[None], have).min() >= args.near * spacing:
            added.append(code)
    if added:
        extra = torch.stack(added).to(state["book.weight"].dtype)
        state["book.weight"] = torch.cat([state["book.weight"], extra])
        state["usage"] = torch.cat([state["usage"], torch.full((len(added),), float(state["usage"].mean()))])
        if "bonus" in state:
            state["bonus"] = torch.cat([state["bonus"], torch.zeros(len(added), dtype=state["bonus"].dtype)])
        config["model"]["codebook"] = int(len(state["book.weight"]))
    grown = {**saved, "config": config, "model": state}
    torch.save(grown, args.out_dir / "grown.pt")
    model = build(MODELS, config["model"])
    model.load_state_dict(state)
    model = model.to(device).eval()
    size = memory["inputs"].shape[-1]

    # 3. dreams
    dream = {"inputs": [], "outputs": [], "shapes": [], "task": []}
    report = {"memory_tasks": int(count), "new_codes_fitted": len(new), "new_codes_added": len(added), "codebook": int(len(state["book.weight"]))}

    def keep(xs: np.ndarray, ys: list) -> None:
        index = len(set(dream["task"])) if dream["task"] else 0
        for x, (y, shape_y) in zip(xs, ys):
            m = x != PAD
            dream["inputs"].append(x); dream["outputs"].append(y)
            dream["shapes"].append([int(m.any(1).sum()), int(m.any(0).sum()), *shape_y]); dream["task"].append(index)

    if not args.no_dreams:
        old = np.load(REPO / config["data"]["train"][0] if isinstance(config["data"]["train"], list) else REPO / config["data"]["train"])
        sources = [(memory["inputs"], memory["task"]), (old["inputs"], old["task"])]
        usage = model.usage.float().cpu().numpy()
        usage = usage / usage.sum()
        codes = model.book.weight.float()
        t = lambda a: torch.from_numpy(np.ascontiguousarray(a)).long().to(device)  # noqa: E731
        made = 0
        for _ in range(args.dreams):
            grids, tasks = sources[int(rng.integers(2))]
            members = np.flatnonzero(tasks == rng.choice(tasks))
            xs = grids[rng.choice(members, size=min(args.dream_pairs, len(members)), replace=False)]
            if len(xs) < 2:
                continue
            program = rng.choice(len(usage), size=int(rng.integers(1, args.dream_steps + 1)), p=usage)
            ys = run_codes(model, t(xs), codes[torch.from_numpy(program).to(device)]).cpu().numpy().astype(np.uint8)
            placed = [top_left(y) for y in ys]
            if any(p is None for p in placed) or np.mean([(p[0] != x).any() for p, x in zip(placed, xs)]) < 0.5:
                continue
            keep(xs, placed)
            made += 1
        report["dreamed_programs"] = made
        # its own augmentation: codes that undo themselves, run on the memory's tasks
        sample = t(np.concatenate([memory["inputs"], memory["outputs"]])[rng.choice(2 * len(memory["inputs"]), size=min(48, 2 * len(memory["inputs"])), replace=False)])
        involutions = []
        for index in range(len(codes)):
            once = run_codes(model, sample, codes[index][None])
            twice = run_codes(model, once, codes[index][None])
            good = ((twice == sample).flatten(1).all(dim=1) & (once != sample).flatten(1).any(dim=1)).float().mean()
            if float(good) >= args.involution:
                involutions.append(index)
        report["codes_that_undo_themselves"] = involutions
        changed = 0
        for index in involutions:
            for k in rng.permutation(count)[:60]:
                members = np.flatnonzero(memory["task"] == k)
                both = t(np.concatenate([memory["inputs"][members], memory["outputs"][members]]))
                once = run_codes(model, both, codes[index][None])
                if not bool((run_codes(model, once, codes[index][None]) == both).flatten(1).all(dim=1).all()):
                    continue
                once = once.cpu().numpy().astype(np.uint8)
                xs, ys = [top_left(g) for g in once[: len(members)]], [top_left(g) for g in once[len(members):]]
                if any(p is None for p in xs + ys):
                    continue
                keep(np.stack([p[0] for p in xs]), ys)
                changed += 1
        report["tasks_changed_by_a_known_code"] = changed
    have_dreams = bool(dream["task"])
    if have_dreams:
        np.savez_compressed(args.out_dir / "dreams.npz", inputs=np.stack(dream["inputs"]), outputs=np.stack(dream["outputs"]),
                            shapes=np.asarray(dream["shapes"], dtype=np.int64), task=np.asarray(dream["task"], dtype=np.int64))

    # 4. the sleep's config
    train_files = config["data"]["train"] if isinstance(config["data"]["train"], list) else [config["data"]["train"]]
    old_share, memory_share, dream_share = args.shares
    if not have_dreams:
        memory_share, dream_share = memory_share + dream_share, 0.0
    files = [*train_files, str(args.out_dir / "memory.npz")] + ([str(args.out_dir / "dreams.npz")] if have_dreams else [])
    config["data"]["train"] = files
    config["data"]["shares"] = [old_share / len(train_files)] * len(train_files) + [memory_share] + ([dream_share] if have_dreams else [])
    config["data"]["named"] = [False] * len(files)
    if args.color_perms:
        config["data"]["color_perms"] = args.color_perms
        config["model"]["variants"] = config["data"].get("symmetries", 8) * args.color_perms
    if args.shift:
        config["data"]["shift"] = True
    config["model"].update({"anneal": [0, 1], "price_until": 0, "revive_every": 0})
    if config["model"]["type"] == "neo_arc_em":
        # a hard EM model sleeps by hard EM: the memory's tasks are episodes of one operation, so every view of a task gets the
        # code that reproduces it best (a known one, a code the wake added, or one nothing uses); no price, dreams from the start
        index = len(train_files)
        config["model"].update({"one_step_sources": [*config["model"].get("one_step_sources", []), index], "em_price": 0.0, "dream_from": 0})
        if args.em_candidates:              # as the faster runs: half the programmer's preferred codes, half random, a quarter kept for the second pair
            config["model"].update({"candidates": args.em_candidates, "e_screen": max(1, args.em_candidates // 4)})
    config["method"].update({"lr": args.lr, "total_steps": args.steps, "warmup_ratio": 0.05})
    config["evals"] = []
    config["train"].update({"steps": args.steps, "ckpt_every": args.steps, "init_from": str(args.out_dir / "grown.pt"), "wandb_mode": "disabled"})
    args.config_out.parent.mkdir(parents=True, exist_ok=True)
    args.config_out.write_text(yaml.safe_dump(config, sort_keys=False, width=1000))
    (args.out_dir / "prepare.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report))


if __name__ == "__main__":
    main()
