#!/usr/bin/env python3
"""The model as its own teacher: many inputs of a task, outputs made by the model from a few true examples.

For every task in [--lo, --hi) of a re-ARC train file, the first `--demos` examples are the true demonstrations. With the run's
weights frozen, a code is read from them and moved by `--fit-steps` steps of Adam on them (plain view); the task's other inputs
are then executed under that code and the predicted grids become their outputs. Written: a train file (inputs, outputs, shapes,
task, names) with the true demonstrations and the pseudo-labelled examples, numbered as in the source. A pseudo example is kept
only when its prediction is a well-formed grid; with `--verified` only for tasks whose fitted code reproduces their demonstrations. Reported: how many pseudo outputs equal the true ones, overall and for the tasks
whose fitted code reproduces all their demonstrations.

    python scripts/arc/pseudo_labels.py --run runs/arc16_ntasks100_s0 --lo 100 --hi 150 --out data/arc/rearc16_t100to150_pseudo.npz
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts" / "arc"))

from evals.arc import crop, fit_codes, predict, read_codes  # noqa: E402
from evaluate import load_run  # noqa: E402

PAD = 10


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--train", type=Path, default=REPO / "data" / "arc" / "rearc_train_16.npz")
    parser.add_argument("--lo", type=int, required=True)
    parser.add_argument("--hi", type=int, required=True)
    parser.add_argument("--demos", type=int, default=4)
    parser.add_argument("--fit-steps", type=int, default=100)
    parser.add_argument("--verified", action="store_true", help="pseudo examples only for tasks whose fitted code reproduces all their demonstrations")
    parser.add_argument("--leave-one-out", action="store_true", help="with --verified: the code is fitted on all demonstrations but one, and the task passes only if it "
                        "reproduces the one left out, for every choice of it")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    device = torch.device("cuda")
    model, _, _ = load_run(args.run, device)
    for p in model.parameters():
        p.requires_grad_(False)
    f = np.load(args.train)
    inputs, outputs, shapes, task = f["inputs"], f["outputs"], f["shapes"], f["task"]
    keep_in, keep_out, keep_shape, keep_task = [], [], [], []
    right = total = 0
    right_ok = total_ok = 0
    tensor = lambda a: torch.from_numpy(np.ascontiguousarray(a)).long().to(device)  # noqa: E731
    for t in range(args.lo, args.hi):
        rows = np.flatnonzero(task == t)
        demo, rest = rows[: args.demos], rows[args.demos:]
        dx, dy = tensor(inputs[demo]), tensor(outputs[demo])
        code = read_codes(model, dx, dy, 64).mean(dim=0, keepdim=True)
        code = fit_codes(model, dx, dy, torch.zeros(len(demo), dtype=torch.long, device=device), code, args.fit_steps, 0.05, 64)
        ok = bool((predict(model, dx, code.expand(len(demo), -1), 64) == dy).flatten(1).all(dim=1).all())
        if args.leave_one_out and ok:
            for held in range(len(demo)):
                rest_idx = [i for i in range(len(demo)) if i != held]
                c = read_codes(model, dx[rest_idx], dy[rest_idx], 64).mean(dim=0, keepdim=True)
                c = fit_codes(model, dx[rest_idx], dy[rest_idx], torch.zeros(len(rest_idx), dtype=torch.long, device=device), c, args.fit_steps, 0.05, 64)
                if not bool((predict(model, dx[held: held + 1], c, 64) == dy[held: held + 1]).all()):
                    ok = False
                    break
        guess = predict(model, tensor(inputs[rest]), code.expand(len(rest), -1), 256).cpu().numpy().astype(np.uint8)
        for i in demo:
            keep_in.append(inputs[i]); keep_out.append(outputs[i]); keep_shape.append(shapes[i]); keep_task.append(t)
        for j, i in enumerate(rest):
            if args.verified and not ok:
                break
            g = crop(guess[j])
            if g is None or g.shape[0] > guess.shape[-1]:
                continue
            canvas = np.full_like(outputs[i], PAD)
            canvas[: g.shape[0], : g.shape[1]] = g
            same = bool((canvas == outputs[i]).all())
            right += same; total += 1
            if ok:
                right_ok += same; total_ok += 1
            keep_in.append(inputs[i]); keep_out.append(canvas); keep_shape.append((shapes[i][0], shapes[i][1], g.shape[0], g.shape[1])); keep_task.append(t)
    np.savez_compressed(args.out, inputs=np.stack(keep_in), outputs=np.stack(keep_out), shapes=np.asarray(keep_shape, dtype=np.uint8),
                        task=np.asarray(keep_task, dtype=np.int32), names=f["names"])
    print(f"{args.out}: {len(keep_in)} examples; pseudo outputs right {right}/{total} = {right / max(total, 1):.3f}; "
          f"for tasks whose code reproduces its demos {right_ok}/{total_ok} = {right_ok / max(total_ok, 1):.3f}")


if __name__ == "__main__":
    main()
