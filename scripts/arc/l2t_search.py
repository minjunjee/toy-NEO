#!/usr/bin/env python3
"""Is the programmer or the code space the limit of a step model (models/neo_arc_l2t.py)? Weights frozen.

For every task the support (its demonstration pairs) is explained by a program of codebook entries found by beam search instead of
by the programmer: at every step every entry is applied (executor, the task's input as context) to the --beam best states, and the
states are ranked by the support loss of what they decode to. A program that reproduces every demonstration stops the search; the
program with the smallest support loss otherwise. The same program is applied to the test inputs. Compared with the programmer's
own program (scripts/arc/l2t_eval.py) on the same tasks: if search reproduces the support much more often, the programmer is the
limit; if not, the codes and executor are.

    python scripts/arc/l2t_search.py --run runs/arc16_l2t_book_s0 --file data/arc/rearc_heldout_16.npz --tasks 150 203
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts" / "arc"))
from evals.arc import autocast  # noqa: E402
from evaluate import load_run  # noqa: E402


@torch.no_grad()
def apply(model, state, code, context):
    """state (M,L,d), code (M,d) taken as it is (a codebook entry), contexts -> next state."""
    return model.executor(model.with_context(state, context), code.unsqueeze(1))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--file", type=Path, required=True)
    parser.add_argument("--tasks", type=int, nargs=2)
    parser.add_argument("--beam", type=int, default=8)
    parser.add_argument("--guided", type=int, default=0, help="programmer-guided: at every step the k codebook entries nearest to the "
                        "programmer's proposal (averaged over the support), every combination run to full length, judged on the support only")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    device = torch.device("cuda")
    model, config, step = load_run(args.run, device)
    book = model.book.weight
    K = len(book)
    f = np.load(args.file)
    t = lambda a: torch.from_numpy(np.ascontiguousarray(a)).long().to(device)  # noqa: E731
    lo, hi = args.tasks if args.tasks else (0, len(f["names"]))
    rows = []
    for k in range(lo, hi):
        d, q = np.flatnonzero(f["demo_task"] == k), np.flatnonzero(f["test_task"] == k)
        if len(d) == 0 or len(q) == 0:
            continue
        dx, dy, qx, qy = t(f["demo_inputs"][d]), t(f["demo_outputs"][d]), t(f["test_inputs"][q]), t(f["test_outputs"][q])
        m = len(d)
        if args.guided:
            with autocast(device):
                tgt = model.encoder(dy)
                progs = [((), model.encoder(dx))]
                found = None
                for length in range(1, model.max_steps + 1):
                    new_progs = []
                    for prog, state in progs:
                        prop = model.proposals(state, tgt, dx).mean(dim=0)
                        near = torch.cdist(prop[None].to(book.dtype), book).flatten().topk(args.guided, largest=False).indices.tolist()
                        x = state.repeat(len(near), 1, 1)
                        c = book[near].repeat_interleave(m, dim=0)
                        nxt = apply(model, x, c, dx.repeat(len(near), 1, 1))
                        exact = (model.decoder(nxt).argmax(dim=-1) == dy.repeat(len(near), 1, 1)).flatten(1).all(dim=1).view(len(near), m).all(dim=1)
                        nxt = nxt.view(len(near), m, *nxt.shape[1:])
                        for j, i in enumerate(near):
                            if found is None and bool(exact[j]):
                                found = prog + (i,)
                            new_progs.append((prog + (i,), nxt[j]))
                    if found is not None:
                        break
                    progs = new_progs
                prog = found if found is not None else ()
                state = model.encoder(qx)
                for i in prog:
                    state = apply(model, state, book[i].expand(len(qx), -1), qx)
                right = (model.decoder(state).argmax(dim=-1) == qy).flatten(1).all(dim=1).float().mean().item() if prog else 0.0
            rows.append({"task": k, "name": str(f["names"][k]), "support_reproduced": found is not None, "right": right, "program": list(prog)})
            continue
        with autocast(device):
            beams = [((), model.encoder(dx))]
            best, found = None, None
            for length in range(1, model.max_steps + 1):
                scored = []
                for prog, state in beams:
                    x = state.repeat(K, 1, 1)
                    c = book.repeat_interleave(m, dim=0)
                    nxt = apply(model, x, c, dx.repeat(K, 1, 1))
                    logits = model.decoder(nxt)
                    loss = F.cross_entropy(logits.float().flatten(1, 2).transpose(1, 2), dy.repeat(K, 1, 1).flatten(1), reduction="none").mean(dim=1).view(K, m).mean(dim=1)
                    exact = (logits.argmax(dim=-1) == dy.repeat(K, 1, 1)).flatten(1).all(dim=1).view(K, m).all(dim=1)
                    nxt = nxt.view(K, m, *nxt.shape[1:])
                    for i in torch.nonzero(exact).flatten().tolist():
                        if found is None:
                            found = prog + (i,)
                    for i in torch.topk(-loss, min(args.beam, K)).indices.tolist():
                        scored.append((float(loss[i]), prog + (i,), nxt[i]))
                scored.sort(key=lambda z: z[0])
                if best is None or scored[0][0] < best[0]:
                    best = (scored[0][0], scored[0][1])
                if found is not None:
                    break
                beams = [(p, s) for _, p, s in scored[: args.beam]]
            prog = found if found is not None else best[1]
            state = model.encoder(qx)
            for i in prog:
                state = apply(model, state, book[i].expand(len(qx), -1), qx)
            right = (model.decoder(state).argmax(dim=-1) == qy).flatten(1).all(dim=1).float().mean().item()
        rows.append({"task": k, "name": str(f["names"][k]), "support_reproduced": found is not None, "right": right, "program": list(prog)})
    out = {"run": args.run.name, "file": args.file.name, "tasks": len(rows), "beam": args.beam, "guided": args.guided, "codes": K,
           "support reproduced by search": float(np.mean([r["support_reproduced"] for r in rows])),
           "tests right": float(np.mean([r["right"] for r in rows])),
           "tests right where the support is reproduced": float(np.mean([r["right"] for r in rows if r["support_reproduced"]])) if any(r["support_reproduced"] for r in rows) else None,
           "per_task": rows}
    for key, v in out.items():
        if key != "per_task":
            print(f"{key}: {v}")
    if args.out:
        args.out.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
