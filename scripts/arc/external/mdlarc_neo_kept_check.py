#!/usr/bin/env python3
"""Does MDLARC_NEO_BOOK_KEPT=1 keep the codebook, and does its patch change nothing without it? A few seconds on the CPU; mdlarc_neo_known_run.sh asks it before it starts.

    <venv>/bin/python -I mdlarc_neo_kept_check.py <mdlARC_neo_kept> <mdlARC_neo_program>

The program part of both copies goes through the same 300 updates of a made-up task: forward, backward, the running means, and every 100 updates the move of codes that are hardly used. Half of the
codes are never needed by these updates, as in a stage that learns other tasks. Checked: without the switch both copies end in the same numbers to the last bit, and codes are moved; with it the
codes, the matrix that hands them over, the blank and the means stay to the last bit, no code is moved, and the programmer's own matrix still learns. In copies that know
MDLARC_NEO_PROGRAM_READ=all the same once more for programs whose codes are read all at once, each through a matrix of its own place."""
import importlib.util
import inspect
import os
import sys
from pathlib import Path

import torch

HELD = ("codes", "write", "blank", "centre")


def program(copy: str, kept: bool, at_once: int):
    os.environ["MDLARC_NEO_BOOK_KEPT"] = "1" if kept else "0"
    where = importlib.util.spec_from_file_location("neo_program_checked", Path(copy) / "src/neo_program.py")
    module = importlib.util.module_from_spec(where)
    where.loader.exec_module(module)
    torch.manual_seed(0)
    if at_once and "at_once" not in inspect.signature(module.Program).parameters:
        return None
    return module.Program(24, 6, 64, 8, **({"at_once": at_once} if at_once else {}))


def updates(p, many: int = 300):
    """-> (state before, state after, codes moved)"""
    before = {k: v.clone() for k, v in p.state_dict().items()}
    how = torch.optim.AdamW([v for v in p.parameters() if v.requires_grad], 1e-3)
    draw, moved = torch.Generator().manual_seed(1), 0
    task = torch.randn(4, 24, generator=draw)                                    # four pairs again and again: few codes are needed
    for n in range(1, many + 1):
        read, loss, chosen, raw = p(task + 0.05 * torch.randn(4, 24, generator=draw))
        how.zero_grad()
        (loss + read.square().mean() + (read - 1).square().mean()).backward()
        how.step()
        p.count(raw, chosen)
        if n % 100 == 0:
            torch.manual_seed(n)
            moved += p.restart(raw)
    return before, {k: v.clone() for k, v in p.state_dict().items()}, moved


new, old = sys.argv[1], sys.argv[2]
for form, at_once in (("read one by one", 0), ("read all at once", 6)):
    if program(old, False, at_once) is None:
        continue
    _, a, moved_a = updates(program(new, False, at_once))
    _, b, moved_b = updates(program(old, False, at_once))
    if a.keys() != b.keys() or not all(torch.equal(a[k], b[k]) for k in a) or moved_a != moved_b or not moved_a:
        sys.exit(f"without the switch the patched copy does not do what the old one does ({form})")
    start, end, moved = updates(program(new, True, at_once))
    if moved or not all(torch.equal(start[k], end[k]) for k in HELD):
        sys.exit(f"with the switch the codebook moved ({form})")
    if torch.equal(start["read"], end["read"]):
        sys.exit(f"with the switch the programmer does not learn either ({form})")
    print(f"MDLARC_NEO_BOOK_KEPT keeps the codebook, codes {form}; without it {moved_a} codes were moved, the same as in the copy before the patch")
