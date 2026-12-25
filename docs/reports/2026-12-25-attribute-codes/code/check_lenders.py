"""What arm D's search would find on a trained model, known rules only: which rule for a lender picks one that shares the value?

    python code/check_lenders.py runs/early_B
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

import parts
from model import Learner
from train import Pairs

run, device = Path(sys.argv[1]), torch.device("cuda")
torch.cuda.set_per_process_memory_fraction(0.05); torch.manual_seed(0)
saved = torch.load(run / "model.pt", map_location=device, weights_only=False)
rules = [tuple(r) for r in saved["rules"]]
model = Learner(saved["args"]["arm"], len(rules), saved["args"]["reader"]).to(device); model.load_state_dict(saved["model"]); model.eval()
data, names, n, pairs = Pairs(parts.DATA / f"{saved['args']['split']}_s{saved['args']['seed']}", "fresh", device), [parts.WHAT_PARTS[b] for _, b in rules], len(rules), 8
k = torch.arange(pairs, device=device).expand(n, -1)
named = torch.tensor([v is not None for _, v in names], device=device)
for name, other, part in (("attribute", "act", 1), ("act", "attribute", 0)):
    book, beside = getattr(model, name), getattr(model, other)
    tried = book.used()
    rule, entry, pair = (t.flatten() for t in torch.meshgrid(torch.arange(n, device=device), tried, torch.arange(pairs, device=device), indexing="ij"))
    loss, right = [], []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for r, e, p in zip(rule.split(4096), entry.split(4096), pair.split(4096)):
            halves = {name: book.book[e], other: beside.book[beside.entry[r]]}
            a, b = model.act_loss(*data.take(r, k[r, p]), torch.cat([halves["act"], halves["attribute"]], 1))
            loss.append(a); right.append(b)
    loss, right = torch.cat(loss).view(n, len(tried), pairs).mean(2), torch.cat(right).view(n, len(tried), pairs).float().mean(2)
    typical = right.mean(1)
    held = torch.zeros(book.most, beside.most, dtype=torch.bool, device=device); held[book.entry, beside.entry] = True
    abroad = (held[tried].sum(1)[None] - held[tried][:, beside.entry].T.long()) > 0
    base = abroad & (tried[None] != book.entry[:, None])
    print(f"{run.name}, {name}: {len(tried)} entries tried; rules for which a typical entry is right on at least half: {float((typical >= 0.5).float().mean()):.0%}, on under a quarter: {float((typical < 0.25).float().mean()):.0%}")
    for label, allowed in (("the best one", base), ("right on half", base & (right >= 0.5)), ("right on half, a typical one on under a quarter", base & (right >= 0.5) & (typical[:, None] < 0.25)),
                           ("right on 7 of 8, a typical one on under a quarter", base & (right >= 0.875) & (typical[:, None] < 0.25))):
        has = allowed.any(1) & named
        found = tried[torch.where(allowed, loss, torch.full_like(loss, float("inf"))).argmin(1)].tolist()
        own, theirs = book.entry.tolist(), beside.entry.tolist()
        same = [np.mean([names[j][part] == names[i][part] for j in range(n) if own[j] == found[i] and theirs[j] != theirs[i]]) for i in torch.nonzero(has).flatten().tolist()]
        print(f"  {label}: {int(has.sum())} rules get a lender, it has the same {'value' if part else 'act'} in {100 * float(np.mean(same)) if same else float('nan'):.0f}%")
