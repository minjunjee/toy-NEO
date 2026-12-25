"""Counted on the CPU, no network: (1) how well the choice can be guessed from the picture alone, (2) in how many questions the picture with the chosen things painted in one colour still settles the answer."""
import torch, sys
from scenes import *
torch.set_num_threads(16)
for seed in (0, 1):
    d = torch.load(f"data/world{seed}.pt"); s, L = d["test"], d["looks"]; g = torch.Generator().manual_seed(77 + seed); RC, RA = int(torch.randint(C, (1,), generator=g)), int(torch.randint(A, (1,), generator=g)); tells = s["tells"]
    rows = []; r = torch.Generator().manual_seed(1)
    for c in range(C):
        for a in range(A):
            own, any_ = (tells[:, c, a] & (s["theme"] == c)).nonzero()[:, 0], tells[:, c, a].nonzero()[:, 0]
            if len(any_) == 0: continue
            n = 40; k = torch.where(torch.rand(n, generator=r) < .7, own[torch.randint(len(own), (n,), generator=r)], any_[torch.randint(len(any_), (n,), generator=r)]); rows.append(torch.stack((k, torch.full((n,), c), torch.full((n,), a)), 1))
    p, c, a = torch.cat(rows).unbind(1); col = s["colour"][p].long(); P = torch.cat((torch.ones(C, 1, dtype=torch.double), L), 1); like = P[:, col].prod(-1).t(); can = s["picks"][p] > 0        # chance of these colours under the look of each choice; only choices that exist here
    mix = (.7 * like + .3 * like.mean(1, keepdim=True)) * can; guess = mix.argmax(1); print(f"world {seed}: choice met in two pairings: {CHOICES[RC]}; action: {ACTIONS[RA]}. The choice guessed from the colours of the picture alone: {100 * (guess == c).double().mean():.1f}% (luck {100 / C:.1f}%)")
    x = grids(s["mask"][p], s["colour"][p]); sel = cells_of(s["mask"][p], s["picks"][p, c]); settled = torch.ones(len(p), dtype=torch.bool); y = torch.stack([act(k, x, sel) for k in range(A)], 1)[torch.arange(len(p)), a]
    for w in range(1, 8): x2 = torch.where(sel, torch.full_like(x, w), x); y2 = torch.stack([act(k, x2, sel) for k in range(A)], 1)[torch.arange(len(p)), a]; settled &= (y2 == y).all(1)
    print("   marked picture settles the answer, by action:", {ACTIONS[k]: int(100 * settled[a == k].double().mean()) for k in range(A)}, f"all {100 * settled.double().mean():.1f}%")
