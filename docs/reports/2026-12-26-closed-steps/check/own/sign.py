"""A sign that needs no knowledge of the rules: what the first step does over all known tasks.   python -B sign.py <world folder> <weights.pt> ..."""
import json, sys, os, numpy as np, torch
from ownnet import Net, parts
torch.set_num_threads(8); WD = sys.argv[1]; w = dict(np.load(f"{WD}/data/world.npz")); R = json.load(open(f"{WD}/data/rules.json"))["rules"]; T = lambda a: torch.from_numpy(np.asarray(a).astype(np.int64))
x, y = T(w["new_x"]).flatten(2), T(w["new_y"]).flatten(2); held = np.array([R[i]["held"] for i in w["new_rule"]]); x, y = x[~held], y[~held]; pair = np.array([R[i]["which"] >= 0 for i in w["new_rule"]])[~held]; x, y, pair = x[::2], y[::2], pair[::2]
for p in sys.argv[2:]:
    N = Net(p); c = parts(lambda s: N.read(x[s, :3], y[s, :3]), len(x)); g = x[:, 3]; r = parts(lambda s: torch.stack(N.step(g[s], torch.zeros_like(g[s], dtype=torch.bool), c[s, 0], 0), 1).long(), len(g)); thing = (g > 0) & (g < 10); m = r[:, 1].bool()
    idle = ((r[:, 0] == g).all(1) & ~m.any(1)).numpy(); q = parts(lambda s: N.carry(torch.stack([c[torch.from_numpy(top.repeat(len(c)))[s], 0], c[s, 1]], 1), g[s]), len(g)) if False else None
    n1, n2 = (np.unique(c[:, j].numpy(), return_counts=True)[1] for j in (0, 1)); two = lambda n: int((n >= 0.002 * len(c)).sum())
    print(f"{os.path.basename(p):12s} first step does nothing: {100 * idle.mean():5.1f} % of all known tasks (rules of parts {100 * idle[pair].mean():5.1f}, private {100 * idle[~pair].mean():5.1f}); codes in use {len(n1)} + {len(n2)}; share of the commonest first code {100 * n1.max() / len(c):.0f}, second {100 * n2.max() / len(c):.0f}", flush=True)
