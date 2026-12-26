"""Which code stands for what: python -B codes.py <run>"""
import sys, torch, numpy as np, measure
from diag import open_run
torch.set_num_threads(8); M, a = open_run(sys.argv[1], "cpu"); D = measure.load("cpu"); R = D["R"]
c = measure.by(lambda s: M.read(D["x"][s, :3], D["y"][s, :3]), len(D["x"])).numpy(); w, d, h = D["which"].numpy(), D["do"].numpy(), D["held"].numpy()
for p in range(c.shape[1]):
    print("place", p)
    for v, n in sorted(zip(*np.unique(c[~h, p], return_counts=True)), key=lambda t: -t[1])[:22]:
        t = ~h & (c[:, p] == v); f = lambda z, N: ", ".join(f"{N[i] if i >= 0 else 'private'} {k}" for i, k in sorted(zip(*np.unique(z[t], return_counts=True)), key=lambda q: -q[1])[:5])
        print(f"  {v:4d} {n:4d} | {f(w, R['which'])} | {f(d, R['do'])}")
