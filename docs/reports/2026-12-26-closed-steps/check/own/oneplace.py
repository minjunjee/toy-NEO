"""The exchange at one place, with and without squares that contain "every thing", all four asked grids, squares as counted by MARKS.md.   python -B oneplace.py <squares.npz> <every-thing number or -1> <weights.pt> <tag> ..."""
import sys, numpy as np, torch
from ownnet import Net, parts
torch.set_num_threads(8); q = dict(np.load(sys.argv[1])); every = int(sys.argv[2]); T = lambda a: torch.from_numpy(np.asarray(a).astype(np.int64)); X, Y = T(q["x"]), T(q["y"]); cells = X.shape[-1]
for path, tag in zip(sys.argv[3::2], sys.argv[4::2]):
    N = Net(path); z = np.load(f"marks/{tag}_squares.npz"); P = T(z["codes"]); real = (q["rule"][:, 0] != every) & (q["rule"][:, 1] != every); line = []
    for part, d2, want in (("which", 3, 2), ("do", 3, 1)):
        k = np.nonzero(z[f"{part}_k0"])[0]; best = []
        for j in range(P.shape[-1]):
            p = P[k, 0, 0].clone(); p[:, j] = P[k, 1, d2, j]; ok = parts(lambda s: (N.carry(p[s], X[k[s], 0, 3]) == Y[k[s], 0, 3, want]).all(-1), len(k)).numpy(); best.append((ok.mean(), ok[real[k]].mean(), int(real[k].sum()), len(k)))
        b = max(best); line.append(f"{part}: place {best.index(b) + 1}, all {100 * b[0]:.1f} ({b[3]}), real choices only {100 * b[1]:.1f} ({b[2]})")
    print(tag, "|", " | ".join(line), flush=True)
