"""One square where one seed of E gets the moved part right and others do not, drawn.   python -B example.py [number]"""
import json, sys, numpy as np, torch
from ownnet import Net
torch.set_num_threads(8); J = json.load(open("../same_world/data/rules.json")); W, D = J["which"], J["do"]; q = dict(np.load("mysquares.npz"))
runs = {"E s3 (theirs)": ("Ea_s3", "../../world/out/Ea_s3.pt"), "E s4 (mine)": ("E_s4", "../same_world/out/E_s4.pt"), "E s5 (mine)": ("E_s5", "../same_world/out/E_s5.pt")}
Z = {k: np.load(f"marks/{v[0]}_squares.npz") for k, v in runs.items()}; k = q["kind"] == 0
for z in Z.values(): k = k & z["which_k0"]
r = [z["which_right"][:, 0] for z in Z.values()]; k = k & r[0] & ~r[1] & ~r[2] & (q["rule"][:, 0] != 0) & (q["rule"][:, 1] != 0) & (np.array([(g != 10).sum() for g in q["x"][:, 0, 3]]) == 64)
idx = np.nonzero(k)[0]; print(len(idx), "such squares of 8x8"); i = idx[int(sys.argv[1]) if len(sys.argv) > 1 else 0]; a, b, c, d = q["rule"][i]
print(f"host shows: {W[a]}: {D[c]}   donor shows: {W[a]}: {D[d]} and {W[b]}: {D[d]}   wanted: {W[b]}: {D[c]}")
x = torch.from_numpy(q["x"][i, 0, 3].astype(int))[None]; cols = [("asked", q["x"][i, 0, 3]), ("wanted", q["y"][i, 0, 3, 2])]; ch = lambda v: "." if v == 0 else " " if v == 10 else str(v)
for n, (t, p) in runs.items():
    N = Net(p); C = Z[n]["codes"][i]; h, d1, d2 = C[0, 0], C[1, 1], C[1, 3]; mix = np.where(d1 != d2, d2, h); st = []; o = N.carry(torch.from_numpy(mix)[None], x, states=st)[0].numpy(); print(n, "host", h, "donor", d1, d2, "->", mix, "right", bool((o == q["y"][i, 0, 3, 2]).all()))
    m = np.where(st[0][1][0].numpy(), "#", "."); m[q["x"][i, 0, 3] == 10] = " "; cols += [(n + " marks", m), (n + " answer", o)]
print(" | ".join(f"{t[:15]:15s}" for t, _ in cols))
for r_ in range(8): print(" | ".join(" ".join(v if isinstance(v, str) else ch(v) for v in g.reshape(10, 10)[r_, :8]) for _, g in cols))
