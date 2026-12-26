"""by_word.py <run> [<folder with out/ and data/>]   which choices are shared: the exchange of the first code (one place, no "every thing") split by whether the two choices are named by a colour, and for every choice the best first code in use"""
import sys, torch, torch.nn.functional as F
import measure
from net import Neo, V
dev = "cuda"; torch.cuda.set_per_process_memory_fraction(4.4 * 2 ** 30 / torch.cuda.get_device_properties(0).total_memory); name = sys.argv[1]
z = torch.load(f"out/{name}.pt", map_location=dev); A = z["args"]
M = Neo(A["arm"], A["k"], A["loops"], A["book"], A["d"], 4, A["layers"], A["read_layers"], skip=bool(A["skip"]), marks=A["marks"], noise=A["noise"], see=bool(A["see"]), vq=A["vq"] > 0, share=A["share"], apart=A["apart"], ink=A["ink"]); M.load_state_dict(z["model"]); M.to(dev).eval(); M.look = bool(A.get("look", 0))
D = measure.load(dev); W = D["R"]["which"]; c, ok = measure.squares_read(M, D); qr = torch.from_numpy(D["qr"]).to(dev); w1, w2 = qr[:, 0, 0], qr[:, 2, 0]
assert (qr[:, 1, 0] == w1).all() and (qr[:, 3, 0] == w2).all(); t = (D["qt"] == 0) & (w1 != 0) & (w2 != 0); x, y = D["qx"][:, 0, 3], D["qy"][:, 0, 3]
right = lambda p, w: measure.by(lambda s: (M.carry(p[s], x[s]) == y[s, w]).all(-1), len(x))
p = c[:, 0, 0].clone(); p[:, 0] = c[:, 1, 3, 0]; r = right(p, 2); need = ok[:, 0].all(1) & ok[:, 1, 1] & ok[:, 1, 3] & ~right(c[:, 0, 0], 2) & ~right(c[:, 1, 3], 2)
col = lambda w: torch.tensor(["colour" in W[int(i)] and "those of" in W[int(i)] for i in w], device=dev); a, b = col(w1), col(w2); f = lambda v, k: round(100 * v[k].float().mean().item(), 1) if k.any() else None
print(name)
for n, k in (("both by colour", a & b), ("wanted by colour, host's not", ~a & b), ("wanted not by colour, host's is", a & ~b), ("neither by colour", ~a & ~b)): print(f"  {n}: squares {int((t & k).sum())}, all four rules known {f(ok[:, 0].all(1), t & k)}%, moved over all squares {f(r, t & k)}, over the counted {f(r, t & k & need)} (n {int((t & k & need).sum())})")
q = (D["which"] >= 0) & ~D["held"]; x, y, sel, w = D["x"][q][:, 3], D["y"][q][:, 3], D["sel"][q][:, 3], D["which"][q]; cc = measure.by(lambda s: M.read(D["x"][q][s, :3], D["y"][q][s, :3]), len(x)); own = (M.carry(cc, x) == y).all(-1)
for i in range(len(W)):
    k = w == i
    if not k.any(): continue
    s = []
    for v in cc[:, 0].unique(): st = []; M.run(F.one_hot(torch.stack((v.expand(int(k.sum())), cc[k][:, 1]), 1), M.book).float(), x[k].long(), states=st); s.append((round(100 * float((st[0][1][..., 0] == sel[k]).all(-1).float().mean()), 1), int(v)))
    s.sort(reverse=True); print(f"  {W[i]}: answers right {f(own, k)}, best first codes (marks exactly right %, code) {s[:2]}")
