"""One exchange of a part, drawn for two runs on the same square.   python -B example.py <run E> <run A> [which|do] [number]   (CPU)"""
import sys, torch, measure
from diag import open_run
from world import show, WHICH, DO
torch.set_num_threads(16)
part = sys.argv[3] if len(sys.argv) > 3 else "which"; skip = int(sys.argv[4]) if len(sys.argv) > 4 else 0
D = measure.load("cpu"); t = (D["qt"] == (0 if len(sys.argv) < 6 else int(sys.argv[5]))).nonzero()[:, 0][:240]
for k in ("qx", "qy", "qs", "qt"): D[k] = D[k][t]
rules = D["qr"][t.numpy()]; res = []
for name in sys.argv[1:3]:
    M, a = open_run(name, "cpu"); c, ok = measure.squares_read(M, D)
    a_, b_, w = (1, 3, 2) if part == "which" else (2, 3, 1)
    diff = c[:, 1, a_] != c[:, 1, b_]; p = torch.where(diff, c[:, 1, b_], c[:, 0, 0]); st = []
    x, y = D["qx"][:, 0, 3], D["qy"][:, 0, 3, w]; o = measure.by(lambda s: M.carry(p[s], x[s]), len(x)); res.append((M, c, ok, p, o, (o == y).all(-1)))
E, A = res; good = E[5] & ~A[5] & E[2][:, 0].all(1) & A[2][:, 0].all(1) & E[2][:, 1].all(1) & A[2][:, 1].all(1) & ((D["qx"][:, 0, 3] == 10).sum(-1) > 30)
print(int(good.sum()), "squares where", sys.argv[1], "is right after the exchange and", sys.argv[2], "is not, both knowing all four rules")
i = int(good.nonzero()[skip]); r = [f"{WHICH[u]}: {DO[v]}" for u, v in rules[i]]; g = lambda v: v.view(10, 10).int().numpy(); a_, b_, w = (1, 3, 2) if part == "which" else (2, 3, 1)
print("host rule", r[0], "| donor rules", r[a_], "and", r[b_], "| wanted", r[w])
print("host, first shown pair and the asked grid with the host rule's answer"); print(show(g(D["qx"][i, 0, 0]), g(D["qy"][i, 0, 0, 0]), g(D["qx"][i, 0, 3]), g(D["qy"][i, 0, 3, 0])))
print("donor, first shown grid with its two answers"); print(show(g(D["qx"][i, 1, 0]), g(D["qy"][i, 1, 0, a_]), g(D["qy"][i, 1, 0, b_])))
for n, (M, c, ok, p, o, f) in zip(sys.argv[1:3], res):
    print(f"\n{n}: host {c[i, 0, 0].tolist()}, donor {c[i, 1, a_].tolist()} and {c[i, 1, b_].tolist()}, put together {p[i].tolist()}: {'right' if f[i] else 'wrong'}")
    if M.m:
        st = []; M.carry(p[i:i + 1], D["qx"][i:i + 1, 0, 3], states=st); s0 = []; M.carry(c[i:i + 1, 0, 0], D["qx"][i:i + 1, 0, 3], states=s0)
        print("asked grid, marks after the host's own first code, marks after the borrowed code, answer, wanted"); print(show(g(D["qx"][i, 0, 3]), g(s0[0][1][0, :, 0]), g(st[0][1][0, :, 0]), g(o[i]), g(D["qy"][i, 0, 3, w])))
    else: print("asked grid, answer, wanted"); print(show(g(D["qx"][i, 0, 3]), g(o[i]), g(D["qy"][i, 0, 3, w])))
