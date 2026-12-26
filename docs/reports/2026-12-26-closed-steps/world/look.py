"""Draw what a run does step by step: python -B look.py <run> <rule number> [task]  (CPU)"""
import sys, torch, measure
from diag import open_run
from world import show
torch.set_num_threads(16)
M, a = open_run(sys.argv[1], "cpu"); D = measure.load("cpu"); R = D["R"]["rules"]
for r in map(int, sys.argv[2].split(",")):
    t = (D["rule"] == r).nonzero()[int(sys.argv[3]) if len(sys.argv) > 3 else 0]
    c = M.read(D["x"][t, :3], D["y"][t, :3]); x, y = D["x"][t, 3], D["y"][t, 3]; st = []
    o = M.carry(c, x, states=st) if a["arm"] in ("marks", "grid") else M.carry(c, x)
    print(f"\nrule {r} {R[r]['name']}{' (never trained)' if R[r]['held'] else ''}: program {c[0].tolist()}, {'right' if (o == y).all() else 'wrong'}\npicture, " + ", ".join(f"grid and marks after step {i + 1}" for i in range(len(st))) + ", answer, wanted")
    g = [x[0].view(10, 10).numpy()]
    if a["arm"] == "marks" and a.get("guess"): print("marks guessed from the pair"); print(show((M.guessed(x.long(), y.long())[0, 0, :, 0] > 0).view(10, 10).int().numpy()))
    for q, m in st: g += [q[0].view(10, 10).numpy()] + ([m[0, :, 0].view(10, 10).int().numpy()] if a["arm"] == "marks" else [])
    print(show(*g, o[0].view(10, 10).numpy(), y[0].view(10, 10).numpy()))
