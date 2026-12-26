"""Never-met rules by search on the three shown pairs, own way.   python -B search.py <weights.pt> <tag> [world folder] [tasks a rule]
Arms with states: ALL pairs of codes that known rules use (the first step is shared, so this is cheap). Arm A: change one place at a time, all codes in use, two rounds, best one kept.
Asked: the 4th and the 5th pair. Ties: the program that was read, else the first."""
import json, os, sys, numpy as np, torch
from ownnet import Net, parts
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 8))); path, tag = sys.argv[1:3]; WD = sys.argv[3] if len(sys.argv) > 3 else "../same_world"; PER = int(sys.argv[4]) if len(sys.argv) > 4 else 1; N = Net(path)
w = dict(np.load(f"{WD}/data/world.npz")); R = json.load(open(f"{WD}/data/rules.json"))["rules"]; T = lambda a: torch.from_numpy(np.asarray(a).astype(np.int64)); x, y = T(w["new_x"]).flatten(2), T(w["new_y"]).flatten(2); rule = w["new_rule"]
held = np.array([R[i]["held"] for i in rule]); C = parts(lambda s: N.read(x[s, :3], y[s, :3]), len(x)); pool = [torch.unique(C[torch.from_numpy(~held)][:, j]) for j in range(2)]
ask = [t for r in np.unique(rule[held]) for t in np.nonzero(rule == r)[0][1:1 + PER]]; rows = []; marks = N.arm in ("marks", "grid")
def wrong_all(xx, yy):
    a, b = pool; g = xx.repeat(len(a), 1); m = torch.zeros_like(g, dtype=torch.bool)
    st = [N.step(g[i:i + 40], m[i:i + 40], a.repeat_interleave(3)[i:i + 40], 0) for i in range(0, len(g), 40)]; g, m = torch.cat([s[0] for s in st]), torch.cat([s[1] for s in st]); n = len(g)
    G, M_, B, Y = g.repeat(len(b), 1), m.repeat(len(b), 1), b.repeat_interleave(n), yy.repeat(len(a) * len(b), 1)
    o = parts(lambda s: (N.step(G[s], M_[s], B[s], 1)[0] != Y[s]).sum(-1), len(G)).view(len(b), len(a), 3).sum(-1)
    P = torch.stack([a.repeat(len(b)), b.repeat_interleave(len(a))], 1); return P, o.flatten()
def wrong(P, xx, yy): n = len(P); X, Y = xx.repeat(n, 1), yy.repeat(n, 1); Z = P.repeat_interleave(3, 0); return parts(lambda s: (N.carry(Z[s], X[s]) != Y[s]).sum(-1), len(X)).view(n, 3).sum(1)
with torch.no_grad():
    for t in ask:
        xx, yy = x[t, :3], y[t, :3]; c = C[t][None]
        if marks:
            P, e = wrong_all(xx, yy); e0 = int(wrong(c, xx, yy)[0]); best, bs = (c[0], e0) if e0 <= int(e.min()) else (P[int(e.argmin())], int(e.min())); fits = int((e == 0).sum())
        else:
            best, bs = c[0], int(wrong(c, xx, yy)[0])
            for _ in range(2):
                if bs == 0: break
                P = torch.cat([torch.stack([pool[0], best[1].expand(len(pool[0]))], 1), torch.stack([best[0].expand(len(pool[1])), pool[1]], 1)]); e = wrong(P, xx, yy)
                if int(e.min()) < bs: best, bs = P[int(e.argmin())], int(e.min())
            fits = -1
        ok = lambda p: (N.carry(p.expand(2, -1), x[t, 3:]) == y[t, 3:]).all(-1).numpy()
        rows.append((*ok(best), bs == 0, *ok(c[0]), fits))
r = np.array(rows, float); out = dict(run=tag, tasks=len(r), pools=[len(p) for p in pool], found=round(100 * r[:, :2].mean(), 1), found_first_asked=round(100 * r[:, 0].mean(), 1), fits_shown=round(100 * r[:, 2].mean(), 1), read=round(100 * r[:, 3:5].mean(), 1), right_if_it_fits=round(100 * r[r[:, 2] == 1, :2].mean(), 1) if r[:, 2].any() else None)
os.makedirs("marks", exist_ok=True); json.dump(out, open(f"marks/{tag}_search.json", "w")); print(out)
