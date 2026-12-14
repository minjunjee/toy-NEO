"""Per transformation: does one code reproduce its pairs, or is it split over codes by input? Single-transformation study pairs
of validation episodes, cut by the rule, every code run on every pair."""
import sys, json
from multiprocessing import Pool
from pathlib import Path
import numpy as np, torch
REPO = Path("/home/minjun_dev/toy-NEO")
sys.path.insert(0, str(REPO / "src")); sys.path.insert(0, str(REPO / "scripts" / "arc")); sys.path.insert(0, str(REPO / "scripts" / "carc"))
from evaluate import load_run
from theory import cut, run

def main(name, episodes=1500):
    device = torch.device("cuda")
    model, _, step = load_run(REPO / "runs" / name, device, REPO / "runs" / name / "ckpt" / "step-006000.pt")
    with np.load(REPO / "data/carc/carc1860_val_episodes.npz") as f:
        sx, sy, qx, true, names = f["study_x"][:episodes], f["study_y"][:episodes], f["query_x"][:episodes], f["transformations"][:episodes], [str(n) for n in f["names"]]
    with Pool(32) as pool:
        parts = pool.map(cut, [(a, b, c, False) for a, b, c in zip(sx, sy, qx)], chunksize=32)
    t = lambda a: torch.from_numpy(np.ascontiguousarray(a)).long().to(device)
    k, got = model.size, []
    for s in range(0, len(sx), 64):
        block = parts[s: s + 64]
        layer, goal, ctx = t(np.stack([b[0][:6] for b in block])), t(np.stack([b[1][:6] for b in block])), t(sx[s: s + 64, :6])
        e, size = layer.shape[0], layer.shape[-1]
        made = run(model, layer[:, :, None].expand(-1, -1, k, -1, -1).reshape(-1, size, size), ctx[:, :, None].expand(-1, -1, k, -1, -1).reshape(-1, size, size), torch.arange(k, device=device).repeat(e * 6)).view(e, 6, k, size, size)
        got.append((made == goal[:, :, None]).flatten(3).all(dim=3).cpu().numpy())
    got = np.concatenate(got)                       # (E,6,K)
    which = np.repeat(true, 2, axis=1)              # (E,6)
    out = {}
    for h in sorted(set(which.flatten())):
        g = got[which == h]                         # (pairs,K)
        best = g.mean(axis=0).max()
        any_ = g.any(axis=1).mean()
        users = int((g.mean(axis=0) > 0.05).sum())
        # episodes whose two pairs of this transformation share no code although each pair has one
        rows = np.argwhere((which == h).any(axis=1)).flatten()
        split = 0; both = 0
        for r in rows:
            cols = np.flatnonzero(which[r] == h)[:2]
            a, b = got[r, cols[0]], got[r, cols[1]]
            if a.any() and b.any():
                both += 1; split += int(not (a & b).any())
        out[names[h]] = {"some code": round(float(any_), 3), "best single code": round(float(best), 3), "codes used on >5%": users, "episodes whose two pairs share no code": round(split / max(1, both), 3)}
    print(name, json.dumps(out, indent=0))

if __name__ == "__main__":
    main(sys.argv[1])
