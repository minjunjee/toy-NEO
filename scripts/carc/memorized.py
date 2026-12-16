"""Unmarked runs: are two-transformation pairs memorized by one code? For validation episodes, rule-cut study pairs:
share of two-transformation pairs (study 6..11) that some single code reproduces in one step, and share that the chain of the
codes found for the episode's single-transformation pairs reproduces."""
import sys, json
from multiprocessing import Pool
from pathlib import Path
import numpy as np, torch
REPO = Path("/home/minjun_dev/toy-NEO")
sys.path.insert(0, str(REPO / "src")); sys.path.insert(0, str(REPO / "scripts" / "arc")); sys.path.insert(0, str(REPO / "scripts" / "carc"))
from evaluate import load_run
from theory import cut, run

def main(name, zero, episodes=1000):
    device = torch.device("cuda")
    model, _, step = load_run(REPO / "runs" / name, device)
    with np.load(REPO / "data/carc/carc1860_val_episodes.npz") as f:
        sx, sy, qx = f["study_x"][:episodes], f["study_y"][:episodes], f["query_x"][:episodes]
    with Pool(32) as pool:
        parts = pool.map(cut, [(a, b, c, False) for a, b, c in zip(sx, sy, qx)], chunksize=32)
    t = lambda a: torch.from_numpy(np.ascontiguousarray(a)).long().to(device)
    k = model.size
    one_single, one_double, chain_double, n_single, n_double = 0, 0, 0, 0, 0
    codes_on_double = set(); codes_on_single = set()
    for s in range(0, len(sx), 32):
        block = parts[s: s + 32]
        layer, goal = t(np.stack([b[0] for b in block])), t(np.stack([b[1] for b in block]))
        ctx = torch.zeros_like(t(sx[s: s + 32])) if zero else t(sx[s: s + 32])
        e, size = layer.shape[0], layer.shape[-1]
        made = run(model, layer[:, :, None].expand(-1, -1, k, -1, -1).reshape(-1, size, size), ctx[:, :, None].expand(-1, -1, k, -1, -1).reshape(-1, size, size), torch.arange(k, device=device).repeat(e * 12)).view(e, 12, k, size, size)
        hit = (made == goal[:, :, None]).flatten(3).all(dim=3)          # (e,12,K)
        one_single += int(hit[:, :6].any(dim=2).sum()); n_single += e * 6
        one_double += int(hit[:, 6:].any(dim=2).sum()); n_double += e * 6
        for c in torch.nonzero(hit[:, 6:].sum(dim=(0, 1)) > 0).flatten().tolist(): codes_on_double.add(c)
        for c in torch.nonzero(hit[:, :6].sum(dim=(0, 1)) > 0).flatten().tolist(): codes_on_single.add(c)
        both = hit[:, :6:2] & hit[:, 1:6:2]                              # (e,3,K)
        code = both.float().argmax(dim=2)
        for i in range(e):
            c = code[i].tolist(); chains = [(a, b) for a in c for b in c if a != b]
            x2, y2, c2 = layer[i, 6:], goal[i, 6:], ctx[i, 6:]
            first = run(model, x2.repeat_interleave(len(chains), 0), c2.repeat_interleave(len(chains), 0), torch.tensor([a for a, _ in chains] * 6, device=device))
            second = run(model, first, c2.repeat_interleave(len(chains), 0), torch.tensor([b for _, b in chains] * 6, device=device))
            chain_double += int((second.view(6, len(chains), size, size) == y2[:, None]).flatten(2).all(dim=2).any(dim=1).sum())
    print(name, json.dumps({"one-transformation pairs some single code reproduces": round(one_single / n_single, 3),
                            "two-transformation pairs some single code reproduces in one step": round(one_double / n_double, 3),
                            "two-transformation pairs the chain of the episode's codes reproduces": round(chain_double / n_double, 3),
                            "codes used on one-transformation pairs": len(codes_on_single), "codes used on two-transformation pairs": len(codes_on_double)}))

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] == "zero")
