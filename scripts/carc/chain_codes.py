"""Do the right codes compose? For validation episodes: each of the three transformations gets the code that reproduces both of
its single-transformation pairs; then every two-transformation study pair is run through each ordered chain of two of those codes
(the second code reads the first code's grid, as the evaluation does), and the share of pairs some chain reproduces is reported."""
import sys, json
from multiprocessing import Pool
from pathlib import Path
import numpy as np, torch
REPO = Path("/home/minjun_dev/toy-NEO")
sys.path.insert(0, str(REPO / "src")); sys.path.insert(0, str(REPO / "scripts" / "arc")); sys.path.insert(0, str(REPO / "scripts" / "carc"))
from evaluate import load_run
from theory import cut, run

def main(name, episodes=1000, file="data/carc/carc1860_val_episodes.npz", selector=False, no_context=False, checkpoint=None, out=None):
    """With `selector` the model's own selector cuts the grids (scripts/carc/eval_systematicity.cut_learned) instead of the rule; with
    `no_context` a step sees nothing of the original input. `checkpoint` measures other weights of the run (an accepted sleep)."""
    device = torch.device("cuda")
    model, _, step = load_run(REPO / "runs" / name, device, Path(checkpoint) if checkpoint else REPO / "runs" / name / "ckpt" / "step-006000.pt")
    with np.load(REPO / file) as f:
        sx, sy, qx, true, names = f["study_x"][:episodes], f["study_y"][:episodes], f["query_x"][:episodes], f["transformations"][:episodes], [str(n) for n in f["names"]]
    if not selector:
        with Pool(32) as pool:
            parts = pool.map(cut, [(a, b, c, False) for a, b, c in zip(sx, sy, qx)], chunksize=32)
    t = lambda a: torch.from_numpy(np.ascontiguousarray(a)).long().to(device)
    k = model.size
    one_ok, two_ok, two_n, have = 0, 0, 0, 0
    by_kind = {}
    for s in range(0, len(sx), 32):
        if selector:
            from eval_systematicity import cut_learned
            with torch.no_grad():
                layer, goal = cut_learned(model, t(sx[s: s + 32]), t(sy[s: s + 32]), t(qx[s: s + 32]), seed=s)[:2]
        else:
            block = parts[s: s + 32]
            layer, goal = t(np.stack([b[0] for b in block])), t(np.stack([b[1] for b in block]))   # (e,12,S,S)
        ctx = torch.zeros_like(t(sx[s: s + 32])) if no_context else t(sx[s: s + 32])
        e, size = layer.shape[0], layer.shape[-1]
        made = run(model, layer[:, :6, None].expand(-1, -1, k, -1, -1).reshape(-1, size, size), ctx[:, :6, None].expand(-1, -1, k, -1, -1).reshape(-1, size, size), torch.arange(k, device=device).repeat(e * 6)).view(e, 6, k, size, size)
        hit = (made == goal[:, :6, None]).flatten(3).all(dim=3)                        # (e,6,K)
        both = hit[:, 0::2] & hit[:, 1::2]                                             # (e,3,K): a code reproducing both pairs of a rule
        code = both.float().argmax(dim=2)                                              # (e,3)
        found = both.any(dim=2).all(dim=1)                                             # every rule has a code
        for i in range(e):
            if not bool(found[i]):
                continue
            have += 1
            c = code[i].tolist()
            chains = [(a, b) for a in c for b in c if a != b]
            x2, y2, c2 = layer[i, 6:], goal[i, 6:], ctx[i, 6:]                         # the two-transformation pairs
            n2 = len(x2)
            first = run(model, x2.repeat_interleave(len(chains), 0), c2.repeat_interleave(len(chains), 0), torch.tensor([a for a, _ in chains] * n2, device=device))
            second = run(model, first, c2.repeat_interleave(len(chains), 0), torch.tensor([b for _, b in chains] * n2, device=device))
            ok = (second.view(n2, len(chains), size, size) == y2[:, None]).flatten(2).all(dim=2).any(dim=1)   # (n2,)
            two_ok += int(ok.sum()); two_n += n2
            kinds = " + ".join(sorted({names[h].split(":")[0] for h in true[s + i]}))
            a, b = by_kind.get(kinds, (0, 0)); by_kind[kinds] = (a + int(ok.sum()), b + n2)
    result = {"episodes where every rule has a code": round(have / len(sx), 3), "two-transformation study pairs some chain of those codes reproduces": round(two_ok / max(1, two_n), 3),
              "by kinds": {kk: round(a / b, 3) for kk, (a, b) in by_kind.items()}, "checkpoint": str(checkpoint) if checkpoint else "step-006000"}
    print(name, json.dumps(result))
    if out:
        Path(out).write_text(json.dumps(result))
    return result

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("run"); ap.add_argument("file", nargs="?", default="data/carc/carc1860_val_episodes.npz")
    ap.add_argument("--selector", action="store_true"); ap.add_argument("--no-context", action="store_true")
    ap.add_argument("--checkpoint"); ap.add_argument("--episodes", type=int, default=1000); ap.add_argument("--out")
    a = ap.parse_args()
    main(a.run, a.episodes, a.file, a.selector, a.no_context, a.checkpoint, a.out)
