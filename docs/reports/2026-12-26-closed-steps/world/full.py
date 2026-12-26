"""All marks of MARKS.md for one finished arm, the search and the state included.   python -B full.py <run> [cuda|cpu]   -> out/<run>_full.json"""
import json, sys, time
import numpy as np, torch, torch.nn.functional as F
import measure, world
from diag import open_run
from net import V

name, dev = sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "cuda"
if dev == "cpu": torch.set_num_threads(8)
else: torch.cuda.set_per_process_memory_fraction(4.5 * 2 ** 30 / torch.cuda.get_device_properties(0).total_memory)
torch.manual_seed(0); M, a = open_run(name, dev); D = measure.load(dev); K, B = M.k, M.book; t0 = time.time()
out = measure.short(M, D); M.eval(); print(name, measure.line(out), flush=True)
pc = lambda v: round(100 * float(v), 1)


# ---- 3c: search over codes on the three shown pairs, from what was read; the same for every arm
ALLC = measure.by(lambda s: M.read(D['x'][s, :3], D['y'][s, :3]), len(D['x'])); POOL = [ALLC[~D['held'], j].unique() for j in range(K)]     # codes that known rules use at a place


def search(x, y, start, rounds=2, keep=6):
    """one task: x, y (3, 100), start (K,) -> best program, whether it fits all three"""
    def score(P):                                            # (n, K) -> cells wrong on the three pairs
        n = len(P); o = measure.by(lambda s: M.carry(P[s].repeat_interleave(3, 0), x.repeat(len(P[s]), 1)), n, 1200)
        return (o.view(n, 3, 100) != y[None]).sum((1, 2))
    beam = start[None]; seen = score(beam); best, bs = beam, seen
    for _ in range(rounds):
        P = [beam]
        for p in beam:
            for j in range(K): q = p.repeat(len(POOL[j]), 1); q[:, j] = POOL[j]; P.append(q)
        P = torch.unique(torch.cat(P), dim=0); s = score(P); o = s.argsort()[:keep]; beam = P[o]; best, bs = P[o[0]], s[o[0]]
        if bs == 0: break
    return best, bool(bs == 0)


held = [i for i, r in enumerate(D["R"]["rules"]) if r["held"]]; rng = np.random.default_rng(0)
if len(sys.argv) <= 3:
    ask = [int((D["rule"] == r).nonzero()[0, 0]) for r in held]; res = []
    known = [int((D["rule"] == i).nonzero()[0, 0]) for i, r in enumerate(D["R"]["rules"]) if r["which"] >= 0 and not r["held"]]
    for part in (ask, known):
        c = M.read(D["x"][part, :3], D["y"][part, :3]); fit = rd = 0; got = []
        for n, t in enumerate(part):
            x, y = D["x"][t], D["y"][t]; p, f = search(x[:3], y[:3], c[n]); got.append((bool((M.carry(p[None], x[3:4]) == y[3:4]).all()), f, bool((M.carry(c[n][None], x[3:4]) == y[3:4]).all())))
        res.append(np.array(got))
    out["search"] = dict(never_found=pc(res[0][:, 0].mean()), never_fits=pc(res[0][:, 1].mean()), never_read=pc(res[0][:, 2].mean()), n=len(ask),
                         known_found=pc(res[1][:, 0].mean()), known_fits=pc(res[1][:, 1].mean()), known_read=pc(res[1][:, 2].mean()))
    print("search", out["search"], f"{time.time() - t0:.0f}s", flush=True)

# ---- 4: what the state says (arms with marked cells, state after the step before the last one that acts)
if a["arm"] == "marks":
    p = (D["which"] >= 0) & ~D["held"]; x, y, sel, w, d = D["x"][p][:, 3], D["y"][p][:, 3], D["sel"][p][:, 3], D["which"][p], D["do"][p]; c = M.read(D["x"][p][:, :3], D["y"][p][:, :3]); inside = x != 10
    st = []; own = (M.carry(c, x, states=st) == y).all(-1); rows = []
    for t in range(K - 1):
        g, m = st[t]; m = m[..., 0] & inside; same = (g == x).all(-1)
        iou = lambda u: ((u & sel).sum(-1) / (u | sel).sum(-1).clamp(min=1)).float()
        things = (x != 0) & inside; best = torch.stack((iou(m), iou(~m & things), iou(~m & inside)))
        inn = lambda u: (((u == sel) | ~things).all(-1)).float()                      # right on every cell of a thing, whatever it does to the ground
        start = (F.one_hot(x.long(), V).float(), sel[..., None].float()); again = (M.carry(c, x, start=start, first=t + 1) == y).all(-1)
        own_m = (F.one_hot(x.long(), V).float(), st[t][1].float()); clean = (M.carry(c, x, start=own_m, first=t + 1) == y).all(-1)
        rows.append(dict(after_step=t + 1, picture_unchanged=pc(same.float().mean()), likeness=pc(best[0].mean()), likeness_turned=pc(best[1].mean()), things_exactly=pc(inn(m).mean()), things_exactly_turned=pc(inn(~m & things).mean()),
                         right_own=pc(own.float().mean()), right_redrawn=pc(again.float().mean()), right_redrawn_if_own_right=pc(again[own].float().mean()), right_picture_put_back=pc(clean.float().mean())))
    out["state"] = rows; print("state", *rows, sep="\n   ", flush=True)

    # two different "which" that choose the same things on this grid: the state of the one in place of the other's
    def words(g):
        n = int((g[0] != 10).sum()); g = g.reshape(10, 10); lab = np.zeros((10, 10), int); th = []
        for r in range(n):
            for q in range(n):
                if g[r, q] and not lab[r, q]:
                    m = np.zeros((10, 10), bool); s = [(r, q)]; m[r, q] = True
                    while s:
                        i, j = s.pop()
                        for u, v in world.D4:
                            if 0 <= i + u < n and 0 <= j + v < n and not m[i + u, j + v] and g[i + u, j + v] == g[r, q]: m[i + u, j + v] = True; s.append((i + u, j + v))
                    lab[m] = 1; rs, cs = np.nonzero(m); box = m[rs.min():rs.max() + 1, cs.min():cs.max() + 1]; th.append((m, int(g[r, q]), box.tobytes() + bytes(box.shape)))
        return n, th
    X = x.cpu().numpy(); wn = w.cpu().numpy(); idx, don = [], []
    for i in range(len(X)):
        n, th = words(X[i].reshape(10, 10)); ch = world.choices(world.features(n, th))
        for v in range(len(ch)):
            if v != wn[i] and ch[v] == ch[wn[i]]:
                j = np.nonzero(wn == v)[0]; idx.append(i); don.append(j[rng.integers(len(j))])
    idx, don = torch.tensor(idx, device=dev), torch.tensor(don, device=dev); mix = c[idx].clone(); k = K - 1
    sa, sb = [], []; own2 = (M.carry(mix, x[idx], states=sa) == y[idx]).all(-1); mix[:, :k] = c[don][:, :k]; swap = (M.carry(mix, x[idx], states=sb) == y[idx]).all(-1)
    good = own2 & own[don]; eq = (sa[k - 1][0] == sb[k - 1][0]).all(-1) & (sa[k - 1][1] == sb[k - 1][1]).all(-1).all(-1)
    clear = ((sb[k - 1][1][..., 0] == sel[idx]) | (x[idx] == 0) | (x[idx] == 10)).all(-1); fine = good & clear & (d[idx] != [i for i, n_ in enumerate(D["R"]["do"]) if "keep" in n_][0])      # the borrowed state marks exactly the chosen things
    out["hidden"] = dict(n=int(fine.sum()), same_state=pc(eq[fine].float().mean()), answers_changed=pc(1 - swap[fine].float().mean())); print("borrowed state marks exactly the chosen things", out["hidden"])
    out["same_choice"] = dict(n=int(good.sum()), same_state=pc(eq[good].float().mean()), right_after_exchange=pc(swap[good].float().mean())); print("two words, same things", out["same_choice"])
json.dump(out, open(f"{measure.HERE}/out/{name}_full.json", "w"), indent=1); print(f"{time.time() - t0:.0f}s")
