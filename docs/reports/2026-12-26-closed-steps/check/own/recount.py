"""Own marks for one trained network.   python -B recount.py <weights.pt> <tag> [squares.npz] [world folder]   -> marks/<tag>.json"""
import json, os, sys, numpy as np, torch
from ownnet import Net, parts
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 8))); path, tag = sys.argv[1:3]; SQ = sys.argv[3] if len(sys.argv) > 3 else "mysquares.npz"; WD = sys.argv[4] if len(sys.argv) > 4 else "../same_world"
N = Net(path); out = dict(run=tag); pc = lambda v: None if len(v) == 0 else round(100 * float(np.mean(np.asarray(v, float))), 1)
w = dict(np.load(f"{WD}/data/world.npz")); R = json.load(open(f"{WD}/data/rules.json"))["rules"]; T = lambda a: torch.from_numpy(np.asarray(a).astype(np.int64))
cells = w["new_x"].shape[-1] ** 2; x, y = T(w["new_x"]).flatten(2), T(w["new_y"]).flatten(2); held = np.array([R[i]["held"] for i in w["new_rule"]]); pair = np.array([R[i]["which"] >= 0 for i in w["new_rule"]])
C = parts(lambda s: N.read(x[s, :3], y[s, :3]), len(x)); right = np.stack([parts(lambda s: (N.carry(C[s], x[s, a]) == y[s, a]).all(-1), len(x)).numpy() for a in (3, 4)], 1)
out["rules"] = dict(trained=pc(right[pair & ~held]), private=pc(right[~pair]), never=pc(right[held]), trained_first_asked=pc(right[pair & ~held, 0]), never_first_asked=pc(right[held, 0]))
if os.path.exists(f"{WD}/lean.npy"): lean = np.load(f"{WD}/lean.npy"); out["rules"].update(never_lean=pc(right[held & lean]), never_not_lean=pc(right[held & ~lean]), n_lean=int((held & lean).sum()), n_not_lean=int((held & ~lean).sum()))
q = dict(np.load(SQ)); X, Y, kind, rule = T(q["x"]), T(q["y"]), q["kind"], q["rule"]; Q = len(X); A = X.shape[2] - 3
xs = X[:, :, None, :3].expand(-1, -1, 4, -1, -1).reshape(Q * 8, 3, cells); ys = Y[:, :, :3].permute(0, 1, 3, 2, 4).reshape(Q * 8, 3, cells); P = parts(lambda s: N.read(xs[s], ys[s]), Q * 8).view(Q, 2, 4, -1)
def run(p, want, side=0):
    """p (Q, k) carried out on the asked grids of `side` -> (Q, A) right as rule `want`"""
    pp = p[:, None].expand(-1, A, -1).reshape(Q * A, -1); gx = X[:, side, 3:].reshape(Q * A, cells); gy = Y[:, side, 3:, want].reshape(Q * A, cells)
    return parts(lambda s: (N.carry(pp[s], gx[s]) == gy[s]).all(-1), Q * A).view(Q, A).numpy()
own = np.stack([np.stack([run(P[:, h, r], r, h) for r in range(4)], 1) for h in (0, 1)], 1)                                          # Q, side, rule, asked
rng = np.random.default_rng(1); out["moved"] = {}; SAVE = dict(rule=rule, kind=kind, codes=P.numpy(), own=own)
for name, kd, host, d1, d2, want in (("which", 0, 0, 1, 3, 2), ("do", 0, 0, 2, 3, 1), ("which_never", 3, 1, 0, 2, 3), ("do_never", 3, 2, 0, 1, 3)):
    H, a, b = P[:, 0, host], P[:, 1, d1], P[:, 1, d2]; diff = a != b; K = P.shape[-1]
    col = {"which": 1, "do": 3, "which_never": 1, "do_never": 3}[name]                                                                  # the part that comes in: w2 or d2
    other = np.array([rng.choice(np.nonzero((kind == kd) & (rule[:, col] != rule[i, col]))[0]) for i in range(Q)]); B2 = P[other, 1, d2]
    mix = torch.where(diff, b, H); wrong = torch.where(diff, B2, H); r, rw, rh, rd = run(mix, want), run(wrong, want), run(H, want), run(b, want)
    single = [run(torch.cat([b[:, j:j + 1] if i == j else H[:, i:i + 1] for i in range(K)], 1), want) for j in range(K)]
    whole = run(P[:, 1, want], want); t = kind == kd; rules = [0, 1, 2, 3] if kd == 0 else [0, 1, 2]
    k0 = t & own[:, 0, rules, 0].all(1) & own[:, 1, d1, 0] & own[:, 1, d2, 0] & ~rh[:, 0] & ~rd[:, 0]                                     # their condition, first asked grid
    k4 = t & (own[:, 0, rules].sum(-1) >= 3).all(1) & (own[:, 1, d1].sum(-1) >= 3) & (own[:, 1, d2].sum(-1) >= 3)                          # known: right on 3 of the 4 asked
    allp = (diff.sum(1) == K).numpy()
    out["moved"][name] = dict(as_theirs=pc(r[k0, 0]), wrong_as_theirs=pc(rw[k0, 0]), n=int(k0.sum()), mean_of_four=pc(r[k4]), three_of_four=pc(r[k4].sum(-1) >= 3), all_four=pc(r[k4].all(-1)), wrong_three_of_four=pc(rw[k4].sum(-1) >= 3), n_four=int(k4.sum()),
        unconditional=pc(r[t]), wrong_unconditional=pc(rw[t]), whole_unconditional=pc(whole[t]), n_all=int(t.sum()), forced_zero_share=pc(allp[k0]), nothing_exchanged_share=pc((diff.sum(1) == 0).numpy()[k0]),
        one_place=[pc(s[k0, 0]) for s in single], one_place_unconditional=[pc(s[t]) for s in single], one_place_three_of_four=[pc(s[k4].sum(-1) >= 3) for s in single], same_program_as_read=pc((mix == P[:, 1, want]).all(1).numpy()[k0]))
    SAVE.update({f"{name}_{a_}": b_ for a_, b_ in dict(right=r, wrong=rw, whole=whole, k0=k0, k4=k4, allp=allp).items()})
    ids = [tuple(v) for v in rule]; dq = sorted({ids[i] for i in np.nonzero(k0)[0]}); out["moved"][name]["mean_over_different_squares"] = [pc([np.mean([r[i, 0] for i in np.nonzero(k0)[0] if ids[i] == u]) for u in dq]), len(dq)]
    if kd == 0:
        out["moved"][name]["by_part"] = {int(v): (pc(r[k0 & (rule[:, col] == v), 0]), int((k0 & (rule[:, col] == v)).sum())) for v in np.unique(rule[t][:, col])}
np.savez_compressed(f"marks/{tag}_squares.npz", **SAVE); os.makedirs("marks", exist_ok=True); json.dump(out, open(f"marks/{tag}.json", "w"), indent=1)
print(tag, out["rules"]); [print("  ", k, {a: b for a, b in v.items() if a != "by_part"}) for k, v in out["moved"].items()]
