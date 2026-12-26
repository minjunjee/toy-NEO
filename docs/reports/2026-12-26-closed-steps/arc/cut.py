"""The fixed cut of a pair (x -> y) into "which things does the change belong to" and "what happened to them". No rule, no list of operations.

A thing: a connected patch (corners count) of one colour that is not the commonest colour of x.
  1. a changed cell inside a thing belongs to that thing
  2. the other changed cells (drawn on the ground) fall into connected patches of one new colour; the patches go to as few things as possible: again and again to the thing that touches most of
     what is left (its own colour counts 1.5 times). A patch touching none goes to a thing of the same colour and number of cells (one that changed first)
  marks = all cells of the things that own a change.  A pair can be cut if every changed cell has an owner and there is a change.
-> thing (cell -> number of its thing, 0 none), owner (changed cell -> number of the thing that owns the change, 0 unchanged), whether it can be cut"""
import numpy as np


def label(m, _=None):
    """connected patches, corners count"""
    h, w = m.shape; out = np.zeros((h, w), int); cells = set(zip(*(v.tolist() for v in np.nonzero(m)))); n = 0
    for s in sorted(cells):
        if out[s]: continue
        n += 1; out[s] = n; stack = [s]
        while stack:
            r, c = stack.pop()
            for q in ((r - 1, c - 1), (r - 1, c), (r - 1, c + 1), (r, c - 1), (r, c + 1), (r + 1, c - 1), (r + 1, c), (r + 1, c + 1)):
                if q in cells and not out[q]: out[q] = n; stack.append(q)
    return out, n

E8 = np.ones((3, 3), int)


def things_of(x, ground, valid):
    out = np.zeros(x.shape, int); n = 0
    for c in np.unique(x[valid]):
        if c == ground: continue
        l, k = label((x == c) & valid, E8); out[l > 0] = l[l > 0] + n; n += k
    return out, n


def cut(x, y, valid=None, ground=None):
    valid = np.ones(x.shape, bool) if valid is None else valid
    if ground is None: ground = np.bincount(x[valid].astype(int)).argmax()
    th, n = things_of(x, ground, valid); ch = (x != y) & valid; owner = np.where(ch, th, 0); ok = bool(ch.any()); rest = ch & (th == 0)
    if rest.any():
        h, w = x.shape; pad = np.zeros((h + 2, w + 2), int); pad[1:-1, 1:-1] = th; near = np.stack([pad[1 + a:h + 1 + a, 1 + b:w + 1 + b] for a in (-1, 0, 1) for b in (-1, 0, 1) if (a, b) != (0, 0)])
        col = np.zeros(n + 1, int); size = np.bincount(th.ravel(), minlength=n + 1)
        rs, cs = np.nonzero(th); col[th[rs, cs]] = x[rs, cs]; hit = np.zeros(n + 1, bool); hit[np.unique(owner)] = True; hit[0] = False
        patches = []
        for c in np.unique(y[rest]):
            l, k = label(rest & (y == c), E8); patches += [(int(c), l == i) for i in range(1, k + 1)]
        touch = np.zeros((len(patches), n + 1))
        for j, (c, p) in enumerate(patches):
            q = near[:, p]                                                       # 8 x cells of the patch
            for t in np.unique(q[q > 0]): touch[j, t] = (q == t).any(0).sum() * (1.5 if col[t] == c else 1.0)
        left = touch.any(1)
        while left.any():                                                        # the fewest things that touch all patches: again and again the thing that touches most of what is left
            t = int((touch * left[:, None]).sum(0).argmax()); mine = left & (touch[:, t] > 0)
            for j in np.flatnonzero(mine): owner[patches[j][1]] = t
            left &= ~mine
        for j in np.flatnonzero(~touch.any(1)):
            c, p = patches[j]; t = ((col == c) & (size == p.sum())) * (1.0 + hit); t[0] = 0
            if t.any(): owner[p] = t.argmax()
            else: ok = False
    return th, owner, ok


def small(xy):
    """x, y (P, 10, 10) of the small world -> thing, owner (P, 100) uint8, ok (P,)"""
    x, y = xy; T, O, K = [], [], []
    for a, b in zip(x, y):
        t, o, k = cut(a.astype(int), b.astype(int), a != 10, 0); T.append(t.ravel()); O.append(o.ravel()); K.append(k)
    return np.array(T, np.uint8), np.array(O, np.uint8), np.array(K)


def many(x, y, pool, chunk=500):
    r = pool.map(small, [(x[i:i + chunk], y[i:i + chunk]) for i in range(0, len(x), chunk)]); return [np.concatenate(v) for v in zip(*r)]


if __name__ == "__main__":
    import json, os, time
    from multiprocessing import Pool
    H = os.path.dirname(os.path.abspath(__file__)); w = np.load(H + "/data/world.npz"); q = np.load(H + "/data/squares.npz"); R = json.load(open(H + "/data/rules.json")); t0 = time.time()
    with Pool(24) as pool:
        out = {}
        for k in ("train", "new"):
            x, y = w[k + "_x"], w[k + "_y"]; t, o, ok = many(x.reshape(-1, 10, 10), y.reshape(-1, 10, 10), pool)
            out[k + "_thing"], out[k + "_owner"], out[k + "_ok"] = t.reshape(*x.shape[:2], 100), o.reshape(*x.shape[:2], 100), ok.reshape(x.shape[:2])
        Q = q["x"].shape[0]; X = np.repeat(q["x"][:, :, None], 4, 2).reshape(-1, 10, 10) if q["x"].ndim == 5 else None
        Y = np.moveaxis(q["y"], 3, 2).reshape(-1, 10, 10); print("squares", q["x"].shape, q["y"].shape)
        t, o, ok = many(X, Y, pool); out["sq_x"], out["sq_y"], out["sq_thing"], out["sq_owner"], out["sq_ok"] = X, Y, t, o, ok
    np.savez_compressed(H + "/data/cut.npz", **out); print(f"{time.time() - t0:.0f}s")
    # against the truth: only for the report, never used in training
    rr = R["rules"]; rule = w["new_rule"]; sel = w["new_sel"].reshape(len(rule), 5, 100); x = w["new_x"].reshape(len(rule), 5, 100)
    t, o = out["new_thing"], out["new_owner"]; mark = np.zeros_like(sel)
    for i in range(len(rule)):
        for p in range(5): u = np.unique(o[i, p]); mark[i, p] = np.isin(t[i, p], u[u > 0])
    res = {}
    for i in range(len(rule)):
        r = rr[rule[i]]; k = R["kind"][r["do"]] if r["which"] >= 0 else "private " + r["name"].split()[0]
        for p in range(5):
            s = sel[i, p]; s = (x[i, p] > 0) & (x[i, p] < 10) & ~s if k == "keep" else s
            res.setdefault(k, []).append((out["new_ok"][i, p], (mark[i, p] == s).all() if r["which"] >= 0 else False, len(np.unique(o[i, p])) - 1))
    for k, v in res.items(): v = np.array(v, float); print(f"{k:16s} can be cut {100 * v[:, 0].mean():5.1f}  marks = chosen things {100 * v[:, 1].mean():5.1f}  two or more owners {100 * (v[:, 2] >= 2).mean():5.1f}  pairs {len(v)}")
