"""The marks of MARKS.md for one trained arm.   python -B measure.py out/<run>.pt   (train.py calls the short form on the way)"""
import json, os, sys
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__))


def load(dev):
    w, q = np.load(f"{HERE}/data/world.npz"), np.load(f"{HERE}/data/squares.npz"); R = json.load(open(f"{HERE}/data/rules.json"))
    t = lambda a: torch.from_numpy(np.asarray(a)).to(dev)
    D = dict(R=R, x=t(w["new_x"]).flatten(2), y=t(w["new_y"]).flatten(2), sel=t(w["new_sel"]).flatten(2), rule=t(w["new_rule"]),
             qx=t(q["x"]).flatten(3), qy=t(q["y"]).flatten(4), qs=t(q["sel"]).flatten(4), qr=q["rules"], qt=t(q["type"]))
    D["which"] = t(np.array([r["which"] for r in R["rules"]]))[D["rule"]]; D["do"] = t(np.array([r["do"] for r in R["rules"]]))[D["rule"]]
    D["held"] = t(np.array([r["held"] for r in R["rules"]]))[D["rule"]]
    return D


def by(f, n, size=1500): return torch.cat([f(slice(i, min(i + size, n))) for i in range(0, n, size)])


def rules_mark(M, D):
    n = len(D["x"]); c = by(lambda s: M.read(D["x"][s, :3], D["y"][s, :3]), n)
    ok = by(lambda s: (M.carry(c[s], D["x"][s, 3]) == D["y"][s, 3]).all(-1), n)
    p = D["which"] >= 0; h = D["held"]
    return dict(trained=ok[p & ~h].float().mean().item(), private=ok[~p].float().mean().item(), never=ok[h].float().mean().item()), c, ok


def squares_read(M, D):
    """programs of the four rules on both sets of grids (Q, 2, 4, k), and whether each answers the asked grid of its own set"""
    Q = len(D["qx"]); X = D["qx"][:, :, None].expand(-1, -1, 4, -1, -1).reshape(Q * 8, 4, 100); Y = D["qy"].transpose(2, 3).reshape(Q * 8, 4, 100)
    c = by(lambda s: M.read(X[s, :3], Y[s, :3]), Q * 8)
    ok = by(lambda s: (M.carry(c[s], X[s, 3]) == Y[s, 3]).all(-1), Q * 8)
    return c.view(Q, 2, 4, -1), ok.view(Q, 2, 4)


def moved(M, D, c, ok, fixed=None):
    """mark 2 and 3b. Order of the rules in a square: w1d1, w1d2, w2d1, w2d2."""
    Q = len(c); x, y = D["qx"][:, 0, 3], D["qy"][:, 0, 3]; typ = D["qt"]; out = {}
    gen = torch.Generator().manual_seed(0); other = torch.randperm(Q, generator=gen).to(x.device)
    def right(p, want): return by(lambda s: (M.carry(p[s], x[s]) == y[s, want]).all(-1), Q)
    for part, a, b, want in (("which", 1, 3, 2), ("do", 2, 3, 1)):
        for corner in (("trained", (typ != 3)), ("never", typ == 3)):
            # never: the wanted corner is w2d2, so host and donor are turned round: host w1d2 gets w2 from (w1d1, w2d1); host w2d1 gets d2 from (w1d1, w1d2)
            if corner[0] == "never": h, a_, b_, w = (1, 0, 2, 3) if part == "which" else (2, 0, 1, 3)
            else: h, a_, b_, w = 0, a, b, want
            host, d1, d2 = c[:, 0, h], c[:, 1, a_], c[:, 1, b_]
            diff = d1 != d2
            if fixed is not None: diff = torch.zeros_like(diff); diff[:, fixed[part]] = True
            p = torch.where(diff, d2, host); wrong = torch.where(diff, c[other, 1, b_], host)
            r, rh, rd, rw, whole = right(p, w), right(host, w), right(d2, w), right(wrong, w), right(c[:, 1, w], w)
            rows = {"trained": {"which": {"which": typ == 0}, "do": {"do": typ == 0, "colour": typ == 1, "direction": typ == 2}}[part], "never": {part + "_never": typ == 3}}[corner[0]]
            need = ok[:, 0].all(1) if corner[0] == "trained" else ok[:, 0, :3].all(1)
            need = need & ok[:, 1, a_] & ok[:, 1, b_] & ~rh & ~rd
            for name, t in rows.items():
                k = t & need; f = lambda v, m: round(100 * v[m].float().mean().item(), 1) if m.any() else None
                out[name] = dict(moved=f(r, k), wrong=f(rw, k), whole=f(whole, k), n=int(k.sum()), all_squares=f(r, t), places=round(diff[k].float().sum(1).mean().item(), 2) if k.any() else None)
    return out


def likeness(c, D):
    """SAME THINGS / SAME DOING on squares of type 0: H program of rule a against D program of rule b, codes in common at the same place"""
    t = D["qt"] == 0; h, d = c[t, 0], c[t, 1]
    s = lambda a, b: (h[:, a] == d[:, b]).float().mean().item()
    same = np.mean([s(i, i) for i in range(4)]); none = np.mean([s(0, 3), s(3, 0), s(1, 2), s(2, 1)])
    th = np.mean([s(0, 1), s(1, 0), s(2, 3), s(3, 2)]); do = np.mean([s(0, 2), s(2, 0), s(1, 3), s(3, 1)])
    g = lambda v: round(100 * (v - none) / max(same - none, 1e-6), 1)
    return dict(same_things=g(th), same_doing=g(do), one_rule=round(100 * same, 1), nothing=round(100 * none, 1))


def short(M, D):
    M.eval(); r, _, _ = rules_mark(M, D); c, ok = squares_read(M, D); m = moved(M, D, c, ok)
    M.train(); return dict(rules={k: round(100 * v, 1) for k, v in r.items()}, moved=m, like=likeness(c, D), codes_used=int(c.unique().numel()))


def line(r):
    f = lambda k: f"{r['moved'][k]['moved']}/{r['moved'][k]['wrong']}({r['moved'][k]['n']})"
    return (f"trained {r['rules']['trained']} private {r['rules']['private']} never {r['rules']['never']} | which {f('which')} do {f('do')} colour {f('colour')} dir {f('direction')} "
            f"| never-built which {f('which_never')} do {f('do_never')} | same things {r['like']['same_things']} doing {r['like']['same_doing']} rule {r['like']['one_rule']} | codes {r['codes_used']}")
