import pickle, glob, os, sys, numpy as np
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); from rule import things
for net in sys.argv[1:]:
    T = {}; [T.update(pickle.load(open(f, "rb"))) for f in glob.glob(f"{H}/logs/threshold_{net}_*.pkl")]; K = sorted(T); same = all(T[k][2].size == np.prod(T[k][3]) for k in K)
    at = lambda t, ks: 100 * np.mean([((T[k][0] > t) == T[k][1]).all() for k in ks])  # noqa: E731
    A, B = [k for k in K if k < 200], [k for k in K if k >= 200]; grid = np.arange(-6, 3.01, .25); best = max(grid, key=lambda t: at(t, A))
    def whole(k, floor=True):
        u, t, x, sh = T[k]; u, t, x = u.reshape(sh), t.reshape(sh), x.reshape(sh); lab, n = things(x, np.bincount(x.ravel(), minlength=10).argmax())
        if not n: return (u > 0) == t
        z = np.array([u[lab == i].mean() for i in range(1, n + 1)]); on = z > 0
        if floor and not on.any(): on[z.argmax()] = True
        return np.isin(lab, np.nonzero(on)[0] + 1) == t
    print(net, len(K), "sizes fit", same, "| nothing marked", round(100 * np.mean([not (T[k][0] > 0).any() for k in K]), 1), "| (a) over 0: first/last 200:", round(at(0, A), 1), round(at(0, B), 1), "| (b) threshold", best, "first/last:", round(at(best, A), 1), round(at(best, B), 1),
          "| (c) whole things, at least one: first/last:", *(round(100 * np.mean([whole(k).all() for k in q]), 1) for q in (A, B)), "| whole things, none allowed:", *(round(100 * np.mean([whole(k, False).all() for k in q]), 1) for q in (A, B)))
    auc = []
    for k in K:
        u, t = T[k][0], T[k][1]; x = T[k][2] != np.bincount(T[k][2], minlength=10).argmax(); p, q = u[t & x], u[~t & x]
        if len(p) and len(q): auc.append((p[:, None] > q[None]).mean() + .5 * (p[:, None] == q[None]).mean())
    print("   a marked cell stands above an unmarked cell of a thing in the same picture:", round(100 * np.mean(auc), 1), "% (50 = chance) in", len(auc), "pictures; all marked above all unmarked:", round(100 * np.mean([a == 1 for a in auc]), 1), "%")
