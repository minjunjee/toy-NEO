"""what (c) of threshold_table.py gives when the numbers of step 1 know nothing: a thing drawn at random; and fixed guesses that read no code at all"""
import pickle, glob, os, sys, numpy as np
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); from rule import things
for net in ("paste", "half"):
    T = {}; [T.update(pickle.load(open(f, "rb"))) for f in glob.glob(f"{H}/logs/threshold_{net}_*.pkl")]; K = sorted(T); R = {n: [] for n in ("one thing at random", "largest thing", "smallest thing", "marks of another task's numbers, same way", "(c)")}; g = np.random.default_rng(0); paired = []; ones = 0
    for k in K:
        u, t, x, sh = T[k]; u, t, x = u.reshape(sh), t.reshape(sh), x.reshape(sh); lab, n = things(x, np.bincount(x.ravel(), minlength=10).argmax())
        if not n: [R[q].append(0.) for q in R if q[0] != "m"]; continue
        hit = np.array([((lab == i) == t).all() for i in range(1, n + 1)]); size = np.array([(lab == i).sum() for i in range(1, n + 1)]); ones += hit.any()
        z = np.array([u[lab == i].mean() for i in range(1, n + 1)]); on = z > 0
        R["one thing at random"].append(hit.mean()); R["largest thing"].append(float(hit[size.argmax()])); R["smallest thing"].append(float(hit[size.argmin()]))
        sh_ = [np.mean([(np.isin(lab, np.nonzero((q := g.permutation(z)) > 0 if on.any() else q == q.max())[0] + 1) == t).all() for _ in range(40)])]; R["marks of another task's numbers, same way"].append(sh_[0])
        if not on.any(): on[z.argmax()] = True
        R["(c)"].append(float((np.isin(lab, np.nonzero(on)[0] + 1) == t).all()))
    R["same numbers dealt out to the things at random"] = R.pop("marks of another task's numbers, same way"); print(net, "pictures where the marks are exactly one thing:", ones, "of", len(K)); [print("   ", n, round(100 * float(np.mean(v)), 1), "%") for n, v in R.items()]
    a, b = np.array(R["(c)"]), np.array(R["same numbers dealt out to the things at random"]); d = a[:len(b)] - b if len(a) == len(b) else None
    if d is not None: print("    (c) less dealt at random:", round(100 * d.mean(), 1), "+-", round(100 * d.std() / len(d) ** .5, 1))
