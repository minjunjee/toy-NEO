"""Do the words of some tasks write the others? Random splits, and whole groups of related tasks left out."""
import sys
from progs import *
import collections, random, statistics as st
def groups(W, n=40):
    """related tasks: joined by how alike their programs are (shares of words and of word pairs), average linkage"""
    import numpy as np
    ks = sorted(W); vocab = sorted({w for v in W.values() for w in v}); ix = {w: i for i, w in enumerate(vocab)}
    X = np.zeros((len(ks), len(vocab)))
    for i, k in enumerate(ks):
        for w, c in W[k].items(): X[i, ix[w]] = 1 + np.log(c)
    X *= np.log(len(ks) / (X > 0).sum(0)); X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-9
    D = X @ X.T; np.fill_diagonal(D, -9); size = np.ones(len(ks)); lab = np.arange(len(ks)); alive = np.ones(len(ks), bool)
    while alive.sum() > n:                       # average linkage by hand
        i, j = np.unravel_index(D.argmax(), D.shape); i, j = min(i, j), max(i, j)
        D[i] = (D[i] * size[i] + D[j] * size[j]) / (size[i] + size[j]); D[:, i] = D[i]; D[i, i] = -9; D[j] = -9; D[:, j] = -9
        D[~alive] = -9; D[:, ~alive] = -9; size[i] += size[j]; alive[j] = False; lab[lab == j] = i
    return dict(zip(ks, lab.tolist()))
def cover(W, splits=200, G=None):
    ks = sorted(W); rng = random.Random(0); a, b = [], []
    for _ in range(splits):
        rng.shuffle(ks); have = {w for k in ks[100:] for w in W[k]}
        a.append(sum(set(W[k]) <= have for k in ks[:100]) / 100); b.append(sum(c for k in ks[:100] for w, c in W[k].items() if w in have) / sum(sum(W[k].values()) for k in ks[:100]))
    n = collections.Counter(); [n.update(set(w)) for w in W.values()]
    out = dict(steps=100 * st.mean(b), tasks=100 * st.mean(a), one_out=100 * sum(all(n[w] > 1 for w in W[k]) for k in ks) / len(ks), rare=sorted(w for w, v in n.items() if v <= 4), least=min(n.values()))
    if G:
        done = 0; worst = []
        for g in set(G.values()):
            have = {w for k in ks if G[k] != g for w in W[k]}; m = [k for k in ks if G[k] == g]; d = sum(set(W[k]) <= have for k in m); done += d
            if d < len(m): worst.append((len(m), d, sorted({w for k in m for w in W[k]} - have)))
        out['groups'] = 100 * done / len(ks); out['worst'] = worst
    return out
if __name__ == '__main__':
    log = pickle.load(open(HERE + f'/curve_{sys.argv[1]}.pkl', 'rb')); W0 = log[0][-1]
    # bigrams for the grouping are not in the log: words only
    for n in (20, 40):
        G = groups(W0, n); z = collections.Counter(G.values()); print('groups', n, 'sizes', sorted(z.values(), reverse=True)[:12])
        for i, (note, nw, tot, med, p90, W) in enumerate(log):
            if i in (0, 1, 2, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50) or i == len(log) - 1:
                c = cover(W, 200, G); print(f"{nw:3d} words total {tot} median {med} p90 {p90} | unseen steps {c['steps']:.2f} tasks {c['tasks']:.2f} | one task left out {c['one_out']:.1f} | whole groups left out {c['groups']:.1f} {c['worst'][:4]} | words in 4 or fewer tasks {c['rare']}")
