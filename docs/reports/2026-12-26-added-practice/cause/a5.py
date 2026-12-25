"""Programs: codes in use, how alike the programs of two demonstrations of one task are; upright view."""
from an import *
def programs(z):
    """task -> list of the programs of its demonstrations (upright): evaluation tasks from `one`, training tasks from `new`, others from `few`"""
    ev, tr = collections.defaultdict(dict), {}
    for n, k in enumerate(KEY):
        if k[0] == "one": ev[k[1]][k[3]] = z["codes"][n, 0]
        elif k[0] == "new" and k[2] == 0: tr[k[1]] = [c for c in z["codes"][n] if c[0] >= 0]
    return {t: [v[i] for i in sorted(v)] for t, v in ev.items()}, tr
def spread(codes): n = np.bincount(np.concatenate([np.ravel(c) for c in codes]), minlength=512) / sum(np.size(c) for c in codes); n = n[n > 0]; return float(np.exp(-(n * np.log(n)).sum()))
def alike(ps):
    a = np.stack(ps); i, j = np.triu_indices(len(a), 1); return (a[i] == a[j]).mean(), (a[i] == a[j]).all(1).mean()
if __name__ == "__main__":
    print("codes used evenly by the programs of evaluation / training tasks | two demonstrations of one task: places with the same code %, whole program the same %")
    for r in FULL:
        for e in (50, 100, 130, 131, 150, 200, 250, 300, 330):
            z = load(r, e)
            if z is None or z["codes"].max() < 0: continue
            ev, tr = programs(z); a = np.array([alike(v) for v in ev.values()]); b = np.array([alike(v) for v in tr.values() if len(v) > 1])
            other = np.concatenate([v[:1] for v in ev.values()]); rnd = (other[:, None] == other[None]).mean(2)[np.triu_indices(len(other), 1)].mean()
            print(f"{r:10} e{e:3}  evenly {spread(ev.values()):4.0f} / {spread(tr.values()):4.0f} | evaluation {100*a[:,0].mean():.1f} {100*a[:,1].mean():.1f}  training {100*b[:,0].mean():.1f} {100*b[:,1].mean():.1f} | two different evaluation tasks {100*rnd:.1f}")
    for r in list(FULL)[1:]:
        z, p = load(r, 330), load("plain", 330)
        if z and p and z["codes"].max() > 0:
            a, b = programs(z)[0], programs(p)[0]; print(r, "less plain, e330: places alike", show(np.array([alike(a[t])[0] - alike(b[t])[0] for t in a])), " whole", show(np.array([alike(a[t])[1] - alike(b[t])[1] for t in a])))
