"""The same count as concepts.py at every epoch kept in cause/out, and for the files out/unseen-*. Prints, codes in common of 6: one task (its two demonstrations), same concept word, any two tasks, and the ratio (word - any) / (task - any)."""
import runpy, io, contextlib, glob, re, sys
import numpy as np
from pathlib import Path
N = Path(__file__).resolve().parent
src = (N / "concepts.py").read_text().split("for run in (")[0]
with contextlib.redirect_stdout(io.StringIO()): exec(src.replace("Path(__file__)", f"Path('{N}/concepts.py')"))
def row(name, u, right):
    k = 512 if u.max() < 512 else 2048
    def com(a, b, size=2048):
        out = np.zeros(len(a), int)
        for i in range(0, len(a), 20000): x, y = a[i:i + 20000], b[i:i + 20000]; out[i:i + 20000] = [len(p) - len(set()) if False else sum(min(p.count(v), q.count(v)) for v in set(p)) for p, q in zip(x.tolist(), y.tolist())]
        return out
    a, b = u[:, 0], u[:, 1]; same = com(a, b); word = np.array([com(a[p[:, 0]], a[p[:, 1]]).mean() for p in WP]); anyt = com(a[RP[:, 0]], a[RP[:, 1]]).mean(); d = word - anyt; bo = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(1000)]
    print(f"{name:58} right {100 * right.mean():5.2f}%  one task {same.mean():.2f}  same word {word.mean():.3f}  any {anyt:.3f}  word less any {d.mean():.3f} [{np.percentile(bo, 2.5):.3f}, {np.percentile(bo, 97.5):.3f}]  share of what one task has {100 * d.mean() / (same.mean() - anyt):.1f}%  codes used {len(np.unique(a))}", flush=True)
if __name__ == "__main__":
    for f in [] if len(sys.argv) > 1 else sorted(glob.glob(str(C / "out/neo_on_arc_rearc*.npz")), key=lambda f: (re.sub(r"-e\d+.npz", "", f), int(re.search(r"-e(\d+)", f)[1]))):
        z = np.load(f); row(Path(f).stem, z["codes"].astype(int)[idx], (z["wrong"] == 0)[idx])
    for f in sorted(glob.glob(str(N / "out/unseen-*.npz"))): z = np.load(f); row(Path(f).stem, z["codes"].astype(int), z["right"])
