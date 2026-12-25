"""Which places hold what? Squares of marks.py: how often two hand-made tasks have the same code at place 1..6 when only the colour, only which-and-where, .. is the same. And the never-trained tasks right, split by whether one known operation explains the task"""
import sys
from hand import *
import json
SQ = json.load(open(H / "squares.json")); S = {i for i, v in pickle.load(open(H / "solved.pkl", "rb")).items() if v}
for run in sys.argv[1:]:
    d = pickle.load(open(H / f"out/marks-{run}.pkl", "rb")); got = d["got"]; print(run)
    r = np.array([got["real", i][2] for i in range(2721)]); a = np.array([i in S for i in range(2721)]); print(f"   never-trained tasks right: one known operation explains it {100 * r[a].mean():.1f}% of {a.sum()}, none does {100 * r[~a].mean():.1f}% of {(~a).sum()}")
    for part in ("colour", "deed"):
        rows = {k: [] for k in ("one task", "same rule", "same R only", "same C only", "nothing")}; f = lambda x, y, own=False: (x[:, None] == y[None])[~np.eye(4, dtype=bool)].mean(0) if own else (x[:, None] == y[None]).mean((0, 1))
        for s in SQ:
            if s["part"] != part: continue
            g = lambda w, c: got["hand", s[w], s["ops"][c]][1]
            rows["one task"].append(f(g("host", "11"), g("host", "11"), True)); rows["same rule"].append(f(g("host", "12"), g("donor", "12"))); rows["same R only"].append(f(g("host", "11"), g("donor", "12"))); rows["same C only"].append(f(g("host", "11"), g("donor", "21"))); rows["nothing"].append(f(g("host", "11"), g("donor", "22")))
        print("  ", part, "squares, same code at place 1..6 in %:", {k: (100 * np.mean(v, 0)).round().astype(int).tolist() for k, v in rows.items()})
