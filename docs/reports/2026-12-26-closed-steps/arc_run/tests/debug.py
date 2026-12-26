import sys, pickle, time; sys.path[:0] = ["tests", "tree/src"]
import numpy as np, torch; torch.set_num_threads(16)
import cpu, list_steps, list_search as S
L = list_steps.load("weights/as_run_half_1416.pt", device="cpu"); G = pickle.load(open("marks/data/gate_held.pkl", "rb"))["tasks"][:200]
small = sorted(G, key=lambda t: sum(x.size for x, _, _ in t[1][:4]))[:24]; g = [v for _, v in small]
h = L.read([[(x, y) for x, y, _ in v[:3]] for v in g]); t0 = time.time()
jobs = [(j, i) for j in range(len(g)) for i in range(4)]; b = L.asked([g[j][i][0] for j, i in jobs], [[y.shape for _, y, _ in g[j][:3]] for j, _ in jobs]); m = L.flat(b, [g[j][i][2] for j, i in jobs]); y = L.flat(b, [g[j][i][1] for j, i in jobs]).long()
hh = h[[j for j, _ in jobs]]; a = L.step1(hh[:, 0], b) > 0; o = L.step2(hh[:, 1], b, a).argmax(-1); r = L.step2(hh[:, 1], b, m).argmax(-1)
f = lambda w: (L.per(b, w) == 0).view(-1, 4).int().tolist()
print(time.time() - t0, "s"); [print(j, small[j][0], h[j].tolist(), "marks", p, "two steps", q, "over rule", s) for j, (p, q, s) in enumerate(zip(f(a != m), f(o != y), f(r != y)))]
T = {t: dict(train=[(x, y) for x, y, _ in v[:3]], test=[v[3][0]]) for t, v in small[:12]}; s = S.Search(L, T); t0 = time.time(); found = s.run(); print(time.time() - t0, "s")
for j, (t, v) in enumerate(found.items()): print(j, t, {k: v[k] for k in ("marks_repeated", "sets_tried", "lists_that_repeat_all", "holds")}, v["lists"][:1], "codes", s.codes[j][:5], "wrong", s.wrong[j][:3].tolist(), "second", [(l[1], l[2].astype(int).tolist()) for l in s.lists[j][:3]])
