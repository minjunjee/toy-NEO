"""Does the second step do its deed on exactly what is marked, whatever is marked?   python -B message.py <weights.pt> <tag>
For every deed: its commonest second code (among known tasks of parts) gets the true picture and marks that we draw: the cells of ANY of the 18 choices. Right = the deed done on the marked things.
If a mark pattern is a private message, some choices fail with some deeds although the marks are plain; and what comes out is another rule."""
import json, os, sys, numpy as np, torch
from collections import Counter
from ownnet import Net, parts
from ownrules import *
sys.path.insert(0, "../same_world"); import world
torch.set_num_threads(8); path, tag = sys.argv[1:3]; N = Net(path); w = dict(np.load("../same_world/data/world.npz")); J = json.load(open("../same_world/data/rules.json")); R, DO = J["rules"], J["do"]
T = lambda a: torch.from_numpy(np.asarray(a).astype(np.int64)); x, y = T(w["new_x"]).flatten(2), T(w["new_y"]).flatten(2); rule = w["new_rule"]; wh = np.array([R[i]["which"] for i in rule]); de = np.array([R[i]["do"] for i in rule]); held = np.array([R[i]["held"] for i in rule])
C = parts(lambda s: N.read(x[s, :3], y[s, :3]), len(x)).numpy(); known = {(r["which"], r["do"]) for r in R if r["which"] >= 0 and not r["held"]}
rng = np.random.default_rng(11); grids = []
while len(grids) < 250:
    n, th = world.scene(rng)
    if len(th) >= 3: grids.append(world.draw(n, th).astype(int))
info = []
for g in grids: n, th = things(g); ch, a = chosen(n, th); info.append((n, th, ch, a))
rows = []                                                                        # deed, choice, known?, right as marked, right as "with a hole"
G, M, Cc, want, holes, key = [], [], [], [], [], []
for d in range(len(DO)):
    code = Counter(C[(de == d) & ~held, 1]).most_common(1)[0][0]
    for v in range(18):
        k = 0
        for g, (n, th, ch, a) in zip(grids, info):
            s = ch[W[v]]
            if s is None or k >= 12: continue
            o = do(g, n, th, a, s, DO[d])
            if (o == g).all(): continue
            k += 1; m = np.zeros((S, S), bool)
            for t in s:
                for c in th[t][0]: m[c] = True
            h = ch["those with a hole"]; G.append(g.ravel()); M.append(m.ravel()); Cc.append(code); want.append(o.ravel()); holes.append(do(g, n, th, a, h, DO[d]).ravel() if h is not None and h != s else np.full(100, -1)); key.append((d, v))
G, M, Cc, want, holes, key = T(G), torch.from_numpy(np.array(M)), T(Cc), np.array(want), np.array(holes), np.array(key)
o = parts(lambda s: N.step(G[s], M[s], Cc[s], 1)[0], len(G)).numpy(); ok = (o == want).all(1); hk = (o == holes).all(1); kn = np.array([(int(v), int(d)) in known for d, v in key]); keep = np.array([DO[d].startswith("keep") for d, _ in key]); pc = lambda v: round(100 * float(np.mean(v)), 1) if len(v) else None
out = dict(run=tag, n=len(ok), right_on_known_pairs=pc(ok[kn & ~keep]), right_on_never_met_pairs=pc(ok[~kn & ~keep]))
ev = key[:, 1] == 0; out["every thing marked"] = {("known" if a else "never met"): dict(n=int((ev & (kn == a) & ~keep).sum()), deed_on_all=pc(ok[ev & (kn == a) & ~keep]), deed_on_those_with_a_hole_only=pc(hk[ev & (kn == a) & ~keep & (holes[:, 0] >= 0)])) for a in (True, False)}
out["every thing marked, by kind of deed: all / hole only"] = {k: (pc(ok[ev & (np.array([DO[d].split()[0] for d, _ in key]) == k)]), pc(hk[ev & (np.array([DO[d].split()[0] for d, _ in key]) == k) & (holes[:, 0] >= 0)])) for k in J["kinds"]}
out["never met pairs, by marked choice"] = {W[v]: pc(ok[(key[:, 1] == v) & ~kn & ~keep]) for v in range(18)}
json.dump(out, open(f"marks/{tag}_message.json", "w"), indent=1); print(json.dumps(out))
