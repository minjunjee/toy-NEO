import json, sys, numpy as np, torch
from collections import Counter
from ownnet import Net, parts
torch.set_num_threads(8); w = dict(np.load("../same_world/data/world.npz")); J = json.load(open("../same_world/data/rules.json")); R, DO = J["rules"], J["do"]; T = lambda a: torch.from_numpy(np.asarray(a).astype(np.int64))
x, y = T(w["new_x"]).flatten(2), T(w["new_y"]).flatten(2); sel = torch.from_numpy(w["new_sel"].reshape(len(x), 5, 100)); rule = w["new_rule"]
for p in sys.argv[1:]:
    N = Net(p); print(p.split("/")[-1])
    a = np.array([i for i in range(len(x)) if not R[rule[i]]["held"] and R[rule[i]]["which"] == 3 and not DO[R[rule[i]]["do"]].startswith("keep")]); c = N.read(x[a, :3], y[a, :3]); g = x[a, 3]; st = []; o = N.carry(c, g, states=st); ok = (o == y[a, 3]).all(1).numpy(); m = st[0][1]; th = (g > 0) & (g < 10)
    allm = ((m == th).all(1) & ~(sel[a, 3] == th).all(1)).numpy(); kind = np.array([DO[R[rule[i]]["do"]].split()[0] for i in a])
    for k in np.unique(kind): z = kind == k; print("  those with a hole:", k, "tasks", z.sum(), "| everything marked though only some are chosen", allm[z].sum(), "of these right", ok[z & allm].sum(), "| exactly the chosen marked", (m == sel[a, 3]).all(1).numpy()[z].sum(), "| right in all", ok[z].sum())
    # all rules of parts: right answers reached from "everything marked" though the word chooses less
    a = np.array([i for i in range(len(x)) if not R[rule[i]]["held"] and R[rule[i]]["which"] >= 0 and not DO[R[rule[i]]["do"]].startswith("keep")]); c = N.read(x[a, :3], y[a, :3]); g = x[a, 3]; st = []; ok = (N.carry(c, g, states=st) == y[a, 3]).all(1).numpy(); m = st[0][1]; th = (g > 0) & (g < 10); allm = ((m == th).all(1) & ~(sel[a, 3] == th).all(1)).numpy(); none = (~m.any(1)).numpy()
    print("  right answers", ok.sum(), "of which from a state that marks everything (word chooses less)", (ok & allm).sum(), "nothing marked", (ok & none).sum(), "by word", Counter(J["which"][R[rule[a[i]]]["which"]] for i in np.nonzero(ok & allm)[0]).most_common(4))
