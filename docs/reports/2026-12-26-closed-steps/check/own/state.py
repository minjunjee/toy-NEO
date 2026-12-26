"""What the first step really leaves, and which codes are really shared.   python -B state.py <weights.pt> <tag>   -> marks/<tag>_state.json   (arms with marks; third argument: folder of the world)"""
import json, os, sys, numpy as np, torch
from ownnet import Net, parts
from ownrules import *
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 8))); path, tag = sys.argv[1:3]; WD = sys.argv[3] if len(sys.argv) > 3 else "../same_world"; FIRST = "same_world" in WD; N = Net(path); rng = np.random.default_rng(3); pc = lambda v: None if len(v) == 0 else round(100 * float(np.mean(v)), 1)
w = dict(np.load(f"{WD}/data/world.npz")); J = json.load(open(f"{WD}/data/rules.json")); R, DO = J["rules"], J["do"]; T = lambda a: torch.from_numpy(np.asarray(a).astype(np.int64))
rule = w["new_rule"]; wh = np.array([R[i]["which"] for i in rule]); de = np.array([R[i]["do"] for i in rule]); held = np.array([R[i]["held"] for i in rule]); kd = np.array([J["kinds"].index(J["kind"][d]) if d >= 0 else -1 for d in de])
x, y = T(w["new_x"]).flatten(2), T(w["new_y"]).flatten(2); C = parts(lambda s: N.read(x[s, :3], y[s, :3]), len(x)); c = C.numpy(); out = dict(run=tag); t = (wh >= 0) & ~held
# 1. how often two tasks on other grids read the same code at a place
i, j = np.triu_indices(len(x), 1); k = t[i] & t[j]; i, j = i[k], j[k]; same = c[i] == c[j]
cls = {"one rule": rule[i] == rule[j], "same which, other kind of doing": (wh[i] == wh[j]) & (kd[i] != kd[j]), "same doing, other which": (wh[i] != wh[j]) & (de[i] == de[j]), "nothing in common": (wh[i] != wh[j]) & (kd[i] != kd[j])}
out["same_code"] = {n: [pc(same[m, p]) for p in range(c.shape[1])] for n, m in cls.items()}
# 2. the best code of every word, chosen on the first two asked... shown grids 0,1,2 of its tasks, judged on grids 3,4
def after1(code, gx):
    def f(s): return torch.stack(N.step(gx[s], torch.zeros_like(gx[s], dtype=torch.bool), code[s], 0), 1).long()
    return parts(f, len(gx))
sel = torch.from_numpy(w["new_sel"].reshape(len(x), 5, -1))
exact = lambda m, g, s: ((m == s) | (g == 0) | (g == 10)).all(-1)
pool = np.unique(c[t | (wh < 0), 0]); best = {}
for v in range(18):
    a = np.nonzero(t & (wh == v))[0]; a = rng.choice(a, min(len(a), 12), replace=False); gx, gs = x[a][:, :3].flatten(0, 1), sel[a][:, :3].flatten(0, 1); vx, vs = x[a][:, 3:].flatten(0, 1), sel[a][:, 3:].flatten(0, 1)
    P = T(pool); r = after1(P.repeat_interleave(len(gx)), gx.repeat(len(P), 1)); e = exact(r[:, 1].bool(), gx.repeat(len(P), 1), gs.repeat(len(P), 1)).view(len(P), -1).float().mean(1); b = int(e.argmax()); q = after1(P[b].repeat(len(vx)), vx)
    best[J["which"][v]] = [int(pool[b]), round(100 * float(e[b]), 1), pc(exact(q[:, 1].bool(), vx, vs).numpy()), pc(c[t & (wh == v), 0] == pool[b])]
out["word: its best code, exact marks % on the grids it was chosen on, on others, share of the word's tasks that read it"] = best
out["words with a code of 90 % on other grids"] = sum(v[2] >= 90 for v in best.values()); out["different codes among them"] = len({v[0] for v in best.values() if v[2] >= 90}); out["words with 90 % and read by half of their tasks"] = sum(v[2] >= 90 and v[3] >= 50 for v in best.values())
# 3. what the marks are when the answer is right, and with the true cells put in
a = np.nonzero(t)[0]; gx, gy, gs = x[a][:, 3:].flatten(0, 1), y[a][:, 3:].flatten(0, 1), sel[a][:, 3:].flatten(0, 1); cc = C[a].repeat_interleave(2, 0); r = after1(cc[:, 0], gx); g1, m1 = r[:, 0], r[:, 1].bool(); go = lambda g, m: parts(lambda s: N.step(g[s], m[s], cc[s, 1], 1)[0], len(g))
ans = (go(g1, m1) == gy).all(-1).numpy(); keep = np.repeat(np.array([DO[d].startswith("keep") for d in de[a]]), 2); thing = (gx != 0) & (gx != 10)
k = dict(chosen=exact(m1, gx, gs).numpy(), others=exact(m1, gx, thing & ~gs).numpy(), none=(~m1.any(-1)).numpy(), all=((m1 == thing).all(-1) & ~(gs == thing).all(-1)).numpy()); k["something else"] = ~(k["chosen"] | k["others"] | k["none"] | k["all"])
true = (go(gx, gs) == gy).all(-1).numpy(); same_picture = (g1 == gx).all(-1).numpy()
out["marks"] = dict(n=len(ans), right=pc(ans), picture_unchanged=pc(same_picture), right_with_true_cells=pc(true), right_answers_that_need_other_marks=pc(~true[ans & ~keep]), share={n: pc(v) for n, v in k.items()}, share_among_right={n: pc(v[ans]) for n, v in k.items()}, right_if={n: pc(ans[v]) for n, v in k.items()})
# 4. two words that choose the same things: how many of these exchanges can change anything at all
if FIRST:
    words = [chosen(*things(g.reshape(10, 10)))[0] for g in gx.numpy()]; own_w = np.repeat(wh[a], 2); ii, dd = [], []
    for n in range(len(gx)):
        for v in range(18):
            if v != own_w[n] and words[n][W[v]] == words[n][W[own_w[n]]]: ii.append(n); dd.append(rng.choice(np.nonzero(own_w == v)[0]))
    ii, dd = np.array(ii), np.array(dd); rb = after1(cc[dd, 0], gx[ii]); sb = parts(lambda s: N.step(rb[s, 0], rb[s, 1].bool(), cc[ii][s, 1], 1)[0], len(ii)); okb = (sb == gy[ii]).all(-1).numpy(); good = ans[ii] & ans[dd] & ~keep[ii]
    diff = ((rb[:, 0] != g1[ii]) | (rb[:, 1].bool() != m1[ii])).any(-1).numpy(); ex = exact(rb[:, 1].bool(), gx[ii], gs[ii]).numpy()
    out["exchange"] = dict(all=int(good.sum()), right_after=pc(okb[good]), borrowed_exact=int((good & ex).sum()), of_these_states_differ=int((good & ex & diff).sum()), changed_among_differing=pc(~okb[good & ex & diff]), right_after_when_states_differ=pc(okb[good & diff]), n_differ=int((good & diff).sum()))

json.dump(out, open(f"marks/{tag}_state.json", "w"), indent=1); print(json.dumps(out, indent=1))
