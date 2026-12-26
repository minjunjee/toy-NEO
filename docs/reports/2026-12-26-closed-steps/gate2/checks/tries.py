"""card: the tries against the first gate's own text and against a brute force written apart. tries.py <old | trial>"""
import sys, os; H = os.path.dirname(os.path.abspath(__file__)); WHO = sys.argv[1]; NB = int(sys.argv[2]); os.environ.update(MIX="1", FIRST="1000"); os.environ.pop("SMOKE", None)
sys.argv = ["gate2.py", "old" if WHO == "old" else "colour", "1", "3000"]; __file__ = H + "/gate2.py"; t = open(__file__).read(); exec(compile(t[:t.rindex('if __name__ == "__main__":')], __file__, "exec"))
torch.cuda.set_per_process_memory_fraction(5.5 * 2**30 / torch.cuda.get_device_properties(0).total_memory); torch.backends.cuda.matmul.allow_tf32 = True
if WHO != "old": ME = H + "/../gate2/old/gate2_colour_trial"
build_all()
c = torch.load(H + "/../gate_half.pt" if WHO == "old" else ME + ".pt", map_location=DEV, weights_only=False); m.load_state_dict(c["model"]); s.load_state_dict(c["steps"], strict=WHO != "old"); s.seen = c["i"]; print(WHO, "updates", c["i"], "colour matrix", [round(float(x), 3) for x in s.mix.detach().square().sum(-1).mean(-1).sqrt()]); del c
if os.environ.get("SAMENAME"): naming = lambda g, k, ask, col, r: (torch.arange(11), np.arange(10))
if os.environ.get("NODROP"):
    for x in m.modules():
        if isinstance(x, torch.nn.Dropout): x.p = 0.0
        if hasattr(x, 'dropout_p'): x.dropout_p = 0.0
print("renamed demonstrations:", not os.environ.get("SAMENAME"), "dropout on:", not os.environ.get("NODROP"))
new_losses = losses; old_text = open(H + "/old_trial.txt").read(); a = old_text.index("def losses("); G1 = globals(); exec(old_text[a:old_text.index("def plain_attention(")].replace("def losses(", "def first_losses("), G1)
s.train(); m.train(); print("dropout in the network:", {type(x).__name__ + str(x.p) for x in m.modules() if isinstance(x, torch.nn.Dropout)})
real = torch.randperm; P = []
def rec(*a, **k): v = real(*a, **k); P.append(v); return v
torch.randperm = rec; EASY = [g for g in D["train"] if one_colour(g)]; r = random.Random(4242)
def keep(): return {k: v.clone() for k, v in s.state_dict().items()}, s.seen
def back(k): s.load_state_dict(k[0]); s.seen = k[1]
def run_(f, b, take, seed, u):
    global TAKE; TAKE = take; k = keep(); P.clear(); torch.manual_seed(seed); TAKEN.clear()
    with torch.no_grad(), amp(): l, v, h, parts = f(b, 6, u)
    back(k); return v, h, [p.clone() for p in P], parts, (TAKEN[0].tolist() if TAKEN else None)
def brute(b, take, perms, u, v, g0):
    """task by task, cell by cell, in plain numbers. The rule as LIMITS.md says it."""
    with amp(): h = s.nearest(v)
    own = h.clone(); use = s.use.clone(); T = b["task"].tolist(); seq = b["seq"].tolist(); cell_task = np.array([T[x] for x in seq]); B = len(h); C = [F.normalize(s.codes[k], dim=-1) for k in range(K)]; col = v[:, :, 32:]; out = own.clone(); info = []
    q = (g0 > 0); fr = ~b["put"]; pr = -2 * min(1, u / .3) * torch.log(use + 1e-4)
    for k in range(K):
        cands = [own[:, k]] + [own[p, k] for p in perms[6 * k:6 * k + 6]]; cost = np.zeros((7, B)); ok = np.zeros((7, B), bool)
        for t, o in enumerate(cands):
            e = torch.cat((torch.stack([C[j][o if j == k else own[:, j]] for j in range(K)], 1), col), -1)[b["task"]]
            with torch.no_grad(), amp():
                if k == 0: z = s.mark(step(b, e, 0))[:, 0].float(); pp = torch.sigmoid(g0.double()); lz = F.logsigmoid(z.double()); ln = F.logsigmoid(-z.double()); cc = pp * (torch.log(pp) - lz) + (1 - pp) * (torch.log1p(-pp) - ln); right = ((z > 0) == q)
                else: z = s.cell(step(b, e, 1, (q & fr).float(), b["x2"])).float() + s.copy * F.one_hot(b["x2"], 10); cc = -(z.double().log_softmax(-1).gather(-1, b["y2"][:, None])[:, 0]); right = z.max(-1).indices == b["y2"]
            cc, right = cc.cpu().numpy(), right.cpu().numpy()
            for i in range(B): cost[t, i] = cc[cell_task == i].sum(); ok[t, i] = right[cell_task == i].all()
        allowed = (cost <= 4) | (ok if take == "right" else False); allowed[0] = True; total = cost + torch.stack([pr[k][o] for o in cands]).cpu().numpy(); total[~allowed] = np.inf; best = total.argmin(0); out[:, k] = torch.stack(cands)[torch.as_tensor(best, device=DEV), torch.arange(B, device=DEV)]; two = np.sort(total, 0); info.append((cost, ok, np.stack([o.cpu().numpy() for o in cands]), total, best, two[1] - two[0]))
    return out, info
S = {(t_, x): [] for t_ in ("cost", "right") for x in ("new", "bad", "near")}; same1 = tot = 0; hi = 0; colour_kept = True; stat = []; F32 = []; TK = {}; F1 = []; worst = 0
for n in range(NB):
    if time.time() - T0 > float(os.environ.get("SECS", 70)): NB = n; break
    NOW[0] = 0 if n % 2 else 5000; b = ready(cuda(batch(picked(r), r, True, True, ask=ASK))); u = .2 if n % 4 < 2 else .6
    k0 = keep()
    with torch.no_grad(), amp(): v0, gg = read(b)
    back(k0); g0 = (gg + 10.0 * b["marks"] - 5.0)
    v, h_old, p_old, *_ = run_(first_losses, b, "cost", n, u)
    with amp(): own = s.nearest(v)
    F32.append((own != s.nearest(v)).float().mean(0).tolist())
    res = {}
    for take in ("cost", "right"):
        v2, h, p, parts, tk = run_(new_losses, b, take, n, u); assert all(torch.equal(x, y) for x, y in zip(p, p_old)) and torch.allclose(v2, v, atol=1e-3); hi = max(hi, int(h.max())); res[take] = h; F1.append(torch.isfinite(parts).all().item())
        if take == "cost": same1 += int((h == h_old).sum()); tot += h.numel()
        w, info = brute(b, take, p, u, v2, g0); S[take, "new"].append((h != own).float().mean(0).tolist()); d = (w != h).cpu().numpy(); S[take, "bad"].append(d.sum(0)); S[take, "near"].append([info[k][5][d[:, k]].max() if d[:, k].any() else 0 for k in range(K)])
        TK.setdefault((take, n % 2, u), []).append(tk)
        if tk: worst = max(worst, abs(np.array(tk) - np.array((h != own).float().mean(0).tolist())).max())
        for k in range(K):
            cost, ok, o, total, best, _ = info[k]; other = o != o[0]
            for i in range(cost.shape[1]):
                c_ = [t_ for t_ in range(1, 7) if other[t_, i]]; stat.append((take, n % 2, k, u, cost[0, i], ok[0, i], any(ok[t_, i] for t_ in c_), any(cost[t_, i] <= 4 for t_ in c_), o[best[i], i] != o[0, i], cost[best[i], i], len(c_)))
print("TAKE=cost, chosen codes equal to the first gate's losses():", same1, "of", tot); print("highest code index in training", hi, "| logged share right within", worst, "| losses finite", all(F1))
for take in ("cost", "right"): print("TAKE=" + take, "| another code taken, %", (100 * np.mean(S[take, "new"], 0)).round(2).tolist(), "| choices that differ from the brute force", np.sum(S[take, "bad"], 0).tolist(), "of", NB * 24, "each; largest gap there between the best two", np.max(S[take, "near"], 0).round(4).tolist())
print("own code in half precision is another than in full, % of tasks", (100 * np.mean(F32, 0)).round(1).tolist()); print("logged TAKEN, % (place 1, place 2):", {k: (100 * np.mean(v, 0)).round(1).tolist() for k, v in sorted(TK.items())}, "| all", {q: (100 * np.mean([x for k, v in TK.items() if k[0] == q for x in v], 0)).round(1).tolist() for q in ("cost", "right")})
for ez in (0, 1):
    for k in (0, 1):
        for take in ("cost", "right"):
            z = [x for x in stat if x[0] == take and x[1] == ez and x[2] == k]; print("half easy" if ez else "all tasks", "| place", k, take, "| tasks", len(z), "own cost median", round(float(np.median([x[4] for x in z])), 1), "own all right %", round(100 * np.mean([x[5] for x in z]), 1), "| some tried other code all right %", round(100 * np.mean([x[6] for x in z]), 1), "under 4 %", round(100 * np.mean([x[7] for x in z]), 1), "| taken %", round(100 * np.mean([x[8] for x in z]), 1), "u .2/.6", [round(100 * np.mean([x[8] for x in z if x[3] == uu]), 1) for uu in (.2, .6) if any(x[3] == uu for x in z)], "| median cost of the taken", round(float(np.median([x[9] for x in z if x[8]] or [0])), 1))
print("seconds", round(time.time() - T0), "peak GiB", round(torch.cuda.max_memory_reserved() / 2**30, 2))
