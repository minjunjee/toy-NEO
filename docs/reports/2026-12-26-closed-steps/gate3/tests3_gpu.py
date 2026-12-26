"""tests3_gpu.py <gate2 | off | sizes | time | go> [few | colour]   On the card, about a minute each, at most 7 GiB. The questions come from the loaders themselves.
gate2   gate2.py, its first 8 updates (the last 3 with tries) on 8 batches of its own loader -> logs/first8.pkl; called again it says how exact the card is
off     gate3.py with PRACTICE=0: must give the same losses
sizes   how large the gradient of every part of the loss is in the network, on 3 batches with practised tasks: at the start and after 40 updates, or in the network NET. For WEIGHT
time    an update without and with practised tasks, by turns
go      gate3.py with practice: 30 updates, saved, two more; a new network from the file, the same two"""
import sys, os, pickle; WHO, ARM_ = sys.argv[1], (sys.argv + ["few"])[2]; H = os.path.dirname(os.path.abspath(__file__)); os.environ.update(TAKE="right", FIRST="1000", MIX="1"); os.environ["PRACTICE"] = "0" if WHO == "off" else "8"; NAMES_ = None; FILE = H + f"/logs/first8_{ARM_}.pkl"
def head(p): t = open(p).read(); return compile(t[:t.rindex('if __name__ == "__main__":')], p, "exec")
f_ = "gate2.py" if WHO == "gate2" else "gate3.py"; sys.argv = [f_, ARM_, "1", "3000"]; __file__ = H + "/" + f_; exec(head(__file__)); torch.cuda.set_per_process_memory_fraction(7 * 2**30 / torch.cuda.get_device_properties(0).total_memory); torch.backends.cuda.matmul.allow_tf32 = True
EASY = pickle.load(open(H + "/logs/easy.pkl", "rb"))
def questions(n):
    class Got(list):
        def put(s, x, timeout=None): s.append(x)
        def is_set(s): return len(s) >= n
    q = Got(); loader(100, q, q); torch.set_num_threads(4); return list(q)
def fresh(): return torch.optim.AdamW(groups(), weight_decay=0.01, fused=True)
def update(b, i, tries, u=.2):
    torch.manual_seed(i); b = ready(cuda(pickle.loads(b)))
    for g, l in zip(opt.param_groups, (2e-4, 1e-3)): g["lr"] = l * min(1, (i + 1) / 60)
    with amp(): l, v, h, parts = losses(b, tries, u)
    l.backward(); torch.nn.utils.clip_grad_norm_([*m.parameters(), *s.parameters()], 1.0); opt.step(); opt.zero_grad(set_to_none=True); s.after(v.detach(), h); return [round(x, 6) for x in [float(l.detach())] + parts.tolist()]
B = questions(8); build_all(); m.train(); s.train(); opt = fresh()
if WHO in ("gate2", "off"):
    L = [update(b, i, 6 if i > 4 else 0) for i, b in enumerate(B)]
    if WHO == "gate2" and not os.path.exists(FILE): pickle.dump(L, open(FILE, "wb")); say(L)
    else: say(f"losses of the first 8 updates, gate2.py | {WHO} ({ARM_}):"); [say("  ", a, "|", b, "| largest difference", f"{max(abs(x - y) for x, y in zip(a, b)):.1e}") for a, b in zip(pickle.load(open(FILE, "rb")), L)]
def weighed(b, h, w, o):
    global WEIGHT, ONE
    old = WEIGHT, ONE; WEIGHT, ONE = w, o; l = told(b, h); WEIGHT, ONE = old; return l
if WHO == "sizes":
    t = src[src.index("def losses("):]; t = t[:t.index("\ndef ", 10)]; t = placed(t, ("return over + own + kl + (1 - .8 * min(1, u / .6)) * pin + .25 * code + told(b, h), v, h, torch.stack([over, own, kl, pin]).detach()", "return dict(over=over, own=own, kl=kl, guess=(1 - .8 * min(1, u / .6)) * pin, code=.25 * code, told=weighed(b, h, 1.0, 0.0), one=weighed(b, h, 0.0, 1.0))")); exec(placed(t, ("def losses(", "def apart(")))
    def look(name):
        R = []
        for b in B[:3]:
            torch.manual_seed(0)
            with amp(): P = apart(ready(cuda(pickle.loads(b))), 0, .2)
            row = {}
            for k, l in P.items():
                g = torch.autograd.grad(l, [*(p_ for p_ in m.parameters() if p_.requires_grad), s.ask, s.key, s.lean, s.none], retain_graph=True, allow_unused=True); g = [x for x in g]; row[k] = (float(l.detach()), float(torch.stack([x.norm() for x in g[:-4] if x is not None]).norm()), float(torch.stack([x.norm() for x in g[-4:] if x is not None]).norm()) if any(x is not None for x in g[-4:]) else 0.0)
            R.append(row); del P, g, l
        say(name, "| loss, gradient in the network, in the colour pick (mean of 3 batches; told: the practised ones, one: the ordinary one-colour tasks, both with weight 1):", {k: tuple(round(float(np.mean([r_[k][q] for r_ in R])), 4) for q in range(3)) for k in R[0]})
    if not NET: look("start"); [update(B[i % 8], i, 0) for i in range(40)]; look("after 40 updates")
    if NET: c = torch.load(NET, map_location=DEV, weights_only=False); m.load_state_dict(c["model"]); s.load_state_dict(c["steps"]); s.seen = c["i"]; look(f"{os.path.basename(NET)} at {c['i']} updates"); heard()
if WHO == "time":
    PRACTICE = 0; A = questions(8); PRACTICE = 8; T = {(p, k): [] for p in (0, 8) for k in (0, 6)}; import time as clock
    for i in range(64):
        p, k = (0, 8)[i % 2], (0, 6)[i // 2 % 2]; torch.cuda.synchronize(); t0 = clock.time(); update((A if not p else B)[i // 4 % 8], i, k); torch.cuda.synchronize(); T[p, k].append(clock.time() - t0) if i > 7 else 0
    say("ms an update, by turns (median):", {f"practised {p}, tries {k}": round(1000 * float(np.median(v))) for (p, k), v in T.items()}, "| cells of the asked pictures a batch", [round(float(np.mean([len(pickle.loads(b)["y"]) for b in Z]))) for Z in (A, B)])
if WHO == "go":
    P = H + f"/logs/stop3_{ARM_}.pt"
    for i in range(30): L = update(B[i % 8], i, 6 if i % 2 else 0); say(f"  update {i + 1}", L) if i in (0, 1, 9, 29) else 0
    heard(); torch.save(dict(model=m.state_dict(), steps=s.state_dict(), opt=opt.state_dict()), P); one = [update(B[1], 30, 0), update(B[2], 31, 6)]; c = torch.load(P, map_location=DEV, weights_only=False); os.remove(P)
    build_all(); m.load_state_dict(c["model"]); s.load_state_dict(c["steps"]); s.seen = 30; m.train(); s.train(); opt = fresh(); opt.load_state_dict(c["opt"]); two = [update(B[1], 30, 0), update(B[2], 31, 6)]; say("  stopped after 30 and gone on, the next two updates:", one, two, "| the same:", one == two)
say(f"{WHO} {ARM_}: {time.time() - T0:.0f} s, peak {torch.cuda.max_memory_reserved() / 2**30:.1f} GiB")
