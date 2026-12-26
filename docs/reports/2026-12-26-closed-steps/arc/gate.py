"""gate.py <whole | half> <minutes of this turn> <updates in all>   The gate of ../DESIGN.md for step 1 at ARC size. Arm paste of trial.py from epoch 200 of MANY, with a fixed number of updates in place of a fixed time, in as many turns as wanted (gate_<arm>.pt holds network, optimizer and count).
whole  the first code is read from the whole shown pairs, as in trial.py;  half  from picture -> the marked things alone, from the first update on (half.py). Nothing else differs. After the last update: every number the limits ask for, in gate_<arm>.json."""
import sys, os; WAY, TURN, ALL = sys.argv[1], float(sys.argv[2]), int(sys.argv[3]); assert WAY in ("whole", "half"); H_ = os.path.dirname(os.path.abspath(__file__)); cut_ = lambda t: t[:t.rindex('if __name__ == "__main__":')]  # noqa: E731
sys.argv = ["trial.py", "paste", "1"]; src = open(H_ + "/trial.py").read(); src = src[:src.index('if __name__ == "__main__":')]
if WAY == "half":
    text = cut_(open(H_ + "/half.py").read()); a, b_ = text.index("def swap("), text.index("exec(compile("); exec(text[a:b_]); BOTH = text[text.index("def both("):]
assert src.count("tiny.epoch150.pt") == 1; src = src.replace("tiny.epoch150.pt", "tiny.epoch200.pt"); exec(compile(src, os.path.abspath(__file__), "exec"))
if WAY == "half": exec(BOTH)
G = pickle.load(open(HERE + "/gate_held.pkl", "rb")); HELD = [[*g] for _, g in G["tasks"]]; ME = f"{HERE}/gate_{WAY}{'_smoke' if SMOKE else ''}"
@torch.no_grad()
def foreign(tasks):
    """step 1 with the task's own first code and with those of three other tasks: marks exactly right"""
    m.eval(); s.eval(); R = []; r = random.Random(5)
    for i in range(0, len(tasks), 40):
        b = ready(cuda(batch(tasks[i:i + 40], r, False, False, guess=False)))
        with amp():
            h = s.nearest(read(b, False)[0]); f = lambda q: (summed((s.mark(step(b, torch.stack([F.normalize(s.codes[k], dim=-1)[h.roll(q, 0)[:, k]] for k in range(K)], 1), 0))[:, 0].float() > 0) != b["marks"], b) == 0).float(); R.append(torch.stack([f(0), (f(1) + f(2) + f(4)) / 3], 1))  # noqa: E731
    m.train(); s.train(); a = 100 * torch.cat(R).mean(0); return {"own first code": round(float(a[0]), 1), "another task's": round(float(a[1]), 1)}
@torch.no_grad()
def names(n=600):
    """how often two hand-made tasks on other grids have the same first / second code, by what they have in common"""
    m.eval(); s.eval(); T = Q["tasks"]; r = random.Random(0); keys = sorted(T, key=str); random.Random(1).shuffle(keys); keys = keys[:n]; L = []
    for i in range(0, len(keys), 40):
        ks = keys[i:i + 40]; b = ready(cuda(batch([T[k] for k in ks], r, False, False, shown=4, guess=False)))
        with amp(): v = s.nearest(read(b, False)[0]).tolist()
        for k, w in zip(ks, v): c, d = Q["names"][k]; L.append((k[0], c.split("|", 1)[1] if c[0] in "om" else c, d, w))
    out = {}
    for i, a in enumerate(L):
        for b in L[:i]:
            if a[0] != b[0]: out.setdefault(("same choice" if a[1] == b[1] else "other choice") + ", " + ("same deed" if a[2] == b[2] else "other deed"), []).append((a[3][0] == b[3][0], a[3][1] == b[3][1]))
    m.train(); s.train(); return {k: dict(pairs=len(v), first=round(100 * float(np.mean([x for x, _ in v])), 1), second=round(100 * float(np.mean([y for _, y in v])), 1)) for k, v in sorted(out.items())}
if __name__ == "__main__":
    if DEV == "cuda": torch.cuda.set_per_process_memory_fraction((4.4 if WAY == "whole" else 6) * 2**30 / torch.cuda.get_device_properties(0).total_memory); torch.backends.cuda.matmul.allow_tf32 = True
    build_all(); par = [*m.parameters(), *s.parameters()]; opt = torch.optim.AdamW([dict(params=[*m.parameters()], lr=2e-4), dict(params=[*s.parameters()], lr=1e-3)], weight_decay=0.01, fused=DEV == "cuda"); i = turn = 0; run = 0; log = []
    if os.path.exists(ME + ".pt"): c = torch.load(ME + ".pt", map_location=DEV, weights_only=False); assert c["all"] == ALL, "another number of updates"; m.load_state_dict(c["model"]); s.load_state_dict(c["steps"]); opt.load_state_dict(c["opt"]); i, turn, log = c["i"], c["turn"], c["log"]; s.seen = i
    say(WAY, "begins at update", i, "of", ALL, "turn", turn, "| held tasks", len(HELD), {k: round(float(v), 1) for k, v in G.items() if k not in ("tasks", "fit")}); m.train(); s.train()
    if SMOKE: HELD = HELD[:6]; Q["squares"] = Q["squares"][:2] + Q["squares"][-2:]; need = {t for x in Q["squares"] for t in (x["host"], x["donor"], x["wrong"], x["want"])}; Q["tasks"] = {k: v for k, v in Q["tasks"].items() if k in need}
    if i < ALL:
        ctx = mp.get_context("fork"); q, stop = ctx.Queue(12), ctx.Event(); W = [ctx.Process(target=loader, args=(100 + j + 1000 * turn, q, stop), daemon=True) for j in range(1 if SMOKE else 5 + (WAY == "half"))]; [w.start() for w in W]; torch.manual_seed(turn); t0 = time.time()
        while i < ALL and (now := time.time() - t0) < TURN * 60:
            u = i / ALL
            for g, l in zip(opt.param_groups, (2e-4, 1e-3)): g["lr"] = l * min(1, (i + 1) / 60) * min(1, max(.02, (1 - u) / .4))
            b = ready(cuda(pickle.loads(q.get())))
            with amp(): l, v, h, parts = losses(b, 6 if i % 2 and u > .1 else 0, u)
            l.backward(); torch.nn.utils.clip_grad_norm_(par, 1.0); opt.step(); opt.zero_grad(set_to_none=True); s.after(v.detach(), h, move=u < .8); i += 1; run = run + parts
            if i % 100 == 0 or SMOKE: say(f"  update {i} {now:.0f} s over/own/foretell/guess", [round(x / (1 if SMOKE else 100), 4) for x in run.tolist()], "in use", (s.use > .1 / 256).sum(1).tolist()); run = 0
        stop.set(); [w.terminate() for w in W]; log.append((i, exam(HELD, f"held, choice can be named, after {i} updates"), foreign(HELD))); say("  marks right with", json.dumps(log[-1][2])); torch.save(dict(model=m.state_dict(), steps=s.state_dict(), opt=opt.state_dict(), i=i, turn=turn + 1, all=ALL, log=log), ME + ".pt")
    if i == ALL:
        out = {"arm": WAY, "updates": i, "log": log, "usual 400": exam(D["held"][:4 if SMOKE else 400], "the 400 held tasks of the trial"), "exchange": exchange(), "names": names()}; say("  names:", json.dumps(out["names"])); json.dump(out, open(ME + ".json", "w"), indent=1)
        text = open(HERE + "/do_over_marks.py").read(); ARM_ = os.path.basename(ME); t0 = time.time(); exec(compile(text[text.index("m.eval(); s.eval(); T = Q"):], "do_over_marks.py", "exec"), {**globals()})
    say(f"turn over at update {i} of {ALL}, {time.time() - T0:.0f} s, peak {torch.cuda.max_memory_reserved() / 2**30 if DEV == 'cuda' else 0:.1f} GiB")
