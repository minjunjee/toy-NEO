"""train.py <colour | few> <minutes> <title>   A short training in the real run's own way (gate2.py's loop: its loader, its losses, its tries), looked at on the way. Nothing is kept unless SAVE=1.
FROM   the network: at1855 (default, with its optimizer) or start (epoch 200 of MANY, steps new)      SHARE  half | all | usual : how many of a batch are tasks that choose by one colour
TRIES  1 (default) as in the real run, or 0      TELL   weight of the told colour      U  the place in the run that losses() is told, .62 as at 1855      PUT  1: in the told tasks step 1 gets the right colour whatever is named"""
import sys, os; ARM_IN, MIN_, TITLE = sys.argv[1], float(sys.argv[2]), sys.argv[3]; os.environ["NAME"] = "_right"; os.environ["FIRST"] = "1000000" if os.environ.get("SHARE", "half") == "half" else "0"; FROM, SHARE, TRIES, U_, PUT, SEED = os.environ.get("FROM", "at1855"), os.environ.get("SHARE", "half"), int(os.environ.get("TRIES", 1)), float(os.environ.get("U", .62)), int(os.environ.get("PUT", 0)), int(os.environ.get("SEED", 9)); H_ME = os.path.dirname(os.path.abspath(__file__)); sys.argv = ["gate2.py", ARM_IN, "1", "3000"]; __file__ = H_ME + "/gate2.py"; text_ = open(__file__).read()
exec(compile(text_[:text_.rindex('if __name__ == "__main__":')], __file__, "exec")); torch.backends.cuda.matmul.allow_tf32 = True
def look(title):
    """dense.py's: held tasks, step 1 with the own code and the own / no / the right / a wrong colour"""
    m.eval(); s.eval(); r = random.Random(5); R = {}
    for kind in ("colour only", "colour and other"):
        at = [i for i, f in enumerate(G["fit"][:len(HELD)]) if kind_of(f) == kind]; right = torch.tensor([int([w for w in G["fit"][i] if "=" in w][0].split("=")[-1]) for i in at], device=DEV); O = {}; said = []
        for z in range(0, len(at), 40):
            b = ready(cuda(batch([HELD[i] for i in at[z:z + 40]], r, False, False, guess=False))); t = right[z:z + 40]
            with torch.no_grad(), amp():
                h = s.nearest(read(b, False)[0]); said += (h[:, 0] // B_ == t).tolist()
                for n, q in {"own": h[:, 0], "none": h[:, 0] % B_ + B_ * NONE, "right": h[:, 0] % B_ + B_ * t, "wrong": h[:, 0] % B_ + B_ * ((t + 1 + torch.arange(len(t), device=DEV) % 9) % 10)}.items(): e = s.entry(0, q); a = s.mark(step(b, torch.stack((e, e), 1), 0))[:, 0].float(); O.setdefault(n, []).append((summed((a > 0) != b["marks"], b) == 0).float())
        R[kind] = {"names right": pc(said), **{n: pc(torch.cat(v).tolist()) for n, v in O.items()}}
    m.train(); s.train(); say("  ", title, "held, marks right % with own / no / right / wrong colour", json.dumps(R))
if __name__ == "__main__":
    torch.cuda.set_per_process_memory_fraction(6 * 2**30 / torch.cuda.get_device_properties(0).total_memory); build_all(); par = [*m.parameters(), *s.parameters()]; opt = torch.optim.AdamW(groups(), weight_decay=0.01, fused=True); i0 = 0
    if FROM != "start": c = torch.load(f"{H_ME}/../{FROM}/gate2_{ARM}_right.pt", map_location=DEV, weights_only=False); m.load_state_dict(c["model"]); s.load_state_dict(c["steps"]); opt.load_state_dict(c["opt"]); s.seen = i0 = c["i"]; del c
    EASY = [g for g in D["train"] if one_colour(g)]
    if int(os.environ.get("ALSO_NONE", 0)):      # tasks whose marked things show two colours or more over their pairs are told "none"
        only_ = one_colour; one_colour = lambda g: 1 if only_(g) else 2 if len(set(np.concatenate([x[w] for x, _, w in g]).tolist())) > 1 else 0
        def told(b): c = torch.zeros(len(b["asks"]), dtype=torch.long, device=DEV); c[b["task"][b["seq"][b["marks"]]]] = b["x"][b["marks"]].long(); c[b["one"] == 2] = NONE; l = -s.likely[:, 0].gather(1, c[:, None])[:, 0].clamp(min=1e-6).log(); return sum((l * (b["one"] == j)).sum() / (b["one"] == j).sum().clamp(min=1) for j in (1, 2))
    if SHARE == "all": picked = lambda r: r.sample(EASY, TASKS)
    say(TITLE, ARM, "from", FROM, i0, "| share of colour tasks", SHARE, "| tries", TRIES, "| told", TELL, "| also none", os.environ.get("ALSO_NONE", 0), "| put in", PUT, "| taken by", TAKE, "| u", U_); m.train(); s.train(); look("before")
    if PUT:
        both_ = both
        def both(h0, h1, task, B, table):
            v = both_(h0, h1, task, B, table)
            if s.training: c = torch.zeros(B, dtype=torch.long, device=DEV); b = BNOW; c[b["task"][b["seq"][b["marks"]]]] = b["x"][b["marks"]].long(); o = b["one"][:, None]; v = torch.stack((torch.cat((v[:, 0, :S_], torch.where(o, F.one_hot(c, 10).to(v.dtype), v[:, 0, S_:])), -1), v[:, 1]), 1)
            return v
    ctx = mp.get_context("fork"); q, stop = ctx.Queue(12), ctx.Event(); W = [ctx.Process(target=loader, args=(900 + j + 100 * SEED, q, stop), daemon=True) for j in range(6)]; [w.start() for w in W]; torch.manual_seed(SEED); t0 = time.time(); i = 0; run = 0; hit = []; seen_ = 0; lost = 0; EVERY = int(os.environ.get("EVERY", 50))
    while time.time() - t0 - lost < MIN_ * 60 and i < int(os.environ.get("N", 10**6)):
        for g, l in zip(opt.param_groups, (2e-4, 1e-3)): g["lr"] = l * min(1, (i0 + i + 1) / 60)
        b = BNOW = ready(cuda(pickle.loads(q.get())))
        with amp(): l, v, h, parts = losses(b, 6 if TRIES and i % 2 else 0, U_)
        l.backward(); torch.nn.utils.clip_grad_norm_(par, 1.0); opt.step(); opt.zero_grad(set_to_none=True); s.after(v.detach(), h); i += 1; run = run + parts
        with torch.no_grad(): c_ = torch.zeros(len(h), dtype=torch.long, device=DEV); c_[b["task"][b["seq"][b["marks"]]]] = b["x"][b["marks"]].long(); hit.append((s.likely[:, 0].argmax(-1) == c_)[b["one"] == 1].float()); seen_ += int((b["one"] == 1).sum())
        if i % EVERY == 0: t1 = time.time(); say(f"  update {i} {t1 - t0 - lost:.0f} s over/own/foretell/guess", [round(x / EVERY, 4) for x in run.tolist()], "training colour tasks: named right %", round(100 * float(torch.cat(hit).mean()), 1), "seen", seen_, "| took another code %", [round(100 * float(x), 1) for x in torch.stack(TAKEN).mean(0)] if TAKEN else None); run = 0; hit = []; TAKEN.clear(); look(f"after {i}"); lost += time.time() - t1
    stop.set(); [w.terminate() for w in W]; look(f"end, {i}"); say("  marks right, all 402 held", json.dumps(foreign(HELD))); h_ = shared(); say("  shared, no colour / a colour", json.dumps(h_["same choice, other deed, taken apart"]), "which:", json.dumps(h_["which, choices by colour"]), "nothing in common", h_["deeds with their colour, as in the first gate"].get("other choice, other deed"))
    if os.environ.get("SAVE"): torch.save(dict(model=m.state_dict(), steps=s.state_dict(), i=i0 + i), f"{H_ME}/{TITLE}.pt")
    say(f"{TITLE}: {i} updates, {time.time() - T0:.0f} s, peak {torch.cuda.max_memory_reserved() / 2**30:.1f} GiB")
