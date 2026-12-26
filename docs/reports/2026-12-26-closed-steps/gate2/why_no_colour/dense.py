"""dense.py <as | fast | strong | strongfast | told> <updates> [_trial]   Can step 1 learn to use the colour beside its code at all? From the trial's network, some updates at the full rate on training tasks whose marks are all cells of one colour (981 of 8,618), so 9 times as dense as in the gate.
as: the arm as it is. strong: the colour begins at the size of the code part, not at a tenth. fast: the colour matrix learns at the rate of the other new parts, 1e-3 in place of 2e-4. told: the first place gets the RIGHT colour put in during these updates and nothing is taught to it: can step 1 read a colour at all, if it is always right?
Three more ways were tried and taken out again, none did it in 200 updates (logs/tried, logs/dense_tint.txt, dense_own.txt, dense_try.txt): a learned vector added on the cells of the named colour; ten numbers a cell, the one of its own colour added to its mark; trying all ten colours at every second update. Before and after: by_hand.py's question, and what the first place names on the held tasks. Nothing is kept."""
import sys, os, pickle; V_, N_, os.environ["NAME"] = sys.argv[1], int(sys.argv[2]), (sys.argv + [""])[3]; H_ME = os.path.dirname(os.path.abspath(__file__)); sys.argv = ["gate2.py", "colour", "1", "3000"]; __file__ = H_ME + "/gate2.py"; text_ = open(__file__).read()
exec(compile(text_[:text_.rindex('if __name__ == "__main__":')], __file__, "exec")); torch.backends.cuda.matmul.allow_tf32 = True
if V_ in ("fast", "strongfast"): groups = lambda: [dict(params=[*m.parameters()], lr=2e-4), dict(params=[*s.parameters()], lr=1e-3)]
if V_ == "told":
    read_ = read
    def read(b, guess=True):
        v, g = read_(b, guess)
        if s.training: c = torch.zeros(len(v), dtype=torch.long, device=DEV); c[b["task"][b["seq"][b["marks"]]]] = b["x"][b["marks"]].long(); v = torch.cat((v[..., :S_], torch.stack((F.one_hot(c, 10).to(v.dtype), v[:, 1, S_:]), 1)), -1)
        return v, g
def only_colour(g):
    yes, no = set(), set()
    for x, y, m_ in g: b = np.bincount(x.ravel(), minlength=10).argmax(); yes |= set(x[m_].tolist()); no |= set(x[(x != b) & ~m_].tolist())
    return len(yes) == 1 and not yes & no
def look(title):
    m.eval(); s.eval(); r = random.Random(5); R = {}
    for kind in ("colour only", "colour and other"):
        at = [i for i, f in enumerate(G["fit"]) if kind_of(f) == kind]; right = torch.tensor([int([w for w in G["fit"][i] if "=" in w][0].split("=")[-1]) for i in at], device=DEV); O = {}; said = []
        for z in range(0, len(at), 40):
            b = ready(cuda(batch([HELD[i] for i in at[z:z + 40]], r, False, False, guess=False))); t = right[z:z + 40]
            with torch.no_grad(), amp():
                h = s.nearest(read(b, False)[0]); said += (h[:, 0] // B_ == t).tolist()
                for n, q in {"own": h[:, 0], "none": h[:, 0] % B_ + B_ * NONE, "right": h[:, 0] % B_ + B_ * t, "wrong": h[:, 0] % B_ + B_ * ((t + 1 + torch.arange(len(t), device=DEV) % 9) % 10)}.items(): e = s.entry(0, q); a = s.mark(step(b, torch.stack((e, e), 1), 0))[:, 0].float(); O.setdefault(n, []).append(torch.stack((per_task(F.binary_cross_entropy_with_logits(a, b["marks"].float(), reduction="none"), b) / b["many"], (summed((a > 0) != b["marks"], b) == 0).float()), 1))
        O = {n: torch.cat(v) for n, v in O.items()}; R[kind] = {"names the right colour": pc(said), **{n: [round(float(v[:, 0].mean()), 4), pc(v[:, 1].tolist())] for n, v in O.items()}}
    m.train(); s.train(); say(" ", title, "(loss a cell, marks right % with its own / no / the right / a wrong colour)", json.dumps(R))
if __name__ == "__main__":
    torch.cuda.set_per_process_memory_fraction(6 * 2**30 / torch.cuda.get_device_properties(0).total_memory); build_all(); c = torch.load(ME + ".pt", map_location=DEV, weights_only=False); m.load_state_dict(c["model"]); say(V_, "from update", c["i"], s.load_state_dict(c["steps"], strict=False)); s.seen = c["i"]
    if V_ in ("strong", "strongfast"): s.mix.data.copy_(torch.eye(W_, device=DEV).repeat(K, 1, 1))
    n0 = len(D["train"]); D["train"] = [g for g in D["train"] if only_colour(g)]; say(len(D["train"]), "of", n0, "training tasks: marks = one colour"); look("before"); ctx = mp.get_context("fork"); q, stop = ctx.Queue(12), ctx.Event(); W = [ctx.Process(target=loader, args=(700 + j, q, stop), daemon=True) for j in range(6)]; [w.start() for w in W]
    par = [*m.parameters(), *s.parameters()]; opt = torch.optim.AdamW(groups(), weight_decay=0.01, fused=True); torch.manual_seed(9); run = 0; t0 = time.time()
    for i in range(N_):
        for g, l in zip(opt.param_groups, (2e-4, 1e-3)): g["lr"] = l * min(1, (i + 1) / 20)
        b = ready(cuda(pickle.loads(q.get())))
        with amp(): l, v, h, parts = losses(b, 0, .2)
        l.backward(); torch.nn.utils.clip_grad_norm_(par, 1.0); opt.step(); opt.zero_grad(set_to_none=True); s.after(v.detach(), h); run = run + parts
        if i % 50 == 49: say(f"  update {i + 1} {time.time() - t0:.0f} s", [round(x / 50, 4) for x in run.tolist()], "first codes in the batch", len(h[:, 0].unique())); run = 0; look(f"after {i + 1}")
    stop.set(); [w.terminate() for w in W]; say(f"{V_}: {time.time() - T0:.0f} s, peak {torch.cuda.max_memory_reserved() / 2**30:.1f} GiB")
