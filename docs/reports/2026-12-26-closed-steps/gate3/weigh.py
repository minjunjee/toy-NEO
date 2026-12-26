"""weigh.py <ONE> <updates>   Goes on from the builder's trial network at 376 updates (few_practice, 64 first codes, NAMES=held until there) in the real run's own loop, with the repaired gate3.py; only the weight of the telling of the ordinary one-colour tasks differs. Nothing is kept."""
import sys, os; W_ONE, N_UP = sys.argv[1], int(sys.argv[2]); os.environ.update(ONE=W_ONE, NAME="_weigh"); H = os.path.dirname(os.path.abspath(__file__)); sys.argv = ["gate3.py", "few", "1", "3000"]; __file__ = H + "/gate3.py"; t = open(__file__).read(); exec(compile(t[:t.rindex('if __name__ == "__main__":')], __file__, "exec"))
if __name__ == "__main__":
    torch.cuda.set_per_process_memory_fraction(7 * 2**30 / torch.cuda.get_device_properties(0).total_memory); torch.backends.cuda.matmul.allow_tf32 = True; build_all(); c = torch.load(H + "/../gate3/logs/trial_few_376.pt", map_location=DEV, weights_only=False); m.load_state_dict(c["model"]); s.load_state_dict(c["steps"]); s.seen = i = c["i"]; par = [*m.parameters(), *s.parameters()]; opt = torch.optim.AdamW(groups(), weight_decay=0.01, fused=True); opt.load_state_dict(c["opt"]); del c
    def look(n): k = coloured(); say(f"LOOK {n} ONE={ONE} marks", json.dumps(foreign(HELD)), "| colour only", json.dumps(k["colour only"]), "| colour and other", json.dumps(k["colour and other"]), "| other only", json.dumps(k["other only"]))
    m.train(); s.train(); look(i) if ONE == 0 else 0; EASY = pickle.load(open(H + "/logs/easy.pkl", "rb")); NOW[0] = i; ctx = mp.get_context("fork"); q, stop = ctx.Queue(12), ctx.Event(); W = [ctx.Process(target=loader, args=(7100 + j, q, stop), daemon=True) for j in range(4)]; [w.start() for w in W]; torch.manual_seed(1); t0 = time.time(); run = 0; norm = []
    for n in range(1, N_UP + 1):
        u = i / 3000
        for g, l in zip(opt.param_groups, (2e-4, 1e-3)): g["lr"] = l
        b = ready(cuda(pickle.loads(q.get())))
        with amp(): l, v, h, parts = losses(b, 6 if i % 2 and u > .1 else 0, u)
        l.backward(); norm.append(float(torch.nn.utils.clip_grad_norm_(par, 1.0))); opt.step(); opt.zero_grad(set_to_none=True); s.after(v.detach(), h, move=True); i += 1; run = run + parts
        if n % 40 == 0: say(f"  ONE={ONE} update {i} {time.time() - t0:.0f} s over/own/foretell/guess", [round(x / 40, 4) for x in run.tolist()], "gradient before the cut, median", round(float(np.median(norm)), 2), "another code taken", [round(100 * float(x), 1) for x in torch.stack(TAKEN).mean(0)]); TAKEN.clear(); heard(); run = 0; norm = []
        if n % 80 == 0: look(i)
    stop.set(); [w.terminate() for w in W]; k = shared(); say(f"END ONE={ONE}", json.dumps(k["same choice, other deed, taken apart"]), json.dumps(k["which, choices by colour"]), f"{time.time() - T0:.0f} s, peak {torch.cuda.max_memory_reserved() / 2**30:.1f} GiB")
