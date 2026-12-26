"""half.py <seconds of training>   Goes on from the network arm *paste* left, with ONE change: the first code is read from the first half of each shown pair (picture -> the marked things alone, by the fixed rule), so that what is done with them is not in what the first code is read from.
Then the same examination and the same exchanges as for the two arms."""
import sys, os; SEC = float(sys.argv[1]); sys.argv = ["trial.py", "paste", "1"]
src = open(os.path.dirname(os.path.abspath(__file__)) + "/trial.py").read(); src = src[:src.index('if __name__ == "__main__":')]
def swap(a, b): global src; assert src.count(a) == 1, (src.count(a), a); src = src.replace(a, b)  # noqa: E702
swap("alone, bare, whole, M, Y, X2, Y2, U = [], [], [], [], [], [], [], []", "alone, bare, whole, M, Y, X2, Y2, U, halves = [], [], [], [], [], [], [], [], []")
swap("dem = [dict(input=L(x), output=L(y)) for x, y, _ in g[:k]];", "dem = [dict(input=L(x), output=L(y)) for x, y, _ in g[:k]]; halves.append(encode_context([dict(input=L(x), output=L(np.where(w, x, np.bincount(x.ravel(), minlength=10).argmax()))) for x, _, w in g[:k]], dict(input=[[0]]), way, col));")
swap("out = dict(alone=pack(alone),", "out = dict(half=pack(halves), alone=pack(alone),")
swap("ends = h[pl[\"code_in_demo\"]]; v = s.vectors(ends[~asked], seq[~asked], len(b[\"asks\"]))", "ends = h[pl[\"code_in_demo\"]]; o = b[\"half\"]; ol = o[\"prefix_layout\"][\"code_once_plan\"]; h0 = through(m, o[\"input_ids\"], m.token_embedding(o[\"input_ids\"]), o[\"positions_3d\"], o[\"cu_seqlens\"], o[\"sep_indices\"], len(b[\"asks\"]), pairs=(ol[\"demo_rows\"], ol[\"pair_cu\"], ol[\"pair_max\"]))[ol[\"code_in_demo\"]]; v = both(h0, ends[~asked], seq[~asked], len(b[\"asks\"]))")
exec(compile(src, os.path.abspath(__file__), "exec"))
def both(h0, h1, task, B):
    with torch.autocast(DEV, enabled=False):
        raw = torch.stack([torch.einsum("pw,ws->ps", F.rms_norm(h.float(), (384,)), s.read[k]) for k, h in enumerate((h0, h1))], 1); raw = raw.new_zeros(B, K, 32).index_add_(0, task, raw) / torch.bincount(task, minlength=B)[:, None, None]
        if s.training:
            with torch.no_grad(): s.centre.copy_(raw.mean(0) if not s.seen else .97 * s.centre + .03 * raw.mean(0)); s.seen += 1
        return F.normalize(raw - s.centre, dim=-1)
if __name__ == "__main__":
    ctx = mp.get_context("fork"); q, stop = ctx.Queue(12), ctx.Event(); W = [ctx.Process(target=loader, args=(300 + i, q, stop), daemon=True) for i in range(1 if SMOKE else 6)]; [w.start() for w in W]
    if DEV == "cuda": torch.cuda.set_per_process_memory_fraction(6 * 2**30 / torch.cuda.get_device_properties(0).total_memory); torch.backends.cuda.matmul.allow_tf32 = True
    build_all(); c = torch.load(f"{HERE}/paste.pt", map_location=DEV); m.load_state_dict(c["model"]); s.load_state_dict(c["steps"]); s.seen = 0; m.train(); s.train(); par = [*m.parameters(), *s.parameters()]; out = {}
    if SMOKE: Q["squares"] = Q["squares"][:2] + Q["squares"][-2:]; need = {t for x in Q["squares"] for t in (x["host"], x["donor"], x["wrong"], x["want"])}; Q["tasks"] = {k: v for k, v in Q["tasks"].items() if k in need}
    opt = torch.optim.AdamW([dict(params=[*m.parameters()], lr=2e-4), dict(params=[*s.parameters()], lr=1e-3)], weight_decay=0.01, fused=DEV == "cuda"); t0 = time.time(); i = 0; run = 0
    while (now := time.time() - t0) < SEC:
        u = now / SEC
        for g, l in zip(opt.param_groups, (2e-4, 1e-3)): g["lr"] = l * min(1, (i + 1) / 20) * min(1, max(.02, (1 - u) / .4))
        b = ready(cuda(pickle.loads(q.get())))
        with amp(): l, v, h, parts = losses(b, 6 if i % 2 else 0, 1.0)
        l.backward(); torch.nn.utils.clip_grad_norm_(par, 1.0); opt.step(); opt.zero_grad(set_to_none=True); s.after(v.detach(), h, move=u < .8); i += 1; run = run + parts
        if i % 50 == 0: say(f"  update {i} {now:.0f} s", [round(x / 50, 4) for x in run.tolist()], "codes in the batch", [int(h[:, k].unique().numel()) for k in range(K)]); run = 0
    stop.set(); out["updates"] = i; out["after"] = exam(D["held"][:4 if SMOKE else 400], f"first code from the first half, {i} more updates"); out["exchange"] = exchange(); json.dump(out, open(f"{HERE}/half{'_smoke' if SMOKE else ''}.json", "w"), indent=1); torch.save(dict(steps=s.state_dict(), model=m.state_dict()), f"{HERE}/half.pt") if not SMOKE else 0; say(f"done {time.time() - T0:.0f} s"); [w.terminate() for w in W]
