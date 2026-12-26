"""pushed.py <as_is | masked | all> <minutes>   Goes on from the trial's network at 376 updates with the real losses on the loader's own batches (no tries, they do not touch the naming) and looks at the held names.
as_is: told() as it stands. masked: the held names are taken out of the telling's softmax, so nothing is said for or against them. all: as_is on batches drawn with NAMES=all."""
import sys, os, pickle, random, collections, time
NET0 = "gate2_few_right.pt"; KIND, MINS = sys.argv[1], float(sys.argv[2]); HERE_ = os.path.dirname(os.path.abspath(__file__)); os.environ.update(TAKE="right", FIRST="1000", MIX="1", PRACTICE="8", TELL="1", WEIGHT=".1", NAMES="all" if KIND == "all" else "held"); f_ = os.path.abspath(HERE_ + "/../gate3/gate3.py"); sys.argv = [f_, "few", "1", "3000"]; __file__ = f_; t_ = open(f_).read(); t_ = t_[:t_.rindex('if __name__ == "__main__":')]
OLD = 'p = s.likely[z, 0].float(); t = b["wanted"][z];'; assert t_.count(OLD) == 1
if KIND == "masked": t_ = t_.replace(OLD, 'p = s.likely[z, 0].float(); p = p * torch.tensor([c not in SHUT for c in range(11)], device=DEV); p = p / p.sum(-1, keepdim=True); t = b["wanted"][z];')
exec(compile(t_, f_, "exec")); torch.cuda.set_per_process_memory_fraction(7 * 2**30 / torch.cuda.get_device_properties(0).total_memory); torch.backends.cuda.matmul.allow_tf32 = True
build_all(); c = torch.load(HERE_ + "/../at1855/" + NET0, map_location=DEV, weights_only=False); m.load_state_dict(c["model"]); s.load_state_dict(c["steps"]); s.seen = i = c["i"]; opt = torch.optim.AdamW(groups(), weight_decay=0.01, fused=True); opt.load_state_dict(c["opt"]); del c
r = random.Random(77); EASY = [g for g in D["train"] if one_colour(g)]; NOW[0] = 0; ORD = [pickle.dumps(batch(r.sample(EASY, 24), r, True, True, ask=ASK)) for _ in range(40)]
def look():
    m.eval(); s.eval(); out = collections.defaultdict(list)
    for q_ in ORD:
        b0 = pickle.loads(q_); b = ready(cuda(b0))
        with torch.no_grad(), amp(): got = (s.nearest(read(b)[0])[:, 0] // B_).tolist()
        cu = [0] + b0["many"].cumsum(0).tolist(); x = b["x"].cpu()
        for j in range(24):
            q = slice(cu[2 * j], cu[2 * j + 2]); u = x[q][b0["marks"][q]].unique().tolist()
            if len(u) == 1: d = int(b0["table"][j][u[0]]); out["demonstrations call it 3 or 5" if d in HC else "another name"].append((got[j] == u[0], got[j] == 10, d))
    m.train(); s.train(); return {k: (len(v), "right", pc([a for a, _, _ in v]), "none", pc([n for _, n, _ in v])) for k, v in sorted(out.items())}
fs = ["all_3105", "all_1101"] if KIND == "all" else ["gate3_3105_p8", "gate3_1101_p8"]; B = [b for f in fs for b in pickle.load(open(f"{HERE_}/out/{f}.pkl", "rb"))[0]]; print(KIND, i, look(), flush=True); par = [*m.parameters(), *s.parameters()]; t0 = time.time(); m.train(); s.train(); torch.manual_seed(1); n = 0
while time.time() - t0 < MINS * 60 and n < len(B):
    u = i / 3000
    for g, l in zip(opt.param_groups, (2e-4, 1e-3)): g["lr"] = l
    b = ready(cuda(B[n]))
    with amp(): l, v, h, parts = losses(b, 0, u)
    l.backward(); torch.nn.utils.clip_grad_norm_(par, 1.0); opt.step(); opt.zero_grad(set_to_none=True); s.after(v.detach(), h, move=True); i += 1; n += 1
    if n % 40 == 0: print(KIND, i, round(time.time() - t0), "s", look(), flush=True); heard()
print(KIND, "end", i, round(time.time() - t0), "s", look(), flush=True); heard()
