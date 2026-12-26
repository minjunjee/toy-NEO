"""shock.py   No training. At 1,855: how large is the gradient of the telling in the network itself against the ordinary loss, and how far would Adam move the network with it?"""
import sys, os; os.environ["NAME"] = "_right"; os.environ["FIRST"] = "0"; H_ME = os.path.dirname(os.path.abspath(__file__)); sys.argv = ["gate2.py", "colour", "1", "3000"]; __file__ = H_ME + "/gate2.py"; text_ = open(__file__).read()
exec(compile(text_[:text_.rindex('if __name__ == "__main__":')], __file__, "exec")); torch.cuda.set_per_process_memory_fraction(6 * 2**30 / torch.cuda.get_device_properties(0).total_memory); torch.backends.cuda.matmul.allow_tf32 = True
build_all(); opt = torch.optim.AdamW(groups(), weight_decay=.01, fused=True); c = torch.load(ME + ".pt", map_location=DEV, weights_only=False); m.load_state_dict(c["model"]); s.load_state_dict(c["steps"]); opt.load_state_dict(c["opt"]); s.seen = c["i"]; m.train(); s.train(); EASY = [g for g in D["train"] if one_colour(g)]
place = [p for n, p in s.named_parameters() if n in ("ask", "key", "none", "lean")]; net = [p for p in m.parameters() if p.requires_grad]; known = {id(p) for p in place + net}; other = [p for p in s.parameters() if id(p) not in known and p.requires_grad]; G3 = {"the network": net, "the place that names (ask, key, none, lean)": place, "the other new parts": other}; everything = net + place + other; R = {}
norm = lambda v: float(torch.stack([x.float().square().sum() for x in v if x is not None]).sum().sqrt())  # noqa: E731
r = random.Random(8)
for z in range(5):
    b = ready(cuda(batch(r.sample(D["train"], 24), r, True, True, ask=2))); keep = {}
    if not b["one"].any(): continue
    for name, w in (("ordinary", 0.0), ("with the telling at .5", .5), ("with the telling at .1", .1)):
        TELL = w; torch.manual_seed(z); was = s.usual.clone(), s.centre.clone()
        with amp(): l, *_ = losses(b, 0, .62)
        g = torch.autograd.grad(l, everything, allow_unused=True); s.usual.copy_(was[0]); s.centre.copy_(was[1]); whole_ = norm(g); clip = min(1.0, 1 / whole_); i = 0
        for part, ps in G3.items():
            gp = g[i:i + len(ps)]; i += len(ps); step_ = []
            for p, x in zip(ps, gp):
                if x is None or p not in opt.state: continue
                a = opt.state[p]; n = float(a["step"]) + 1; mm = .9 * a["exp_avg"] + .1 * x * clip; vv = .999 * a["exp_avg_sq"] + .001 * (x * clip) ** 2; step_.append((mm / (1 - .9 ** n)) / ((vv / (1 - .999 ** n)).sqrt() + 1e-8))
            R.setdefault((name, part), []).append((norm(gp), norm(step_)))
        R.setdefault((name, "whole"), []).append((whole_, clip))
for (a, p), v in R.items(): v = np.array(v); say(f"{a:24s} {p:44s}", "gradient" if p != "whole" else "gradient, clipped by", [f"{x:.3f}" for x in v.mean(0)], "" if p == "whole" else "(second: length of Adam's step in units of the rate)")
