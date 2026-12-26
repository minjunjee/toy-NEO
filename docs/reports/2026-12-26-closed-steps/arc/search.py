"""search.py <arm> <tasks>   The list found by trying every code on the three shown pairs, place by place: first codes against what the fixed rule says was marked, second codes over those marks. A list is taken only if its own two steps repeat all shown pairs exactly.
On the held tasks of the trial, with the network the trial left. Beside it: the program that was read."""
import sys, os; ARM_, N = sys.argv[1], int(sys.argv[2]); sys.argv = ["trial.py", ARM_, "1"]
src = open(os.path.dirname(os.path.abspath(__file__)) + "/trial.py").read(); exec(compile(src[:src.index('if __name__ == "__main__":')], os.path.abspath(__file__), "exec"))
CODES = int(os.environ.get("CODES", "256"))
if DEV == "cuda": torch.cuda.set_per_process_memory_fraction(8.5 * 2**30 / torch.cuda.get_device_properties(0).total_memory); torch.backends.cuda.matmul.allow_tf32 = True
build_all()
if os.path.exists(f"{HERE}/{ARM}.pt"): c = torch.load(f"{HERE}/{ARM}.pt", map_location=DEV); m.load_state_dict(c["model"]); s.load_state_dict(c["steps"])
m.eval(); s.eval(); R = []; r = random.Random(5); t0 = time.time(); G = lambda k, c: F.normalize(s.codes[k], dim=-1)[c]  # noqa: E731
with torch.no_grad(), amp():
    for i in range(0, min(N, len(D["held"])), 16):
        T = [g for g in D["held"][i:i + 16]]; b = ready(cuda(batch(T, r, False, False, guess=False))); v, _ = read(b, False); h = s.nearest(v)
        demo = ready(cuda(batch([g[:3] + [q] for g in T for q in g[:3]], r, False, False, guess=False))); demo["task"] = torch.arange(len(T), device=DEV).repeat_interleave(3); demo["asks"] = torch.ones(len(T))
        e = lambda w, d, n: torch.stack([G(0, w), G(1, d)], 1).repeat_interleave(n, 0); per = lambda c: torch.zeros(len(T), device=DEV).index_add_(0, demo["task"], c.float()); zero = torch.zeros(len(T), dtype=torch.long, device=DEV)  # noqa: E731
        A, B, X = [], [], []
        for c in range(CODES):
            w = zero + c; A.append(per(summed(F.binary_cross_entropy_with_logits(s.mark(step(demo, e(w, zero, 3), 0))[:, 0].float(), demo["marks"].float(), reduction="none"), demo)))
            o = paint(step(demo, e(zero, w, 3), 1, demo["marks"].float()), demo["x"]); B.append(per(summed(F.cross_entropy(o, demo["y"], reduction="none"), demo)))
        def tried(w, d):
            """the two steps on the shown pairs and on the asked one: marks right on all shown, answers right on all shown, marks right, answer right"""
            out = []
            for q, n in ((demo, 3), (b, 1)):
                a = s.mark(step(q, e(w, d, n), 0))[:, 0].float() > 0; y = paint(step(q, e(w, d, n), 1, a.float()), q["x"]).argmax(-1); mr, yr = summed(a != q["marks"], q) == 0, summed(y != q["y"], q) == 0; out += [per(mr) == 3, per(yr) == 3] if n == 3 else [mr, yr]
            return torch.stack(out, 1)
        A, B = torch.stack(A), torch.stack(B); top = A.topk(min(3, CODES), 0, largest=False).indices, B.topk(min(3, CODES), 0, largest=False).indices; best = tried(top[0][0], top[1][0]); first = best.clone()
        for a in range(len(top[0])):
            for d in range(len(top[1])):
                t = tried(top[0][a], top[1][d]); better = t[:, 1] & ~best[:, 1]; best = torch.where(better[:, None], t, best)
        R.append(torch.cat((tried(h[:, 0], h[:, 1]), first, best), 1).float())
R = torch.cat(R); p = lambda x: round(100 * float(x.mean()), 1)  # noqa: E731
for n, name in enumerate(("read", "best code of each place", "best of 3 x 3")):
    q = R[:, 4 * n:4 * n + 4]; k = q[:, 1] > 0; say(f"{ARM_} {len(R)} tasks, {name}: marks right on all shown {p(q[:, 0])}, answers right on all shown (the list is taken) {p(q[:, 1])}, marks right on the asked {p(q[:, 2])}, answer right {p(q[:, 3])}; right where the list is taken {int(q[k, 3].sum())} of {int(k.sum())}")
say(f"{time.time() - t0:.0f} s, peak {torch.cuda.max_memory_reserved() / 2**30 if DEV == 'cuda' else 0:.1f} GiB")
