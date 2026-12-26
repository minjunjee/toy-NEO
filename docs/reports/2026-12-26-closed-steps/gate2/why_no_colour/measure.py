"""measure.py <colour | few> [NAME]   What stands in the first place, what it names, what step 1 does with every colour, which codes colour tasks read. No training of the network."""
import sys, os; ARM_IN = sys.argv[1]; os.environ["NAME"] = (sys.argv + ["_right"])[2] if len(sys.argv) > 2 else "_right"; H_ME = os.path.dirname(os.path.abspath(__file__)); sys.argv = ["gate2.py", ARM_IN, "1", "3000"]; __file__ = H_ME + "/gate2.py"; text_ = open(__file__).read()
exec(compile(text_[:text_.rindex('if __name__ == "__main__":')], __file__, "exec")); torch.backends.cuda.matmul.allow_tf32 = True
from collections import Counter
torch.cuda.set_per_process_memory_fraction(7 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
if __name__ == "__main__":
    build_all(); c = torch.load(ME + ".pt", map_location=DEV, weights_only=False); m.load_state_dict(c["model"]); s.load_state_dict(c["steps"]); s.seen = c["i"]; say(ARM, "network of update", c["i"]); m.eval(); s.eval()
    EASY = [g for g in D["train"] if one_colour(g)]; rest = [g for g in D["train"] if not one_colour(g)]
    kinds = [kind_of(f) for f in G["fit"][:len(HELD)]]; hc = [HELD[i] for i, k in enumerate(kinds) if k == "colour only" and one_colour(HELD[i])]; hb = [HELD[i] for i, k in enumerate(kinds) if k == "colour and other" and one_colour(HELD[i])]
    def look1(tasks, train, seed, every=False):
        """for each task: state, first code, named colour (question's naming), right colour, table, and with every=True the loss of step 1 and rightness for each of the 11 colours beside its own code"""
        got = []; was = s.names; s.names = lambda st, table: (got.append(st.detach()), was(st, table))[1]; r = random.Random(seed); R = {k: [] for k in ("code", "named", "right", "demo", "named_demo", "loss", "ok")}
        with torch.no_grad(), amp():
            for z in range(0, len(tasks), 40):
                b = ready(cuda(batch(tasks[z:z + 40], r, train, False, guess=False))); v, _ = read(b, False); h = s.nearest(v); B = len(h); t = torch.full((B,), -1, device=DEV); t[b["seq"][b["marks"]]] = b["x"][b["marks"]].long()
                R["code"].append(h[:, 0] % 256); R["named"].append(h[:, 0] // 256); R["right"].append(t); R["demo"].append(b["table"].gather(1, t.clamp(min=0)[:, None])[:, 0]); R["named_demo"].append(b["table"].gather(1, (h[:, 0] // 256)[:, None])[:, 0])
                if every:
                    ls, ks = [], []
                    for q in range(11):
                        e = s.entry(0, h[:, 0] % 256 + 256 * q); a = s.mark(step(b, torch.stack((e, e), 1), 0))[:, 0].float(); ls.append(summed(F.binary_cross_entropy_with_logits(a, b["marks"].float(), reduction="none"), b)); ks.append(summed((a > 0) != b["marks"], b) == 0)
                    R["loss"].append(torch.stack(ls, 1)); R["ok"].append(torch.stack(ks, 1).float())
        s.names = was; return torch.cat(got), {k: torch.cat(v) for k, v in R.items() if v}
    # 1. what it names now, and what the codes hold
    X, Y, N = [], [], []
    for j in range(5): x, d = look1(EASY, True, 10 + j); X.append(x); Y.append(d["demo"]); N.append(d)
    X, Y = torch.cat(X), torch.cat(Y); cat = lambda k: torch.cat([d[k] for d in N])  # noqa: E731
    code, nd = cat("code"), cat("named_demo"); say("training colour tasks, 5 namings: names the right colour %", pc((nd == Y).tolist()), "names none %", pc((nd == 10).tolist()), "| what it names, demonstrations' naming:", dict(sorted(Counter(nd.tolist()).items())), "| the right ones:", dict(sorted(Counter(Y.tolist()).items())))
    n = len(EASY); fit, test = slice(0, 4 * n), slice(4 * n, 5 * n); best = {k: Counter(Y[fit][code[fit] == k].tolist()).most_common(1)[0][0] for k in code[fit].unique().tolist()}
    say("does the first CODE tell the demonstrations' colour? the commonest colour of its code is right in %", pc([best.get(k, -1) == y for k, y in zip(code[test].tolist(), Y[test].tolist())]), "(chance 10); codes in use by colour tasks", len(best)); same = torch.stack([d["code"] for d in N]); say("one task, two namings: same first code %", pc((same[0] == same[1]).tolist()), "| two colour tasks:", pc((same[0][:, None] == same[1][None]).float().mean().item() * np.ones(1)))
    rd = random.Random(3); xr, dr = look1(rd.sample(rest, 1000), True, 30); cc = Counter(code.tolist()); cr = Counter(dr["code"].tolist()); say("commonest first codes of colour tasks: (code, % of colour tasks, % of other tasks)", [(k, round(100 * v / len(code), 1), round(100 * cr[k] / 1000, 1)) for k, v in cc.most_common(12)], "commonest of others", [(k, round(v / 10, 1), round(100 * cc[k] / len(code), 1)) for k, v in cr.most_common(8)])
    # 2. a linear probe on the state
    T = {"held colour only": look1(hc, True, 40), "held colour and other": look1(hb, True, 41)}; mu, sd = X.mean((0))[0], X[:, 0].std(0) + 1e-3; w = torch.zeros(384, 10, device=DEV, requires_grad=True); bb = torch.zeros(10, device=DEV, requires_grad=True); opt = torch.optim.AdamW([w, bb], lr=3e-3, weight_decay=.1); f = lambda x: (x[:, 0] - mu) / sd @ w + bb  # noqa: E731
    for i in range(1500): at = torch.randint(len(X), (512,), device=DEV); l = F.cross_entropy(f(X[at]), Y[at]); opt.zero_grad(); l.backward(); opt.step()
    say("linear probe on the first place's state, right %: training", pc((f(X).argmax(-1) == Y).tolist()), {k: pc((f(x).argmax(-1) == d["demo"]).tolist()) for k, (x, d) in T.items()}, "| the place itself on them:", {k: pc((d["named"] == d["right"]).tolist()) for k, (x, d) in T.items()}, "tasks", len(hc), len(hb))
    # the same probe on the 32 numbers the place makes, before the choice
    # 3. what step 1 does with each colour beside the task's own code
    for name, tasks, tr in (("training colour tasks", rd.sample(EASY, 400), True), ("held colour only", hc, False), ("held colour and other", hb, False)):
        _, d = look1(tasks, tr, 50, True); q = torch.arange(len(d["right"]), device=DEV); t = d["right"]; Lo, O = d["loss"], d["ok"]; other = torch.ones_like(Lo, dtype=bool); other[q, t] = False; other[:, 10] = False
        say(name, len(tasks), "| marks right % with own", pc(O[q, d["named"]].tolist()), "none", pc(O[:, 10].tolist()), "the right colour", pc(O[q, t].tolist()), "a wrong one", round(100 * float(O[other].mean()), 1), "| loss a picture: none", round(float(Lo[:, 10].mean()), 2), "right", round(float(Lo[q, t].mean()), 2), "wrong", round(float(Lo[other].mean()), 2), "| the right colour is the best of ten in %", pc((Lo[:, :10].argmin(1) == t).tolist()), "| how far the loss of one task moves over ten colours (standard deviation)", round(float(Lo[:, :10].std(1).median()), 3))
        by = Counter(d["code"].tolist()).most_common(8); say("   by code (code, tasks, right with none, with the right colour, with a wrong one):", [(k, v, pc(O[d["code"] == k][:, 10].tolist()), pc(O[q, t][d["code"] == k].tolist()), round(100 * float(O[d["code"] == k][other[d["code"] == k]].mean()), 1)) for k, v in by])
        # any code of the book, the right colour: is there one that reads it?
    # 4. is there any code that reads its colour? every code in use, the right colour and a wrong one, on training colour tasks
    r = random.Random(60); some = r.sample(EASY, 80); nb = s.books[0]; best = torch.zeros(nb, 2, device=DEV)
    with torch.no_grad(), amp():
        for z in range(0, 80, 40):
            b = ready(cuda(batch(some[z:z + 40], r, True, False, guess=False))); t = torch.full((40,), -1, device=DEV); t[b["seq"][b["marks"]]] = b["x"][b["marks"]].long()
            for k in range(nb):
                for j, col in enumerate((t, (t + 3) % 10)): e = s.entry(0, k + 256 * col); a = s.mark(step(b, torch.stack((e, e), 1), 0))[:, 0].float(); best[k, j] += (summed((a > 0) != b["marks"], b) == 0).float().sum() / 80
    top = best[:, 0].argsort(descending=True)[:8].tolist(); gap = (best[:, 0] - best[:, 1]).argsort(descending=True)[:8].tolist(); say("every code with the right colour on 80 colour tasks, best (code, right %, with a wrong colour %):", [(k, *[round(100 * float(x), 1) for x in best[k]]) for k in top], "| widest gap:", [(k, *[round(100 * float(x), 1) for x in best[k]]) for k in gap], "| mean over the codes", [round(100 * float(x), 1) for x in best.mean(0)])
    # 5. the same for step 2, whose colour came: loss over right marks with the right colour and with a wrong one
    paints = [g for g in D["train"] if all(len(set(y[x != y].tolist())) == 1 and (x != y).any() for x, y, _ in g)]; r = random.Random(61); some = r.sample(paints, 200); A = []
    with torch.no_grad(), amp():
        for z in range(0, 200, 40):
            b = ready(cuda(batch(some[z:z + 40], r, True, False, guess=False))); v, _ = read(b, False); h = s.nearest(v); t = torch.full((40,), 0, device=DEV); ch = b["x"] != b["y"]; t[b["seq"][ch]] = b["y"][ch].long(); row = [(h[:, 1] // 256 == t).float()]
            for col in (t, (t + 3) % 10, torch.full_like(t, 10)): e = s.entry(1, h[:, 1] % 256 + 256 * col); a = paint(step(b, torch.stack((e, e), 1), 1, b["marks"].float()), b["x"]); row += [summed(F.cross_entropy(a, b["y"], reduction="none"), b), (summed(a.argmax(-1) != b["y"], b) == 0).float()]
            A.append(torch.stack(row, 1))
    A = torch.cat(A).mean(0).tolist(); say("step 2 on", len(paints), "painting tasks, 200 taken: names the right colour %", round(100 * A[0], 1), "| loss a picture right / wrong / none", [round(x, 2) for x in (A[1], A[3], A[5])], "| right %", [round(100 * x, 1) for x in (A[2], A[4], A[6])], f"| {len(paints)} of {len(D['train'])} training tasks paint one colour")
    say(f"{time.time() - T0:.0f} s, peak {torch.cuda.max_memory_reserved() / 2**30:.1f} GiB")
