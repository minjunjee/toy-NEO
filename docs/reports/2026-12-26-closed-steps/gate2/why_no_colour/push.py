"""measure.py <colour | few> [NAME]   What stands in the first place, what it names, what step 1 does with every colour, which codes colour tasks read. No training of the network."""
import sys, os; ARM_IN = sys.argv[1]; os.environ["NAME"] = (sys.argv + ["_right"])[2] if len(sys.argv) > 2 else "_right"; H_ME = os.path.dirname(os.path.abspath(__file__)); sys.argv = ["gate2.py", ARM_IN, "1", "3000"]; __file__ = H_ME + "/gate2.py"; text_ = open(__file__).read()
exec(compile(text_[:text_.rindex('if __name__ == "__main__":')], __file__, "exec")); torch.backends.cuda.matmul.allow_tf32 = True
from collections import Counter
torch.cuda.set_per_process_memory_fraction(7 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
if __name__ == "__main__":
    build_all(); c = torch.load(ME + ".pt", map_location=DEV, weights_only=False); m.load_state_dict(c["model"]); s.load_state_dict(c["steps"]); s.seen = c["i"]; s.mix.data.copy_(torch.eye(W_, device=DEV).repeat(K, 1, 1)) if os.environ.get('FULL') else None; say(ARM, "network of update", c["i"]); m.eval(); s.eval()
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
    rd = random.Random(3)
    # 3. what step 1 does with each colour beside the task's own code
    for name, tasks, tr in (("training colour tasks", rd.sample(EASY, 400), True), ("held colour only", hc, False), ("held colour and other", hb, False)):
        _, d = look1(tasks, tr, 50, True); q = torch.arange(len(d["right"]), device=DEV); t = d["right"]; Lo, O = d["loss"], d["ok"]; other = torch.ones_like(Lo, dtype=bool); other[q, t] = False; other[:, 10] = False
        say(name, len(tasks), "| marks right % with own", pc(O[q, d["named"]].tolist()), "none", pc(O[:, 10].tolist()), "the right colour", pc(O[q, t].tolist()), "a wrong one", round(100 * float(O[other].mean()), 1), "| loss a picture: none", round(float(Lo[:, 10].mean()), 2), "right", round(float(Lo[q, t].mean()), 2), "wrong", round(float(Lo[other].mean()), 2), "| the right colour is the best of ten in %", pc((Lo[:, :10].argmin(1) == t).tolist()), "| how far the loss of one task moves over ten colours (standard deviation)", round(float(Lo[:, :10].std(1).median()), 3))
        by = Counter(d["code"].tolist()).most_common(8); say("   by code (code, tasks, right with none, with the right colour, with a wrong one):", [(k, v, pc(O[d["code"] == k][:, 10].tolist()), pc(O[q, t][d["code"] == k].tolist()), round(100 * float(O[d["code"] == k][other[d["code"] == k]].mean()), 1)) for k, v in by])
        # any code of the book, the right colour: is there one that reads it?
    # the push that the training loss itself gives to the names: gradient at the ten colours, right against the mean of the others, first place on colour tasks, second place on painting tasks
    pushed = {}
    for name, tasks, k in (("which, colour tasks", EASY, 0), ("do, painting tasks", [g for g in D["train"] if all(len(set(y[x != y].tolist())) == 1 and (x != y).any() for x, y, _ in g)], 1)):
        r = random.Random(77); G_ = []; was = s.names
        for z in range(6):
            b = ready(cuda(batch(r.sample(tasks, 24), r, True, True, ask=2))); keep = []
            def names_(st, table): out = was(st, table).detach().requires_grad_(); keep.append(out); return out
            s.names = names_
            with amp(): l, *_ = losses(b, 0, .62)
            g_ = torch.autograd.grad(l, keep[0])[0][:, k]; t = torch.full((24,), -1, device=DEV); at = b["marks"] if k == 0 else b["x"] != b["y"]; t[b["task"][b["seq"][at]]] = (b["x"] if k == 0 else b["y"])[at].long(); q = torch.arange(24, device=DEV); rest_ = (g_.sum(1) - g_[q, t]) / 9; G_.append(torch.stack((rest_ - g_[q, t], g_.std(1), (g_.argmin(1) == t).float()), 1))
        s.names = was; G_ = torch.cat(G_); say("push of the loss toward the right colour,", name, ": mean", f"{float(G_[:, 0].mean()):.2e}", "+-", f"{float(G_[:, 0].std() / len(G_) ** .5):.2e}", "| spread over the ten colours in one task", f"{float(G_[:, 1].mean()):.2e}", "| the right one is pushed most in %", round(100 * float(G_[:, 2].mean()), 1), "(chance 10), tasks", len(G_))
    say(f"{time.time() - T0:.0f} s, peak {torch.cuda.max_memory_reserved() / 2**30:.1f} GiB")
