"""meaning.py <half | whole>   What do the 256 first codes of the gate's network mean? Every first code is carried out on all four pictures of the 402 held tasks (choice can be named) and of the 400 held tasks of the trial.
-> meaning_<arm>.pkl: marks right for (task, code) on the three shown pairs and on the asked picture; the code that was read; how often a code marks exactly the cells of each library choice."""
import sys, os; WAY = sys.argv[1]; F_ = "/tmp/claude-1005/-home-minjun-dev-probefree-darkhole-/6fc75ba4-ff2e-53f3-9940-d34b112b8298/scratchpad/closed_steps/final/arc"; OUT = os.path.dirname(os.path.abspath(__file__))
sys.argv = ["gate.py", WAY, "1", "3000"]; src = open(F_ + "/gate.py").read(); __file__ = F_ + "/gate.py"; exec(compile(src[:src.rindex('if __name__ == "__main__":')], F_ + "/gate.py", "exec"))
torch.cuda.set_per_process_memory_fraction(8 * 2**30 / torch.cuda.get_device_properties(0).total_memory); torch.backends.cuda.matmul.allow_tf32 = True
build_all(); c = torch.load(f"{OUT}/gate_{WAY}.pt", map_location=DEV, weights_only=False); m.load_state_dict(c["model"]); s.load_state_dict(c["steps"]); m.eval(); s.eval(); t0 = time.time(); res = {}
code = F.normalize(s.codes[0].detach(), dim=-1)
with torch.no_grad(), amp():
    for name, tasks in (("nameable", HELD), ("usual", D["held"][:400])):
        right, own, marks = [], [], []; r = random.Random(5)
        for i in range(0, len(tasks), 10):
            T = [g[:4] for g in tasks[i:i + 10]]; b = ready(cuda(batch(T, r, False, False, guess=False))); own += s.nearest(read(b, False)[0]).tolist()
            q = ready(cuda(batch([[*[p for k, p in enumerate(g) if k != j], g[j]] for g in T for j in range(4)], r, False, False, guess=False))); n = len(q["many"]); R = []; M = []
            for z in range(256):
                a = s.mark(step(q, code[z][None, None].expand(n, 2, -1), 0))[:, 0].float() > 0; R.append(summed(a != q["marks"], q) == 0); M.append(a)
            right.append(torch.stack(R, 1).view(-1, 4, 256).cpu()); M = torch.stack(M, 1).cpu().numpy(); at = np.cumsum([0] + q["many"].tolist()); marks += [np.packbits(M[x:y], 0) for x, y in zip(at, at[1:])]
        res[name] = dict(right=torch.cat(right).numpy(), own=np.array(own), marks=marks); pickle.dump(res, open(f"{OUT}/meaning_{WAY}.pkl", "wb")); say(name, len(own), f"{time.time() - t0:.0f} s"); x = res[name]["right"]; o = res[name]["own"][:, 0]; k = np.arange(len(o)); shown = x[:, :3].all(1); say("  own code: asked right", 100 * x[k, 3, o].mean(), "| shown three right", 100 * shown[k, o].mean(), "| some code right on the three shown", 100 * shown.any(1).mean(), "| and the first such on the asked", 100 * np.mean([x[i, 3, np.argmax(shown[i])] if shown[i].any() else 0 for i in k]))
res["use"] = s.use[0].cpu().numpy(); res["codes"] = code.float().cpu().numpy(); pickle.dump(res, open(f"{OUT}/meaning_{WAY}.pkl", "wb")); say("peak", torch.cuda.max_memory_reserved() / 2**30)
