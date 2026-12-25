from trained import *
import cProfile, pstats
e = Run(sys.argv[1]); lib = library(e.tag, REPORTS, "library_bank"); r = random.Random(0); torch = e.torch
ps = [p for t in sorted(e.own) for p in e.own[t] if tokens(p["input"]) + tokens(p["output"]) <= 250]; ps = r.sample(ps, 20); items = [(p["input"], p["output"], d) for p in ps for d in lib]; e.check(items[:500])
print("tokens an item", np.mean([tokens(x) + tokens(y) + 8 for x, y, _ in items]))
def timed(what, f):
    pr = cProfile.Profile(); t = time.time(); pr.enable(); f(); torch.cuda.synchronize(); pr.disable(); print(what, len(items), round(time.time() - t, 1), "s", flush=True); pstats.Stats(pr).sort_stats("cumtime").print_stats(28)
timed("checks", lambda: e.check(items))
e.apply([(x, d) for x, _, d in items[:200]]); timed("writes", lambda: e.apply([(x, d) for x, _, d in items], slots=60000, rows=512))
