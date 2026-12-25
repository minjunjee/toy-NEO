from trained import *
import pickle, cProfile, pstats
H = Path(__file__).resolve().parent; e = Run(sys.argv[1]); D = pickle.load(open(H / "data/ops.pkl", "rb")); per = json.loads((H / f"out/programs-{e.tag}.json").read_text())["per"]
own = sorted({tuple(v["program"]) for v in per.values()})[:40]; items = [(x, y, d) for i in list(D["ops"])[:120:2] for _, x, y in D["ask"][i][True][:4] for d in own]
r = random.Random(1); few = r.sample(items, 600); a = e.check(few)[0]
slow = np.zeros(len(few), bool)
for q, ok, _ in e.answers([e.question(None, x, y, d, key=i) for i, (x, y, d) in enumerate(few)]): slow[q["key"]] = ok
print("the same answers", (a == slow).mean(), a.sum())
c = cProfile.Profile(); t = time.time(); c.enable(); e.check(items); c.disable(); print(len(items), "checks", round(time.time() - t, 1), "s"); pstats.Stats(c).sort_stats("cumtime").print_stats(22)
