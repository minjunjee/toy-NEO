"""processor: do cells, marks, answers, pasted things and the guess stand in the same order? how often does a twin find room?"""
import sys, os; os.environ["SMOKE"] = "cpu"; sys.argv = ["trial.py", "paste", "1"]
src = open("trial.py").read(); exec(compile(src[:src.index('if __name__ == "__main__":')], os.path.abspath("trial.py"), "exec"))
r = random.Random(0)
for _ in range(20):
    b = ready(batch(r.sample(D["train"], 6), r, True, True, ask=2)); p = b["put"]; assert (b["x"][~p] == b["x2"][~p]).all() and (b["y"][~p] == b["y2"][~p]).all() and (b["x2"][p] == b["y2"][p]).all() and not (p & b["marks"]).any()
    q = b["alone"]; pl = q["prefix_layout"]["code_once_plan"]; rows = pl["demo_rows"]; seq = pl["pair_sequence"]; n = torch.bincount(seq); start = torch.cumsum(n, 0) - n; place = torch.arange(len(seq)) - start[seq]; asked = place >= (n - b["asks"])[seq]
    ids = q["input_ids"][rows]; pair = pl["pair_in_demo"]; z = q["positions_3d"][rows][:, 2]; first = z == torch.full((len(seq),), 10**6, dtype=z.dtype).index_reduce_(0, pair, z, "amin")[pair]; assert (ids[(ids < 10) & asked[pair] & first] == b["x"]).all(); ch = b["x"] != b["y"]; assert ch.any()
print("all in the same order")
T = [edited(x, y, m, D["train"][0][0][0], r, 1.0, 0.0)[2].any() for g in D["held"] for x, y, m in g[3:4]]; print("held tasks where a twin finds room", round(100 * np.mean(T), 1), "%")
T = [edited(x, y, m, r.choice(D["train"])[0][0], r)[2].any() for g in D["train"][:2000] for x, y, m in g[3:4]]; print("training questions with something pasted", round(100 * np.mean(T), 1), "%")
g = next(g for g in D["held"] if edited(*g[3], g[0][0], random.Random(3), 1.0, 0.0)[2].any()); x, y, m = g[3]; a, b_, u = edited(x, y, m, x, random.Random(3), 1.0, 0.0); show = lambda v: ["".join("." if c == 0 else str(int(c)) for c in w) for w in v]
for q in zip(show(x), show(m), show(a), show(b_), show(y)): print("  ".join(q))
import time; t = time.time(); [pickle.dumps(batch(r.sample(D["train"], 24), r, True, True, ask=2)) for _ in range(5)]; print("a batch takes one process", round((time.time() - t) / 5, 2), "s")
