"""processor: names.py <net> <part of 12>: the two codes read for hand-made tasks"""
import sys, os; os.environ["SMOKE"] = "cpu"; net, part = sys.argv[1], int(sys.argv[2]); sys.argv = ["trial.py", "paste", "1"]
text = open("half.py").read() if net == "half" else None
if net == "half": sys.argv = ["half.py", "1"]; exec(compile(text[:text.rindex('if __name__ == "__main__":')], os.path.abspath("half.py"), "exec"))
else: src = open("trial.py").read(); exec(compile(src[:src.index('if __name__ == "__main__":')], os.path.abspath("trial.py"), "exec"))
torch.set_num_threads(6); build_all(); c = torch.load(f"{HERE}/{net}.pt", map_location="cpu"); m.load_state_dict(c["model"]); s.load_state_dict(c["steps"]); m.eval(); s.eval(); T = Q["tasks"]; r = random.Random(0)
keys = sorted({q[n] for q in Q["squares"] for n in ("donor", "want", "host")}, key=str); random.Random(1).shuffle(keys); keys = keys[:600][part::12]; out = {}
with torch.no_grad():
    for i in range(0, len(keys), 10): ks = keys[i:i + 10]; b = ready(batch([T[k] for k in ks], r, False, False, shown=4, guess=False)); out.update(zip(ks, s.nearest(read(b, False)[0]).tolist()))
pickle.dump({k: (Q["names"][k], v) for k, v in out.items()}, open(f"logs/names_{net}_{part}.pkl", "wb"))
