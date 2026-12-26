"""processor: threshold.py <net> <part of 12>: step 1's number for every cell of the asked picture, 400 held tasks"""
import sys, os; os.environ["SMOKE"] = "cpu"; net, part = sys.argv[1], int(sys.argv[2]); sys.argv = ["trial.py", "paste", "1"]
if net == "half": text = open("half.py").read(); sys.argv = ["half.py", "1"]; exec(compile(text[:text.rindex('if __name__ == "__main__":')], os.path.abspath("half.py"), "exec"))
else: src = open("trial.py").read(); exec(compile(src[:src.index('if __name__ == "__main__":')], os.path.abspath("trial.py"), "exec"))
torch.set_num_threads(6); build_all(); c = torch.load(f"{HERE}/{net}.pt", map_location="cpu"); m.load_state_dict(c["model"]); s.load_state_dict(c["steps"]); m.eval(); s.eval(); r = random.Random(5); out = {}
ks = list(range(400))[part::12]
with torch.no_grad():
    for i in range(0, len(ks), 9):
        w = ks[i:i + 9]; b = ready(batch([D["held"][k] for k in w], r, False, False, guess=False)); v, _ = read(b, False); a = s.mark(step(b, s.settle(v, s.nearest(v))[0], 0))[:, 0].float()
        for k, u, t, x in zip(w, a.split(b["many"].tolist()), b["marks"].split(b["many"].tolist()), b["x"].split(b["many"].tolist())): out[k] = (u.numpy(), t.numpy(), x.numpy(), D["held"][k][3][0].shape)
pickle.dump(out, open(f"logs/threshold_{net}_{part}.pkl", "wb"))
