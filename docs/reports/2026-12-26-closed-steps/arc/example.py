"""processor: single squares worked through with the network arm *paste* left: codes read, the answer with the donor's second code over the right marks"""
import sys, os; os.environ["SMOKE"] = "cpu"; which = [int(v) for v in sys.argv[1:]]; sys.argv = ["trial.py", "paste", "1"]
src = open("trial.py").read(); exec(compile(src[:src.index('if __name__ == "__main__":')], os.path.abspath("trial.py"), "exec"))
build_all(); c = torch.load(f"{HERE}/paste.pt", map_location="cpu"); m.load_state_dict(c["model"]); s.load_state_dict(c["steps"]); m.eval(); s.eval(); T = Q["tasks"]; r = random.Random(0)
with torch.no_grad():
    for i in which:
        q = Q["squares"][i]; ks = [q[n] for n in ("host", "donor", "want", "wrong")]; b = ready(batch([T[k] for k in ks], r, False, False, shown=4, guess=False)); h = s.nearest(read(b, False)[0]).tolist(); b = ready(batch([T[q["want"]]] * 3, r, False, False, shown=4, guess=False)); w = T[q["want"]][4][0].shape[1]
        e = F.normalize(s.codes[1], dim=-1)[torch.tensor([h[2][1], h[1][1], h[3][1]])][:, None].expand(-1, 2, -1); y = paint(step(b, e, 1, b["marks"].float()), b["x"]).argmax(-1); ok = (summed(y != b["y"], b) == 0).tolist()
        say(i, {n: (Q["names"][k], v) for n, k, v in zip(("host", "donor", "want", "wrong"), ks, h)}, "right with the code of want, donor, wrong:", ok); a = y[b["seq"] == 1].view(-1, w); [say("   ", "".join("." if v == 0 else str(v) for v in row)) for row in a.tolist()]
