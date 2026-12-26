"""place_alone.py   No training of the network or of the steps: only the four small tensors with which "which" names a colour are fitted by the telling, on the states the network of 1,855 has now. Do the marks suffer when the colour comes to be named right and nothing else moves?"""
import sys, os; os.environ["NAME"] = "_right"; os.environ["FIRST"] = "0"; H_ME = os.path.dirname(os.path.abspath(__file__)); t2 = open(H_ME + "/train.py").read(); sys.argv = ["train.py", "colour", "1", "place_alone"]; __file__ = H_ME + "/train.py"
exec(compile(t2[:t2.rindex('if __name__ == "__main__":')], __file__, "exec")); torch.cuda.set_per_process_memory_fraction(6 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
build_all(); c = torch.load(ME + ".pt", map_location=DEV, weights_only=False); m.load_state_dict(c["model"]); s.load_state_dict(c["steps"]); s.seen = c["i"]; m.eval(); s.eval(); EASY = [g for g in D["train"] if one_colour(g)]; look("before"); say("  all 402 held", foreign(HELD))
m.eval(); s.eval(); S__, Y__, T__ = [], [], []; was = s.names; s.names = lambda st, table: (S__.append(st.detach()), was(st, table))[1]; r = random.Random(3)
with torch.no_grad(), amp():
    for _ in range(3):
        for z in range(0, len(EASY), 40): b = ready(cuda(batch(EASY[z:z + 40], r, True, False, guess=False))); read(b, False); t = torch.zeros(len(b["asks"]), dtype=torch.long, device=DEV); t[b["seq"][b["marks"]]] = b["x"][b["marks"]].long(); Y__.append(t); T__.append(b["table"])
s.names = was; X, Y, T_ = torch.cat(S__), torch.cat(Y__), torch.cat(T__); place = [s.ask, s.key, s.none, s.lean]; opt = torch.optim.AdamW(place, lr=1e-3, weight_decay=.01); torch.manual_seed(0)
for i in range(1, 201):
    at = torch.randint(len(X), (12,), device=DEV); s.names(X[at], T_[at]); l = F.nll_loss(s.likely[:, 0].clamp(min=1e-6).log(), Y[at]); opt.zero_grad(); l.backward(); opt.step()
    if i in (50, 100, 200): say("after", i, "steps of 12 told tasks, loss", round(float(l), 3)); look(f"place alone, {i}"); say("  all 402 held", foreign(HELD)); m.eval(); s.eval()
say(f"{time.time() - T0:.0f} s")
