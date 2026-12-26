"""named.py <network> <arm>   The colour the first place names, in the QUESTION's naming as step 1 gets it, against the colour of the marked cells of the asked pictures, read from the tokens. Practised tasks and ordinary one-colour tasks, by whether question or demonstrations use a held name. Nothing is trained."""
import sys, os, pickle, random, collections
NETW, ARM_ = sys.argv[1], sys.argv[2]; HERE_ = os.path.dirname(os.path.abspath(__file__)); os.environ.update(TAKE="right", FIRST="1000", MIX="1", PRACTICE="8", TELL="1", WEIGHT=".1"); f_ = os.path.abspath(HERE_ + "/../gate3/gate3.py"); sys.argv = [f_, ARM_, "1", "3000"]; __file__ = f_; t_ = open(f_).read(); exec(compile(t_[:t_.rindex('if __name__ == "__main__":')], f_, "exec"))
torch.cuda.set_per_process_memory_fraction(7 * 2**30 / torch.cuda.get_device_properties(0).total_memory); torch.backends.cuda.matmul.allow_tf32 = True; build_all(); c = torch.load(NETW, map_location=DEV, weights_only=False); m.load_state_dict(c["model"]); s.load_state_dict(c["steps"]); s.seen = c["i"]; m.eval(); s.eval()
def look(batches, name):
    R = []
    for b0 in batches:
        n = len(b0["asks"]); b = ready(cuda(b0))
        with torch.no_grad(), amp(): v, _ = read(b); h = s.nearest(v)
        got = (h[:, 0] // B_).tolist(); cu = [0] + b0["many"].cumsum(0).tolist(); x = b["x"].cpu()
        for i in range(n):
            q = slice(cu[2 * i], cu[2 * i + 2]); u = x[q][b0["marks"][q]].unique().tolist(); w = int(b0["word"][i]) if "word" in b0 else -1
            if w >= 0 and WORDS[w] != "a colour": R.append(("no colour, names none", got[i] == 10)); continue
            if w < 0 and len(u) != 1 or (w < 0) != (name == "ordinary"): continue
            assert len(u) == 1; a, d = u[0], int(b0["table"][i][u[0]]); assert w < 0 or d == int(b0["wanted"][i]); R.append(("demonstrations call it 3 or 5" if d in HC else "question calls it 3 or 5" if a in HC else "neither name is held", got[i] == a))
    out = collections.defaultdict(list); [out[k].append(v) for k, v in R]; print("  ", name, {k: (len(v), "right", pc(v), "%") for k, v in sorted(out.items())}, flush=True)
print(os.path.basename(NETW), c["i"], "updates"); look(pickle.load(open(HERE_ + "/out/gate3_2104_p8.pkl", "rb"))[0][:45], "practised")
r = random.Random(77); EASY = [g for g in D["train"] if one_colour(g)]; look([batch(r.sample(EASY, 24), r, True, True, ask=ASK) for _ in range(40)], "ordinary"); print("peak GiB", round(torch.cuda.max_memory_reserved() / 2**30, 1))
