"""read every code of one network once, own loops, saved to codes_<name>.pkl; the counting is done elsewhere on the processor"""
import sys, os, pickle, random
H = os.path.dirname(os.path.abspath(__file__)); NETF, NAME_, ARM_ = sys.argv[1:4]; os.environ["PRACTICE"] = "0"; os.environ["TELL"] = "0"
sys.argv = ["gate3.py", ARM_, "1", "3000"]; __file__ = H + "/gate3.py"; t = open(__file__).read(); exec(compile(t[:t.rindex('if __name__ == "__main__":')], __file__, "exec"))
torch.cuda.set_per_process_memory_fraction(6 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
build_all(); c = torch.load(NETF, map_location=DEV, weights_only=False); m.load_state_dict(c["model"]); s.load_state_dict(c["steps"]); s.seen = c["i"]; m.eval(); s.eval(); print("updates", c["i"], flush=True)
def go(tasks, shown, give=None):
    """codes (number, colour), marks right, answer right, marks; each part of 32 tasks, another size than the exam's"""
    C, M, R, A = [], [], [], []
    for i in range(0, len(tasks), 32):
        with torch.no_grad(), amp():
            b = ready(cuda(batch(tasks[i:i + 32], random.Random(1), False, False, shown=shown, guess=False))); v, _ = read(b, False); h = s.nearest(v)
            if give is not None: h = h.clone(); h[:, 0] = torch.tensor(give[i:i + 32], device=DEV)
            e = torch.stack([s.entry(0, h[:, 0]), s.entry(1, h[:, 1])], 1); a = s.mark(step(b, e, 0))[:, 0].float() > 0; y = paint(step(b, e, 1, a.float()), b["x"]).argmax(-1)
        n = b["many"].tolist(); C += h.tolist()
        for z, w, p, q in zip(a.split(n), b["marks"].split(n), y.split(n), b["y"].split(n)): M.append(z.cpu().numpy()); R.append(bool((z == w).all())); A.append(bool((p == q).all()))
    return np.array(C), np.array(R), np.array(A), M
out = {}; known, new = exam_tasks(); out["known"] = [(w, z, d) for w, z, d, _ in known]; out["new"] = [(w, z, d, g) for w, z, d, g in new]; out["known_tasks"] = [g for *_, g in known]
out["h_known"] = go([g for *_, g in known], 3); out["h_new"] = go([g for *_, g in new], 3); out["held"] = go(HELD, 3)
T = Q["tasks"]; keys = sorted(T, key=str); random.Random(1).shuffle(keys); keys = keys[:600]; out["keys"] = keys; out["hand"] = go([T[k] for k in keys], 4)
W = np.array([k[0] for k in known]); com = {}
for w in dict.fromkeys(W): v, n = np.unique(out["h_known"][0][W == w, 0] % 256, return_counts=True); com[w] = int(v[n.argmax()])
mine = [k for k in new if k[0] in com]; give = [com[w] + 256 * (int(z.split("=")[1]) if "=" in z else 10) for w, z, d, g in mine]; out["com"] = com; out["fixed"] = go([k[3] for k in mine], 3, give); out["mine"] = [(w, z, d, g) for w, z, d, g in mine]
pickle.dump(out, open(f"{H}/codes_{NAME_}.pkl", "wb")); print("done", round(time.time() - T0), "s", torch.cuda.max_memory_reserved() / 2**30)
