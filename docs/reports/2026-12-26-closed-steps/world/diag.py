"""Where an arm breaks, by part.   python -B diag.py <run> [cpu|cuda]"""
import sys, torch, numpy as np, measure
from net import *


def open_run(name, dev):
    c = torch.load(f"{measure.HERE}/out/{name}.pt", map_location=dev); a = c["args"]
    M = Neo(a["arm"], a["k"], a["loops"], a["book"], a["d"], 4, a["layers"], a["read_layers"], skip=bool(a["skip"]), marks=a["marks"], noise=a["noise"], see=bool(a["see"]), vq=a.get("vq", 0) > 0, share=a.get("share", 0), apart=a.get("apart", 0), ink=a.get("ink", 0))
    M.load_state_dict(c["model"], strict=False); return M.to(dev).eval(), a


def entropy(c): p = np.bincount(c) / len(c); p = p[p > 0]; return -(p * np.log2(p)).sum()


if __name__ == "__main__":
    dev = sys.argv[2] if len(sys.argv) > 2 else "cpu"; torch.set_num_threads(16)
    M, a = open_run(sys.argv[1], dev); D = measure.load(dev); R = D["R"]
    r, c, ok = measure.rules_mark(M, D); print({k: round(100 * v, 1) for k, v in r.items()})
    w, d = D["which"].cpu().numpy(), D["do"].cpu().numpy(); ok = ok.cpu().numpy(); held = D["held"].cpu().numpy(); c = c.cpu().numpy(); t = (w >= 0) & ~held; kinds = R["kinds"]
    kd = np.array([kinds.index(R["kind"][i]) if i >= 0 else -1 for i in d])
    print("right by which x kind (trained rules)"); print(" " * 31 + " ".join(f"{k[:6]:>6}" for k in kinds) + "    all")
    for i, name in enumerate(R["which"]):
        print(f"{name:30s} " + " ".join(f"{100 * ok[t & (w == i) & (kd == j)].mean():6.0f}" if (t & (w == i) & (kd == j)).any() else "     ." for j in range(len(kinds))) + f" {100 * ok[t & (w == i)].mean():6.0f}")
    print(f"{'all':30s} " + " ".join(f"{100 * ok[t & (kd == j)].mean():6.0f}" for j in range(len(kinds))))
    for p in range(c.shape[1]):
        q = c[t, p]; H = entropy(q)
        mi = lambda v: entropy(q) + entropy(v) - entropy(q * 1000 + v)
        sh = np.random.default_rng(0).permutation(len(q))
        print(f"place {p}: {len(set(q))} codes, {H:.1f} bits; shares with which {mi(w[t]) - (entropy(q) + entropy(w[t][sh]) - entropy(q * 1000 + w[t][sh])):.2f} of {entropy(w[t]):.1f}, with what is done {mi(d[t]) - (entropy(q) + entropy(d[t][sh]) - entropy(q * 1000 + d[t][sh])):.2f} of {entropy(d[t]):.1f} bits")
