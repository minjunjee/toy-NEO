"""compare_small.py <file> <file> [usual]   two checkpoints of small_run.py: network, optimizer, schedule, random state. usual: only what a run without the two steps has"""
import sys, torch
a, b = (torch.load(f, map_location="cpu", weights_only=False) for f in sys.argv[1:3]); usual = "usual" in sys.argv
def same(x, y, at=""):
    if isinstance(x, torch.Tensor): return [(at, 0.0 if torch.equal(x, y) else float((x.double() - y.double()).abs().max()), x.numel())]
    if isinstance(x, dict): assert x.keys() == y.keys(), (at, x.keys() ^ y.keys()); return [r for k in x for r in same(x[k], y[k], f"{at}.{k}")]
    if isinstance(x, (list, tuple)): assert len(x) == len(y), at; return [r for i, (p, q) in enumerate(zip(x, y)) for r in same(p, q, f"{at}[{i}]")]
    return [(at, 0.0 if x == y or repr(x) == repr(y) else 1.0, 1)]
w = lambda c: {k: v for k, v in c["model_state"].items() if not (usual and k.startswith("lists."))}; n = len(a["optimizer_state"]["param_groups"]) if not usual else min(len(c["optimizer_state"]["param_groups"]) for c in (a, b)); many = min(sum(len(g["params"]) for g in c["optimizer_state"]["param_groups"][:n]) for c in (a, b))
def opt(c): s = c["optimizer_state"]; return {"state": {k: v for k, v in s["state"].items() if k < many}, "groups": [{k: v for k, v in g.items()} for g in s["param_groups"][:n]]}
R = {"weights": same(w(a), w(b)), "optimizer": same(opt(a), opt(b)), "random": same({k: v for k, v in a["rng_state"].items() if k in ("torch", "cuda")}, {k: v for k, v in b["rng_state"].items() if k in ("torch", "cuda")}), "epoch, step": same((a["epoch"], a["global_step"]), (b["epoch"], b["global_step"]))}
print("; ".join(f"{k}: {sum(q[2] for q in r)} numbers, {'all the same to the last bit' if all(q[1] == 0 for q in r) else 'DIFFERENT, at most ' + format(max(q[1] for q in r), '.2e') + ' in ' + str([q[0] for q in r if q[1]][:3])}" for k, r in R.items())); sys.exit(any(q[1] for r in R.values() for q in r))
