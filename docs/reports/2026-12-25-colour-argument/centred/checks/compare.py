import sys, torch
a, b = (torch.load(f"{k}/seen.pt", weights_only=False) for k in sys.argv[1:3]); at = dict(first="first", end="end")[sys.argv[3]]
A, B = a[at], b[at] if len(sys.argv) < 5 else b[sys.argv[4]]
eq = lambda x, y: torch.equal(x, y) if isinstance(x, torch.Tensor) else x == y  # noqa: E731
print("optimizer: tensors only in one:", sorted(set(A["optimizer"]) ^ set(B["optimizer"])))
bad = [(n, k) for n in A["optimizer"] if n in B["optimizer"] for k in A["optimizer"][n] if not eq(A["optimizer"][n][k], B["optimizer"][n].get(k))]; print("common tensors", len(set(A["optimizer"]) & set(B["optimizer"])), "entries of the optimizer not the same:", bad[:8], len(bad))
bad = [n for n in A["model"] if n in B["model"] and not eq(A["model"][n], B["model"][n])]; print("weights and buffers in both", len(set(A["model"]) & set(B["model"])), "not the same:", len(bad), bad[:5], "only in one:", sorted(set(A["model"]) ^ set(B["model"])))
print("random state the same:", eq(A["rng"], B["rng"]), "| step size of every group, epochs 100 to 330 in halves, the same:", A["schedule"] == B["schedule"], "| muon counter", A["muon"], B["muon"])
print("step size at epochs 100, 200, 250, 300, 329:", [[round(v, 6) for v in sorted(set(A["schedule"][2 * (e - 100)]))] for e in (100, 200, 250, 300, 329)])
new = {n: {k: (float(v.abs().max()) if isinstance(v, torch.Tensor) else v) for k, v in s.items() if k != "_more"} for n, s in (A["optimizer"] | B["optimizer"]).items() if n in ("program.ask", "program.key", "program.none", "program.lean")}; print("new tensors:", new)
x, y = a["said"], b["said"]; print("start steps", x["start_step"], y["start_step"])
n = min(len(x["questions"]), len(y["questions"])) if at == "first" else 0
if n:
    import itertools
    same = whole = demos = total = 0
    for s, t in zip(itertools.chain(*x["questions"]), itertools.chain(*y["questions"])):
        total += 1; whole += s == t; demos += len(s) == len(t)
        ends = [i for i, v in enumerate(s) if v == 13] if False else None
        differ = [i for i, (u, v) in enumerate(zip(s, t)) if u != v]; same += not differ or max(differ) < len(s)
        first = max(differ, default=-1); print("  sequence", total, "tokens", len(s), len(t), "differing", len(differ), "the last of them at", first, "of", len(s), "; grid marks the same:", all((u >= 10 or v >= 10) <= (u == v) for u, v in zip(s, t)))
print("losses", [(round(p[1], 5), round(q[1], 5)) for p, q in zip(x["losses"], y["losses"])])
