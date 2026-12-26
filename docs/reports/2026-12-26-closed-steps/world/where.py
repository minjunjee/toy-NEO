"""(Rules with "keep only" are left out of the counts: the winner writes "keep only those with a hole" as "erase those without a hole", so the truly chosen cells are not its state there.)
Where rules of parts break in an arm with marks: reading, choice of codes, or carrying out.   python -B where.py <run> [cpu|cuda]   -> out/<run>_where.json
For every "which" and every "do" the best single code is looked for on the shown pairs (all codes in use at that place are tried, with the true chosen cells); everything is counted on the asked pair."""
import json, sys, torch, torch.nn.functional as F, measure
from diag import open_run
from net import V
name, dev = sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "cpu"
if dev == "cpu": torch.set_num_threads(8)
else: torch.cuda.set_per_process_memory_fraction(4.5 * 2 ** 30 / torch.cuda.get_device_properties(0).total_memory)
M, a = open_run(name, dev); D = measure.load(dev); R = D["R"]; torch.manual_seed(0)
c = measure.by(lambda s: M.read(D["x"][s, :3], D["y"][s, :3]), len(D["x"])); p = D["which"] >= 0
pool = [u[n >= 6] for u, n in (c[p & ~D["held"], j].unique(return_counts=True) for j in range(2))]
one = lambda x: F.one_hot(x.long(), V).float()
def first(code, x):                                      # marks after step 1
    def f(s): st = []; M.carry(torch.stack((code[s], code[s] * 0 + M.book // 2), 1), x[s], states=st); return st[0][1][..., 0]
    return measure.by(f, len(x))
def second(code, x, sel): return measure.by(lambda s: M.carry(torch.stack((code[s] * 0, code[s]), 1), x[s], start=(one(x[s]), sel[s][..., None].float()), first=1), len(x))
exact = lambda m, x, sel: ((m == sel) | (x == 0) | (x == 10)).all(-1)
bw, bd, rate_w, rate_d = {}, {}, {}, {}
for part, n in (("which", 18), ("do", 22)):
    for v in range(n):
        t = ((D[part] == v) & p & ~D["held"]).nonzero()[:, 0]; t = t[torch.randperm(len(t), device=dev)[:16]]; x, y, s = (D[k][t][:, :3].flatten(0, 1) for k in ("x", "y", "sel")); P = pool[part == "do"]; n_ = len(x)
        C = P.repeat_interleave(n_); X, Y, S = x.repeat(len(P), 1), y.repeat(len(P), 1), s.repeat(len(P), 1)
        ok = (exact(first(C, X), X, S) if part == "which" else (second(C, X, S) == Y).all(-1)).view(len(P), n_).float().mean(1); b = int(ok.argmax())
        (bw if part == "which" else bd)[v] = int(P[b]); (rate_w if part == "which" else rate_d)[v] = round(100 * float(ok[b]), 1)
x, y, s = D["x"][:, 3], D["y"][:, 3], D["sel"][:, 3]; T = lambda b, q: torch.tensor([b.get(int(i), 0) for i in q], device=dev)
W, O = T(bw, D["which"]), T(bd, D["do"]); full = lambda q: measure.by(lambda i: (M.carry(q[i], x[i]) == y[i]).all(-1), len(x))
mk = exact(first(c[:, 0], x), x, s); mb = exact(first(W, x), x, s)
rows = dict(read=full(c), read_which_marks_right=mk, true_cells_and_read_do=(second(c[:, 1], x, s) == y).all(-1), best_which_marks_right=mb, best_which_and_read_do=full(torch.stack((W, c[:, 1]), 1)),
            read_which_and_best_do=full(torch.stack((c[:, 0], O), 1)), true_cells_and_best_do=(second(O, x, s) == y).all(-1), best_which_and_best_do=full(torch.stack((W, O), 1)))
nk = D["do"] != [i for i, n_ in enumerate(R["do"]) if "keep" in n_][0]
good = torch.tensor([rate_w.get(int(i), 0) >= 90 for i in D["which"]], device=dev); out = dict(run=name)
for tag, q in (("trained", p & nk & ~D["held"]), ("never met", p & nk & D["held"]), ("trained, which has a code", p & nk & ~D["held"] & good), ("never met, which has a code", p & nk & D["held"] & good), ("trained, which has no code", p & nk & ~D["held"] & ~good), ("never met, which has no code", p & nk & D["held"] & ~good)):
    out[tag] = {k: round(100 * v[q].float().mean().item(), 1) for k, v in rows.items()}; out[tag]["n"] = int(q.sum()); print(tag, out[tag])
out["which"] = {R["which"][v]: [bw[v], rate_w[v]] for v in bw}; out["do"] = {R["do"][v]: [bd[v], rate_d[v]] for v in bd}
print("best code of every which, marks exactly right on shown pairs %:", "; ".join(f"{k} {v[0]}: {v[1]}" for k, v in out["which"].items())); print("best code of every do, right from the true cells %:", "; ".join(f"{k} {v[0]}: {v[1]}" for k, v in out["do"].items()))
json.dump(out, open(f"{measure.HERE}/out/{name}_where.json", "w"), indent=1)
