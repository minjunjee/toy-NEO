"""Is a run's update the same when its whole loss is divided by another number? The project's own NorMuon and AdamW updates and its clipping, on random gradients. And: the share of the answers' loss that stays with the ordinary sequences."""
import sys; sys.dont_write_bytecode = True; sys.path.insert(0, "/data/minjun_dev/toy-NEO/arc/external/mdlARC_neo_bank/src")
import re, torch, ast
src = open("/data/minjun_dev/toy-NEO/arc/external/mdlARC_neo_bank/src/train.py").read(); t = ast.parse(src); ns = {"torch": torch}
for n in t.body:
    if isinstance(n, ast.FunctionDef) and n.name in ("_zeropower_via_newtonschulz5", "_normuon_update", "_adam_update"): exec(compile(ast.Module([n], []), "t", "exec"), ns)
torch.manual_seed(0); G = [torch.randn(384, 384) @ torch.diag(torch.logspace(0, -2, 384)) for _ in range(20)]
for k in (0.62, 0.3):
    out = []
    for s in (1.0, k):
        m, v = torch.zeros(384, 384), torch.zeros(384, 1); a, b = torch.zeros(384, 384), torch.zeros(384, 384)
        for i, g in enumerate(G): u = ns["_normuon_update"](s * g.clone(), m, v); w = ns["_adam_update"](s * g, a, b, i + 1, (0.9, 0.99), 1e-10)
        out.append((u.clone(), w.clone()))
    print("loss times", k, "relative change of the update: NorMuon %.4f AdamW %.6f" % tuple(float((p - q).norm() / p.norm()) for p, q in zip(*out)))
o, b, new = 535630 / 100, (654297 - 535630) / 100, 24
ans = 8 * 89.1 + 8 * 84.06 + 8 * 89.1
# answer tokens of a grid: the cells, the ends of lines and the end; sizes.log counts tokens of a grid (picture, drawing, answer)
print("answer tokens a batch: ordinary", o, "bank", b, "24 new ones", ans, "| ordinary share now", round(o / (o + b), 3), "then", round(o / (o + b + ans), 3))
