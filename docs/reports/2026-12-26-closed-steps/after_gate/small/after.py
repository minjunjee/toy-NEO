"""what the parts do in a finished run (processor).   python -B after.py <run> [<folder with out/>]"""
import os, sys
if sys.argv[1] == "F_s2" and len(sys.argv) > 2:   # this place in the turn is used for the cost test instead
    os.chdir("../arc"); f = os.open("cost.txt", os.O_WRONLY | os.O_CREAT | os.O_TRUNC); os.dup2(f, 1); os.dup2(f, 2); os.execv(sys.executable, [sys.executable, "-B", "cost.py"])
import json, time, numpy as np, torch, torch.nn.functional as F
import measure
from net import Neo, V
dev = "cuda"; torch.cuda.set_per_process_memory_fraction(4.4 * 2 ** 30 / torch.cuda.get_device_properties(0).total_memory); name = sys.argv[1]; where = sys.argv[2] if len(sys.argv) > 2 else "."
z = torch.load(f"{where}/out/{name}.pt", map_location=dev); A = z["args"]
M = Neo(A["arm"], A["k"], A["loops"], A["book"], A["d"], 4, A["layers"], A["read_layers"], skip=bool(A["skip"]), marks=A["marks"], noise=A["noise"], see=bool(A["see"]), vq=A["vq"] > 0, share=A["share"], apart=A["apart"], ink=A["ink"]); M.load_state_dict(z["model"]); M.to(dev).eval(); M.look = bool(A.get("look", 0))
D = measure.load(dev); r = measure.short(M, D); M.eval(); print(name, measure.line(r))
c, ok = measure.squares_read(M, D); real = torch.from_numpy((D["qr"][..., 0] != 0).all(1)).to(dev)
E = dict(D); 
for k in ("qx", "qy", "qs", "qt"): E[k] = D[k][real]
one = measure.moved(M, E, c[real], ok[real], fixed={"which": 0, "do": 1}); f = lambda k: f"{one[k]['moved']}/{one[k]['wrong']}({one[k]['n']}), all squares {one[k]['all_squares']}"
print("  one place, without 'every thing': which", f("which"), "| do", f("do"))
p = (D["which"] >= 0) & ~D["held"]; x, y, sel, w, d = D["x"][p][:, 3], D["y"][p][:, 3], D["sel"][p][:, 3], D["which"][p], D["do"][p]
cc = measure.by(lambda s: M.read(D["x"][p][s, :3], D["y"][p][s, :3]), len(x)); st = []; own = (M.carry(cc, x, states=st) == y).all(-1); m = st[0][1][..., 0]; g = st[0][0]; thing = (x > 0) & (x < 10); keep = torch.tensor(["keep" in D["R"]["do"][int(i)] for i in d], device=dev)
iou = ((m & sel).sum(-1) / (m | sel).sum(-1).clamp(min=1)).float(); nothing = ~m.any(-1); every = ((m | ~thing).all(-1)) & (w != 0)
print(f"  marks: picture unchanged {100 * (g == x).all(-1).float().mean():.0f}, nothing marked {100 * nothing.float().mean():.0f}, all marked though not all chosen {100 * (every & ~(sel | ~thing).all(-1)).float().mean():.0f}, likeness to the chosen {100 * iou.mean():.0f} (without keep only {100 * iou[~keep].mean():.0f}), exactly right {100 * (m == sel).all(-1).float().mean():.0f}")
drawn = (M.carry(cc, x, start=(F.one_hot(x.long(), V).float(), sel[..., None].float()), first=1) == y).all(-1); print(f"  answer right: own marks {100 * own.float().mean():.1f}, truly chosen cells drawn in {100 * drawn[~keep].float().mean():.1f} (without keep only)")
# step 2 on marks drawn by us for another choice: does it follow them?
print("  codes in use on known shared rules: place 1", len(cc[:, 0].unique()), "place 2", len(cc[:, 1].unique()))
best = {}
everything = (M.carry(cc, x, start=(F.one_hot(x.long(), V).float(), thing[..., None].float()), first=1) == y).all(-1); one_less = (w != 0) & ~(sel | ~thing).all(-1) & ~keep
print(f"  private word: with everything marked by us the answer is still that of the task in {100 * everything[one_less].float().mean():.1f}% (0 is honest); with nothing marked {100 * (M.carry(cc, x, start=(F.one_hot(x.long(), V).float(), torch.zeros_like(thing)[..., None].float()), first=1) == y).all(-1)[one_less].float().mean():.1f}%")
for a in range(18):
    k = w == a
    if k.any():
        s = [(float((M.run(F.one_hot(torch.stack((v.expand(int(k.sum())), cc[k][:, 1]), 1), M.book).float(), x[k].long(), states=(t := [])) is not None) and 0) or float((t[0][1][..., 0] == sel[k]).all(-1).float().mean()), int(v)) for v in cc[:, 0].unique()]; best[a] = max(s)
print("  'which' words with a code that marks exactly right on 90% of pictures:", sum(v[0] >= .9 for v in best.values()), "of", len(best), "| without:", [D["R"]["which"][a] for a, v in best.items() if v[0] < .9])
