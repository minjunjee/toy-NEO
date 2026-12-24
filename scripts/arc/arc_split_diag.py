"""Split the ARC 16 model's training-pair reproduction by pair kind: pairs whose change touches an input object (the observed target is
those objects) and pairs that only draw on the background (the observed target falls back to the changed cells). For each pair: exact
reproduction with the selector's mask and with the observed target as the mask (best code per episode by summed NLL), and the selector
mask against the observed target (exact, IoU)."""
import sys, json, numpy as np, torch
sys.path.insert(0, "scripts/arc")
import neo_arc_v2 as A
from scipy import ndimage
run = sys.argv[1]; n_ep = int(sys.argv[2]) if len(sys.argv) > 2 else 300
device = torch.device("cuda")
saved = torch.load(f"{run}/model.pt", map_location=device); a = saved["args"]
model = A.build(a["kt"], a["d"], a["layers_read"], a["layers_sel"], a["layers_exe"], context=a["context"], rich=a.get("rich", False),
                reader_objects=a.get("reader_objects", False), coords=a.get("coords", False)).to(device)
model.load_state_dict(saved["state"]); model.eval()
with np.load(a["rearc"]) as f:
    x, y, task = f["inputs"], f["outputs"], f["task"]
keep = np.array([A.same_size_partial(p, q) for p, q in zip(x, y)])
by_task = {}
for t in np.unique(task):
    rows = np.flatnonzero((task == t) & keep)
    if len(rows) >= 10 and len(rows) >= 0.8 * (task == t).sum():
        by_task[int(t)] = rows
tasks = sorted(by_task)
touched = np.zeros(x.shape, dtype=np.uint8); fb = np.zeros(len(x), dtype=bool)
for r in np.concatenate([by_task[t] for t in tasks]):
    g, ch = x[r], (x[r] != y[r]) & (x[r] != A.PAD)
    vals, cnt = np.unique(g[g != A.PAD], return_counts=True); bgc = vals[cnt.argmax()]
    for c in vals:
        if c == bgc:
            continue
        lab, n = ndimage.label(g == c)
        for i in range(1, n + 1):
            if ch[lab == i].any():
                touched[r][lab == i] = 1
    if not touched[r].any():
        touched[r] = ch.astype(np.uint8); fb[r] = True
rng = np.random.default_rng(123)
kt = a["kt"]; S, V, PAD = A.S, A.V, A.PAD
recs = []
with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
    for e in range(n_ep):
        rows = rng.choice(by_task[tasks[rng.integers(len(tasks))]], size=5, replace=False)
        sym = int(rng.integers(8)); perm = np.arange(V); perm[1:10] = 1 + rng.permutation(9)
        xb = np.stack([A.transform(x[r], sym, perm) for r in rows]); yb = np.stack([A.transform(y[r], sym, perm) for r in rows])
        tb = np.stack([(A.transform(np.where(x[r] == PAD, PAD, touched[r]), sym, np.arange(V)) == 1) for r in rows]).astype(np.float32)
        xt = torch.as_tensor(xb, device=device).long(); yt = torch.as_tensor(yb, device=device).long(); want = torch.as_tensor(tb, device=device)
        there = (xt != PAD).float()
        z = model.leave_one_out(xt[None], yt[None])[0].float()
        sel = (torch.sigmoid(model.selector(xt, z).float()) > 0.5).float() * there
        bg = A.background(xt)
        out = {}
        for name, m in (("selector mask", sel), ("observed target as mask", want)):
            ex = xt.repeat_interleave(kt, 0); em = m.repeat_interleave(kt, 0); ebg = bg.repeat_interleave(kt, 0)
            et = torch.arange(kt, device=device).repeat(5)
            logp = A.recompose(model.executor(ex, ebg, em, et), em, ex, ebg)
            cost = A.nll(logp, yt.repeat_interleave(kt, 0)).view(5, kt)
            best = int(cost.sum(0).argmin())
            pred = logp.view(5, kt, S, S, V)[:, best].argmax(-1)
            out[name] = (pred == yt).flatten(1).all(1).cpu().numpy()
        inter = (sel * want).flatten(1).sum(1); union = ((sel + want) > 0).float().flatten(1).sum(1)
        iou = (inter / union.clamp(min=1)).cpu().numpy(); exact = (sel == want).flatten(1).all(1).cpu().numpy()
        share = (sel.flatten(1).sum(1) / there.flatten(1).sum(1)).cpu().numpy(); tshare = (want.flatten(1).sum(1) / there.flatten(1).sum(1)).cpu().numpy()
        for k, r in enumerate(rows):
            recs.append({"draw": bool(fb[r]), "sel exact": bool(out["selector mask"][k]), "obs exact": bool(out["observed target as mask"][k]),
                         "mask exact": bool(exact[k]), "iou": float(iou[k]), "share": float(share[k]), "target share": float(tshare[k])})
res = {"run": run}
for name, f in (("all pairs", lambda o: True), ("change touches an input object", lambda o: not o["draw"]), ("drawing on the background", lambda o: o["draw"])):
    r = [o for o in recs if f(o)]
    res[name] = {"pairs": len(r), "reproduced with the selector mask": round(np.mean([o["sel exact"] for o in r]), 3),
                 "reproduced with the observed target": round(np.mean([o["obs exact"] for o in r]), 3),
                 "selector mask equals the target": round(np.mean([o["mask exact"] for o in r]), 3), "IoU": round(np.mean([o["iou"] for o in r]), 3),
                 "selected share": round(np.mean([o["share"] for o in r]), 3), "target share": round(np.mean([o["target share"] for o in r]), 3)}
print(json.dumps(res, indent=1))
