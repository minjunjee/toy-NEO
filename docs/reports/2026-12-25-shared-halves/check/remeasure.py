"""remeasure.py <name=checkpoint> ..     the main numbers of the arms on my fresh questions (out/fresh.pkl), with my own batching and scoring. Only the installed source's model and its encoder of pairs are used. GPU 2, under 8 GiB. -> out/remeasure.json"""
import collections, json, os, pickle, random, sys, time; sys.dont_write_bytecode = True
E = "/data/minjun_dev/toy-NEO/arc/external"; RUN = "neo_on_arc_base_spliced_off_bank_all6_s42"
os.environ.update(json.load(open(f"{E}/mdl_work/{RUN}/specs/neo/{RUN}.environment.json")), CUDA_VISIBLE_DEVICES="GPU-37da427c-e23c-7d0f-9283-075083ce9ac9", MDLARC_NEO_PARTS="list", MDLARC_NEO_PARTS_SHARE="0.14", MDLARC_NEO_TWO_GRIDS="24"); sys.path.insert(0, E + "/mdlARC_neo_parts/src")
import numpy as np, torch, build, tinytransformer as tt; torch.set_num_threads(4)
from common import compute_positions_3d, encode_context, packed_prefix_layout_for_batch
torch.cuda.set_per_process_memory_fraction(8 / (torch.cuda.get_device_properties(0).total_memory / 2**30)); torch.backends.cuda.matmul.allow_tf32 = True
Q = pickle.load(open("out/fresh.pkl", "rb")); rng = np.random.default_rng(11); T0 = time.time()
C = lambda x, w: dict(input=x, output=w); A = lambda x, w, y: dict(beside=x, input=w, output=y)  # noqa: E731
def model(path):
    c = torch.load(path, map_location="cpu", weights_only=False); st = {k: v.float() if v.is_floating_point() else v for k, v in c["model_state"].items()}; c["config"]["vocab_size"] = 15
    for k, v in list(st.items()):
        if v.dim() == 2 and v.size(0) == 14 and ("token_embedding" in k or "lm_head" in k): st[k] = torch.cat((v, v[:10].mean(0, keepdim=True)))
    m = tt.TinyTransformer(build.build_checkpoint_config(c)); m.load_state_dict(st); return m.cuda().eval()
def out(m, qs, cap=30000):
    """logits over the answer of every (shown, asked), the answer in place (teacher forcing: the whole answer is right exactly when every most likely token is)"""
    enc = [encode_context(s, a) for s, a in qs]; order = sorted(range(len(qs)), key=lambda i: len(enc[i][0])); res = [None] * len(qs); go = []
    def flush():
        if not go: return
        ids = [enc[i][0] for i in go]; n = [len(t) for t in ids]; cu = torch.tensor([0, *np.cumsum(n)], dtype=torch.int32); sep = torch.tensor([enc[i][1] for i in go], dtype=torch.int32); flat = torch.cat(ids); lay = packed_prefix_layout_for_batch(flat, cu, sep, "pair_group")
        dev = lambda v: {k: dev(x) for k, x in v.items()} if isinstance(v, dict) else v.cuda() if torch.is_tensor(v) else v  # noqa: E731
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16): z = m(input_ids=flat.cuda(), example_ids=torch.zeros(len(go), dtype=torch.long).cuda(), sep_indices=sep.cuda(), cu_seqlens=cu.cuda(), positions_3d=torch.cat([compute_positions_3d(t[None])[0] for t in ids]).cuda(), max_seqlen=max(n), prefix_layout=dev(lay), compute_mtp_loss=False)["logits"]
        for i, a, b in zip(go, cu[:-1].tolist(), cu[1:].tolist()): s = a + enc[i][1]; res[i] = (z[s: b - 1].float().cpu(), enc[i][0][enc[i][1] + 1:])
        go.clear()
    for i in order:
        if sum(len(enc[k][0]) for k in go) + len(enc[i][0]) > cap: flush()
        go.append(i)
    flush(); return res
def exact(m, qs): return [bool((z.argmax(-1) == t).all()) for z, t in out(m, qs)]
def told(z, t, x):
    """the marks written with help: every cell is 'empty' or the picture's own colour, whichever is more likely; row ends are given"""
    own = torch.tensor([v for r in x for v in r]); cell = torch.zeros(len(t), dtype=torch.bool); W = len(x[0]); [cell.__setitem__(slice(r * (W + 1), r * (W + 1) + W), True) for r in range(len(x))]
    zc = z[cell]; a = zc.gather(1, own[:, None])[:, 0] > zc[:, 14]; return torch.where(a, own, torch.full_like(own, 14)), t[cell]
def ci(ok, cls):
    g = collections.defaultdict(list); [g[str(c)].append(float(o)) for o, c in zip(ok, cls)]; v = [np.array(q) for q in g.values()]; i = rng.integers(len(v), size=(4000, len(v))); s, n = np.array([q.sum() for q in v]), np.array([len(q) for q in v]); d = s[i].sum(1) / n[i].sum(1)
    return f"{100 * np.mean(ok):.1f} [{100 * np.quantile(d, .025):.0f}, {100 * np.quantile(d, .975):.0f}] ({len(ok)}, {len(v)} classes)"
def write_marks(m, items):
    """[(shown, picture)] -> marks, written cell after cell by repeated passes until nothing changes"""
    w = [[[14] * len(x[0]) for _ in x] for _, x in items]; open_ = list(range(len(items)))
    for _ in range(160):
        z = out(m, [(items[i][0], C(items[i][1], w[i])) for i in open_]); left = []
        for i, (l, t) in zip(open_, z):
            v, _ = told(l, t, items[i][1]); W = len(items[i][1][0]); v = v.tolist(); new = [v[k: k + W] for k in range(0, len(v), W)]
            if new != w[i]: w[i] = new; left.append(i)
        open_ = left
        if not open_: break
    return w
def old_things(m):
    """one pair of a rule everybody knew before: exchange of two colours, mirror; on fresh pictures of two different tasks"""
    r = random.Random("old"); P = [(q["asked"][0], k) for k in (("A", "choice"), ("B", "choice")) for q in Q[k]]; res = {}
    for name in ("exchange", "mirror"):
        qs = []
        while len(qs) < 120:
            x, y = r.choice(P)[0], r.choice(P)[0]; cs = sorted({v for g in x for v in g} & {v for g in y for v in g})
            if x == y or len(cs) < 2: continue
            a, b = r.sample(cs, 2); f = (lambda g: [[b if v == a else a if v == b else v for v in q] for q in g]) if name == "exchange" else (lambda g: [q[::-1] for q in g])
            if f(x) == x or f(y) == y: continue
            qs.append(([C(x, f(x))], C(y, f(y))))
        res[name] = round(100 * float(np.mean(exact(m, qs))), 1)
    return res
R = json.load(open("out/remeasure.json")) if os.path.exists("out/remeasure.json") else {}; raw = pickle.load(open("out/remeasure_raw.pkl", "rb")) if os.path.exists("out/remeasure_raw.pkl") else {}
for a in sys.argv[1:]:
    name, path = a.split("=", 1); m = model(path); res = {}
    for arm in "AB":
        q = Q[arm, "choice"]; z = out(m, [([C(*p) for p in e["shown"]], C(*e["asked"])) for e in q]); free = [bool((l.argmax(-1) == t).all()) for l, t in z]; h = [bool(torch.equal(*told(l, t, e["asked"][0]))) for (l, t), e in zip(z, q)]; c = [e["cls"] for e in q]
        res[arm + " choice"] = ci(h, c); res[arm + " choice, no help"] = ci(free, c); raw[name, arm, "choice"] = [(e["cls"], o) for e, o in zip(q, h)]
        q = Q[arm, "act"]; ok = exact(m, [([A(*p) for p in e["shown"]], A(*e["asked"])) for e in q]); res[arm + " act"] = ci(ok, [e["cls"] for e in q]); raw[name, arm, "act"] = [(e["cls"], o) for e, o in zip(q, ok)]
        q = Q[arm, "row"]; w = write_marks(m, [([C(*p) for p in e["by_choice"]], e["asked"][0]) for e in q]); ok = exact(m, [([A(*p) for p in e["by_act"]], A(e["asked"][0], v, e["asked"][2])) for e, v in zip(q, w)]); res[arm + " two in a row, never met"] = ci(ok, [e["cls"] for e in q])
    res["old"] = old_things(m); R[name] = res; print(name, json.dumps(res, indent=1), round(time.time() - T0), "s", round(torch.cuda.max_memory_reserved() / 2**30, 1), "GiB", flush=True); del m; torch.cuda.empty_cache()
    json.dump(R, open("out/remeasure.json", "w"), indent=1); pickle.dump(raw, open("out/remeasure_raw.pkl", "wb"))
