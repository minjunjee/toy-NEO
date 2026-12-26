"""trial.py <arm: paste | plain> <minutes>   A short training of the two steps at ARC size, begun from epoch 150 of MANY; then what they do on tasks no run was trained on. The arms differ in one thing: whether things are pasted between the steps."""
import os, sys, json, time, pickle, random, math
E = "/data/minjun_dev/toy-NEO/arc/external"; RUN = "neo_on_arc_base_spliced_off_bank_all6_s42"; HERE = os.path.dirname(os.path.abspath(__file__)); sys.dont_write_bytecode = True
os.environ.update(json.load(open(f"{E}/mdl_work/{RUN}/specs/neo/{RUN}.environment.json"))); sys.path[:0] = [HERE, f"{E}/mdlARC_neo_bank/src"]
import numpy as np, torch, torch.nn.functional as F, torch.multiprocessing as mp; torch.set_num_threads(4)
import build, tinytransformer as tt
from common import compute_positions_3d, encode_context, packed_prefix_layout_for_batch
from steps import Steps, through, K
from paste import edited
ARM, MIN = sys.argv[1], min(22.0, float(sys.argv[2])); SMOKE = os.environ.get("SMOKE"); T0 = time.time(); TASKS, ASK = 24, 2; say = lambda *a: print(*a, flush=True)
D = pickle.load(open(HERE + "/data.pkl", "rb")); D = {k: [g for _, g in v] for k, v in D.items()}; Q = pickle.load(open(HERE + "/squares.pkl", "rb"))

# ---------- batches, on the processor
def pack(qs):
    n = torch.tensor([len(t) for t, _ in qs], dtype=torch.int32); cu = torch.zeros(len(qs) + 1, dtype=torch.int32); cu[1:] = torch.cumsum(n, 0); ids = torch.cat([t for t, _ in qs]); sep = torch.tensor([p for _, p in qs], dtype=torch.int32)
    return dict(input_ids=ids, sep_indices=sep, cu_seqlens=cu, positions_3d=torch.cat([compute_positions_3d(t[None])[0] for t, _ in qs]), max_seqlen=int(n.max()), prefix_layout=packed_prefix_layout_for_batch(ids, cu, sep, "pair_group"))
L = lambda a: a.astype(int).tolist()  # noqa: E731
def batch(tasks, r, train, paste, shown=3, ask=1, full=False, guess=True):
    """tasks: lists of (x, y, marks). -> alone: demonstrations and asked pairs, each to be read alone; bare: demonstrations and the bare picture, one row a question; the picture's cells: marks, answers; the edited picture and answer; x2, y2"""
    alone, bare, whole, M, Y, X2, Y2, U = [], [], [], [], [], [], [], []
    for j, g in enumerate(tasks):
        g = r.sample(g, len(g)) if train else g; k = min(r.choice((2, 3)) if train else shown, len(g) - ask); way = r.randrange(8) if train else 0; col = torch.arange(14); col[:10] = torch.tensor(r.sample(range(10), 10)) if train else torch.arange(10)
        dem = [dict(input=L(x), output=L(y)) for x, y, _ in g[:k]]; qs = g[k:k + ask]; asks = [dict(input=L(x), output=L(y)) for x, y, _ in qs]; alone.append(encode_context(dem + (asks if guess else []), dict(input=[[0]]), way, col))
        flat = lambda a: (lambda q: q[q < 10])(encode_context([], dict(input=L(a)), way, col)[0])  # noqa: E731
        plain = lambda a: (lambda q: q[q < 10])(encode_context([], dict(input=L(a)), way, None)[0])  # noqa: E731
        for (x, y, m), a in zip(qs, asks):
            t, p = encode_context(dem, dict(input=L(x)), way, col); bare.append((t, p)); M.append(plain(m)); Y.append(flat(y))
            if full: whole.append(encode_context(dem, a, way, col))
            x2, y2, u = edited(x, y, m, r.choice(D["train"])[0][0], r, *((.85, .5) if train else (1.0, 0.0))) if paste else (x, y, np.zeros_like(m)); X2.append(flat(x2)); Y2.append(flat(y2)); U.append(plain(u))
    out = dict(alone=pack(alone), bare=pack(bare), marks=torch.cat(M).bool(), y=torch.cat(Y), x2=torch.cat(X2), y2=torch.cat(Y2), put=torch.cat(U).bool(), many=torch.tensor([len(v) for v in M]), asks=torch.tensor([ask] * len(tasks)), task=torch.arange(len(tasks)).repeat_interleave(ask))
    if full: out["full"] = pack(whole)
    return out
def loader(seed, q, stop):
    torch.set_num_threads(1); r = random.Random(seed)
    while not stop.is_set():
        try: q.put(pickle.dumps(batch(r.sample(D["train"], TASKS), r, True, ARM == "paste", ask=ASK)), timeout=5)
        except Exception as e:
            if type(e).__name__ != "Full": print("loader", repr(e), flush=True); raise
def cuda(v): return {k: cuda(x) for k, x in v.items()} if isinstance(v, dict) else v.to(DEV, non_blocking=True) if torch.is_tensor(v) else v

# ---------- the network
DEV = "cpu" if SMOKE == "cpu" else "cuda"
def build_all():
    global m, s, amp
    c = torch.load("/data/minjun_dev/toy-NEO/runs_mdlarc/neo-on-arc-base-spliced-off-bank-all6-many-s42-d384-e330/pretrain/tiny.epoch150.pt", map_location="cpu", weights_only=False)
    torch.manual_seed(0); m = tt.TinyTransformer(build.build_checkpoint_config(c)); m.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in c["model_state"].items()}); m.to(DEV); s = Steps(m).to(DEV); amp = lambda: torch.autocast(DEV, dtype=torch.bfloat16, enabled=DEV == "cuda")
    from torch.utils.checkpoint import checkpoint
    def spared(f): return lambda *a, **k: checkpoint(f, *a, use_reentrant=False, **k) if torch.is_grad_enabled() else f(*a, **k)
    for layer in m.blocks: layer.forward = spared(layer.forward)
def ready(b):
    p = b["bare"]["prefix_layout"]["code_once_plan"]; ids = b["bare"]["input_ids"][p["exec_rows"]]; ok = ids < 10; ok[p["code_in_exec"]] = False; b["at"] = ok.nonzero().flatten(); b["x"] = ids[b["at"]]; b["seq"] = torch.repeat_interleave(torch.arange(len(b["many"]), device=DEV), b["many"]); assert len(b["at"]) == len(b["marks"]) == len(b["y2"]); return b
def step(b, e, k, marks=None, x=None):
    """one step. e (questions, 2, 32) codes, marks (cells,) 0 or 1, x other colours for the picture -> (cells, 384)"""
    q = b["bare"]; pl = q["prefix_layout"]["code_once_plan"]; r = pl["exec_rows"]; ids = q["input_ids"][r]; at = b["at"]
    if x is not None: ids = ids.index_put((at,), x)
    emb = m.token_embedding(ids)
    if marks is not None: emb = emb.index_add(0, at, (marks[:, None] * s.ink).to(emb.dtype))
    return through(m, ids, emb, q["positions_3d"][r], pl["exec_cu"], pl["exec_sep"], len(q["sep_indices"]), layout=pl["exec_layout"], pin=(pl["code_in_exec"], s.pinned(e, k)[pl["pair_sequence"]]))[at]
def read(b, guess=True):
    """demonstrations and asked pairs, each alone, in one pass -> the vectors of a task's program (demonstrations only), the correction of the guess for every cell of the asked pictures"""
    q = b["alone"]; pl = q["prefix_layout"]["code_once_plan"]; r = pl["demo_rows"]; h = through(m, q["input_ids"], m.token_embedding(q["input_ids"]), q["positions_3d"], q["cu_seqlens"], q["sep_indices"], len(b["asks"]), pairs=(r, pl["pair_cu"], pl["pair_max"]))
    seq = pl["pair_sequence"]; n = torch.bincount(seq); start = torch.cumsum(n, 0) - n; place = torch.arange(len(seq), device=DEV) - start[seq]; asked = place >= (n - b["asks"])[seq] if guess else torch.zeros_like(seq, dtype=torch.bool); ends = h[pl["code_in_demo"]]; v = s.vectors(ends[~asked], seq[~asked], len(b["asks"]))
    if not guess: return v, None
    ids = q["input_ids"][r]; pair = pl["pair_in_demo"]; z = q["positions_3d"][r][:, 2]; first = z == torch.full((len(seq),), 10**6, dtype=z.dtype, device=DEV).index_reduce_(0, pair, z, "amin")[pair]; return v, s.guess(m.norm(h[(ids < 10) & asked[pair] & first]))[:, 0].float()
def summed(c, b): return torch.zeros(len(b["many"]), device=DEV).index_add_(0, b["seq"], c.float())
def per_task(c, b): return torch.zeros(len(b["asks"]), device=DEV).index_add_(0, b["task"], summed(c, b))
def paint(h, x): return s.cell(h).float() + s.copy * F.one_hot(x, 10)
def far(a, z): return torch.sigmoid(a) * (F.logsigmoid(a) - F.logsigmoid(z)) + torch.sigmoid(-a) * (F.logsigmoid(-a) - F.logsigmoid(-z))
def hard(u): n = torch.rand_like(u).clamp(1e-6, 1 - 1e-6); u = u + torch.log(n) - torch.log1p(-n); p = torch.sigmoid(u); return (u > 0).float() + p - p.detach()

def losses(b, tries, u):
    v, g = read(b); g = g + 10.0 * b["marks"] - 5.0; h = s.nearest(v); T = b["task"]; free = (~b["put"]).float()
    if tries:
        with torch.no_grad():
            B = len(h); price = -2 * min(1, u / .3) * torch.log(s.use + 1e-4); q = (g > 0).float(); new = []
            for k in range(K):
                best = None
                for t in range(tries + 1):                                       # which other task's code foretells the guessed marks / gives the edited answers over them?
                    o = h[torch.randperm(B, device=DEV), k] if t else h[:, k]; hh = h.clone(); hh[:, k] = o; e = s.settle(v, hh)[0][T]
                    cost = per_task(far(g, s.mark(step(b, e, 0))[:, 0].float()) if k == 0 else F.cross_entropy(paint(step(b, e, 1, q * free, b["x2"]), b["x2"]), b["y2"], reduction="none"), b); cost = cost + price[k][o] + 1e6 * ((cost > 4) & (t > 0))
                    best = (cost, o) if best is None else (torch.minimum(cost, best[0]), torch.where(cost < best[0], o, best[1]))
                new.append(best[1])
            h = torch.stack(new, 1)
    e, code = s.settle(v, h); e = e[T]; a = s.mark(step(b, e, 0))[:, 0].float(); over = paint(step(b, e, 1, hard(g) * free, b["x2"]), b["x2"]); own = paint(step(b, e, 1, hard(a)), b["x"])
    pin = F.binary_cross_entropy_with_logits(g, b["marks"].float()); kl = far(g.detach(), a).mean() + .1 * far(g, a.detach()).mean(); over, own = F.cross_entropy(over, b["y2"]), F.cross_entropy(own, b["y"])
    return over + own + kl + (1 - .8 * min(1, u / .6)) * pin + .25 * code, v, h, torch.stack([over, own, kl, pin]).detach()

def plain_attention(self, queries=None, keys=None, values=None, cu_seqlens_q=None, cu_seqlens_k=None, max_seqlen_q=None, max_seqlen_k=None, dropout_p=0., is_causal=False):
    """for the check on the processor only"""
    out = []; cq, ck = cu_seqlens_q.tolist(), cu_seqlens_k.tolist()
    for a, b, c, d in zip(cq, cq[1:], ck, ck[1:]):
        mask = torch.ones(b - a, d - c, dtype=torch.bool).tril((d - c) - (b - a)) if is_causal else None
        out.append(F.scaled_dot_product_attention(queries[a:b].transpose(0, 1).float(), keys[c:d].transpose(0, 1).float(), values[c:d].transpose(0, 1).float(), attn_mask=mask).transpose(0, 1))
    return torch.cat(out).to(queries.dtype)
if DEV == "cpu": tt.MultiHeadSelfAttention._apply_varlen_flash_attention = plain_attention; tt.TinyTransformer._has_varlen_flash_attention = lambda self: True; TASKS = 4

# ---------- the examination
@torch.no_grad()
def exam(tasks, name, old=False):
    m.eval(); s.eval(); R = []; H = []; r = random.Random(5)
    for i in range(0, len(tasks), 40):
        b = ready(cuda(batch(tasks[i:i + 40], r, False, True, full=old, guess=False)))
        with amp():
            v, _ = read(b, False); h = s.nearest(v); e = s.settle(v, h)[0]; a = s.mark(step(b, e, 0))[:, 0].float() > 0; whole = lambda w: summed(~w, b) == 0; ans = lambda mk, x=None: paint(step(b, e, 1, mk.float(), x), b["x"] if x is None else x).argmax(-1); t = b["marks"]  # noqa: E731
            two, true, none, every, ed = ans(a), ans(t), ans(torch.zeros_like(t)), ans(b["x"] >= 0), ans(t, b["x2"]); had = summed(b["put"], b) > 0; o = torch.zeros(len(had), dtype=torch.bool, device=DEV)
            if old: q = b["full"]; l = q["cu_seqlens"].tolist(); w = m(**q, example_ids=torch.zeros(len(had), dtype=torch.long, device=DEV), compute_mtp_loss=False)["logits"].argmax(-1); o = torch.tensor([bool((w[x + p: y - 1] == q["input_ids"][x + p + 1: y]).all()) for x, y, p in zip(l, l[1:], q["sep_indices"].tolist())], device=DEV)
            fine = whole(true == b["y"]); cols = [whole(a == t), whole(two == b["y"]), fine, whole(none == b["y"]), whole(none == b["x"]), had, had & whole(ed == b["y2"]), had & fine, had & whole((ed == b["x2"]) | ~b["put"]), summed(a, b) == 0, o]
        R.append(torch.stack(cols, 1).float()); H.append(h)
        inter = summed(a & t, b); R[-1] = torch.cat((R[-1], (inter / summed(a | t, b).clamp(min=1))[:, None]), 1)
    R = torch.cat(R); H = torch.cat(H); c = 100 * R.mean(0); hd = R[:, 5].sum().clamp(min=1); m.train(); s.train()
    d = {"marks right": c[0], "marks, likeness": c[11], "two steps right": c[1], "over the rule's marks": c[2], "nothing marked": c[3], "nothing marked, picture kept": c[4], "twin in: over the rule's marks": 100 * R[:, 6].sum() / hd, "same questions without twin": 100 * R[:, 7].sum() / hd, "twin itself left alone": 100 * R[:, 8].sum() / hd, "twins": R[:, 5].sum(), "marks nothing": c[9], "six codes": c[10]}
    d = {k: round(float(x), 1) for k, x in d.items()}; d["different codes"] = [int(H[:, k].unique().numel()) for k in range(K)]; d["commonest code %"] = [round(100 * float(H[:, k].bincount().max()) / len(H), 1) for k in range(K)]; say(" ", name, len(tasks), "questions:", json.dumps(d)); return d
@torch.no_grad()
def exchange():
    m.eval(); s.eval(); T = Q["tasks"]; keys = list(T); C = {}; ok = {}; r = random.Random(0)
    for i in range(0, len(keys), 40):
        ks = keys[i:i + 40]; b = ready(cuda(batch([T[k][:4] + [T[k][4]] for k in ks], r, False, False, shown=4, guess=False)))
        with amp(): v, _ = read(b, False); h = s.nearest(v); e = s.settle(v, h)[0]; a = s.mark(step(b, e, 0))[:, 0].float() > 0; w = summed(paint(step(b, e, 1, a.float()), b["x"]).argmax(-1) != b["y"], b) == 0; am = summed(a != b["marks"], b) == 0
        for k, x, y, z in zip(ks, h.tolist(), w.tolist(), am.tolist()): C[k] = x; ok[k] = (y, z)
    out = {"hand-made tasks right": round(100 * np.mean([ok[k][0] for k in keys]), 1), "their marks right": round(100 * np.mean([ok[k][1] for k in keys]), 1)}
    for part, k in (("which", 0), ("do", 1)):
        sq = [q for q in Q["squares"] if q["part"] == part]
        def right(give):
            res = []
            for i in range(0, len(sq), 40):
                qs = sq[i:i + 40]; b = ready(cuda(batch([T[q["host"]][:4] + [T[q["want"]][4]] for q in qs], r, False, False, shown=4, guess=False))); h = torch.tensor([C[q["host"]] for q in qs], device=DEV)
                if give: h[:, k] = torch.tensor([C[q[give]][k] for q in qs], device=DEV)
                e = torch.stack([F.normalize(s.codes[j], dim=-1)[h[:, j]] for j in range(K)], 1)
                with amp(): a = s.mark(step(b, e, 0))[:, 0].float() > 0; res += (summed(paint(step(b, e, 1, a.float()), b["x"]).argmax(-1) != b["y"], b) == 0).tolist()
            return np.array(res)
        mine, moved, bad = right(None), right("donor"), right("wrong"); known = np.array([ok[q["host"]][0] and ok[q["donor"]][0] for q in sq]); p = lambda v, w: round(100 * float(v[w].mean()), 1) if w.any() else None  # noqa: E731
        out[part] = {"moved, all squares": p(moved, known | True), "wrong part": p(bad, known | True), "nothing moved": p(mine, known | True), "squares": len(sq), "host and donor right": int(known.sum()), "moved there": p(moved, known), "wrong part there": p(bad, known), "same code, host and wanted": p(np.array([C[q["donor"]][k] == C[q["want"]][k] for q in sq]), known | True), "same code, host and wrong": p(np.array([C[q["wrong"]][k] == C[q["want"]][k] for q in sq]), known | True)}
    m.train(); s.train(); say("  exchange of one code:", json.dumps(out)); return out

if __name__ == "__main__":
    ctx = mp.get_context("fork"); q, stop = ctx.Queue(12), ctx.Event(); W = [ctx.Process(target=loader, args=(100 + i, q, stop), daemon=True) for i in range(1 if SMOKE else 5)]; [w.start() for w in W]
    if DEV == "cuda": torch.cuda.set_per_process_memory_fraction(4.4 * 2**30 / torch.cuda.get_device_properties(0).total_memory); torch.backends.cuda.matmul.allow_tf32 = True
    build_all(); say(ARM, "network there", round(time.time() - T0), "s; training tasks", len(D["train"])); out = {"arm": ARM}; n = 4 if SMOKE else 400
    if SMOKE: Q["squares"] = Q["squares"][:2] + Q["squares"][-2:]; need = {t for x in Q["squares"] for t in (x["host"], x["donor"], x["wrong"], x["want"])}; Q["tasks"] = {k: v for k, v in Q["tasks"].items() if k in need}
    out["before"] = exam(D["held"][:n], "before", old=True); m.train(); s.train(); par = [*m.parameters(), *s.parameters()]; opt = torch.optim.AdamW([dict(params=[*m.parameters()], lr=2e-4), dict(params=[*s.parameters()], lr=1e-3)], weight_decay=0.01, fused=DEV == "cuda")
    t0 = time.time(); i = 0; run = 0; end = MIN * 60; look = [.25, .5, .75]; out["on the way"] = []
    while (now := time.time() - t0) < end:
        u = now / end
        for g, l in zip(opt.param_groups, (2e-4, 1e-3)): g["lr"] = l * min(1, (i + 1) / 60) * min(1, max(.02, (1 - u) / .4))
        b = ready(cuda(pickle.loads(q.get())))
        with amp(): l, v, h, parts = losses(b, 6 if i % 2 and u > .1 else 0, u)
        l.backward(); torch.nn.utils.clip_grad_norm_(par, 1.0); opt.step(); opt.zero_grad(set_to_none=True); s.after(v.detach(), h, move=u < .8); i += 1; run = run + parts
        if i % 100 == 0: say(f"  update {i} {now:.0f} s over/own/foretell/guess", [round(x / 100, 4) for x in run.tolist()], "codes in the batch", [int(h[:, k].unique().numel()) for k in range(K)], "in use", (s.use > .1 / 256).sum(1).tolist(), "queue", q.qsize()); run = 0
        if look and u > look[0]: look.pop(0); out["on the way"].append((i, exam(D["held"][:min(n, 200)], f"after {i} updates")))
    stop.set(); torch.save(dict(steps=s.state_dict(), model=m.state_dict()), f"{HERE}/{ARM}.pt") if not SMOKE else 0; out["updates"] = i; out["after"] = exam(D["held"][:n], f"after {i} updates"); out["exchange"] = exchange()
    json.dump(out, open(f"{HERE}/{ARM}{'_smoke' if SMOKE else ''}.json", "w"), indent=1); say(f"done, {time.time() - T0:.0f} s in all, peak {torch.cuda.max_memory_reserved() / 2**30 if DEV == 'cuda' else 0:.1f} GiB"); [w.terminate() for w in W]
