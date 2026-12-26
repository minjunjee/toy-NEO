"""card: gradients of the new parts, leaks, translation, 'none', MIX, start of the four arms. colour.py <colour|few>"""
import sys, os; H = os.path.dirname(os.path.abspath(__file__)); WHO = sys.argv[1]; os.environ.update(FIRST="1000"); os.environ.setdefault("MIX", "1"); os.environ.pop("SMOKE", None)
sys.argv = ["gate2.py", WHO, "1", "3000"]; __file__ = H + "/gate2.py"; t = open(__file__).read(); exec(compile(t[:t.rindex('if __name__ == "__main__":')], __file__, "exec"))
torch.cuda.set_per_process_memory_fraction(5.5 * 2**30 / torch.cuda.get_device_properties(0).total_memory); torch.backends.cuda.matmul.allow_tf32 = True
ME = H + "/none_here"; assert opened() is None; EASY = [g for g in D["train"] if one_colour(g)]; r = random.Random(7); NOW[0] = 0
import hashlib; print(WHO, "start", hashlib.md5(b"".join(v.detach().cpu().float().numpy().tobytes() for k, v in sorted(s.state_dict().items()) if k != "use")).hexdigest()[:10], hashlib.md5(b"".join(v.detach().cpu().float().numpy().tobytes() for k, v in sorted(m.state_dict().items()))).hexdigest()[:10], "| mix is the unit matrix", bool(torch.equal(s.mix.detach().cpu(), torch.eye(384).repeat(2, 1, 1))), "books", s.books, "use sums", s.use.sum(1).tolist())
rms = lambda v: v.square().mean(-1).sqrt()
for k in (0, 1): c_ = F.normalize(s.codes[k], dim=-1) @ s.write[k]; print("place", k, "code's part rms", round(float(rms(c_).mean()), 3), "colour's part rms", round(float(rms(s.palette() @ s.mix[k]).mean()), 3), "| palette mean cosine", round(float(F.normalize(s.palette(), dim=-1).matmul(F.normalize(s.palette(), dim=-1).T).fill_diagonal_(0).sum() / 90), 3), "| cosine between final vectors of two colours, same code", round(float(torch.stack([F.cosine_similarity(c_[:20] + s.palette()[i], c_[:20] + s.palette()[j]).mean() for i in range(10) for j in range(i)]).mean()), 3))
m.train(); s.train(); opt = torch.optim.AdamW(groups(), weight_decay=0.01, fused=True); par = [*m.parameters(), *s.parameters()]; ids = [id(p) for g in opt.param_groups for p in g["params"]]; print("every parameter once in the optimizer:", sorted(ids) == sorted(map(id, par)), "| all need gradient:", all(p.requires_grad for p in s.parameters()))
NAMES = ("ask", "key", "none", "lean", "mix", "read", "write", "codes", "ink")
def fresh(): return ready(cuda(batch(picked(r), r, True, True, ask=ASK)))
torch.manual_seed(0)
for i in range(int(os.environ.get('N', 60))):
    for g, l in zip(opt.param_groups, (2e-4, 1e-3)): g["lr"] = l * min(1, (i + 1) / 60)
    b = fresh()
    with amp(): l, v, h, parts = losses(b, 6 if i % 2 and i > 40 else 0, .2)
    l.backward()
    if i in (0, 1, 2, 10, 59): print(" update", i + 1, "gradient", {n: float(f"{getattr(s, n).grad.norm():.1e}") if getattr(s, n).grad is not None else None for n in NAMES}, "all", round(float(torch.nn.utils.clip_grad_norm_(par, 1e9)), 2), "parts", [round(x, 3) for x in parts.tolist()], "names", [torch.cat((v[:, k, 32:], 1 - v[:, k, 32:].sum(-1, keepdim=True)), -1).argmax(-1).bincount(minlength=11).tolist() for k in (0, 1)])
    torch.nn.utils.clip_grad_norm_(par, 1.0); opt.step(); opt.zero_grad(set_to_none=True); s.after(v.detach(), h)
print("mix moved from the unit matrix by rms", [round(float(x), 4) for x in (s.mix.detach() - torch.eye(384, device=DEV)).square().mean((1, 2)).sqrt()])
# ---- leaks: the vectors must not move when the asked pairs or the table change
for x in m.modules():
    if isinstance(x, torch.nn.Dropout): x.p = 0.0
    if hasattr(x, 'dropout_p'): x.dropout_p = 0.0
import copy
def vec(b): u, c = s.usual.clone(), s.centre.clone(); w = read(b); s.usual.copy_(u); s.centre.copy_(c); return w
with torch.no_grad(), amp():
    b = fresh(); v0, g0 = vec(b); v00, _ = vec(b); q = b["alone"]; cu = q["cu_seqlens"].tolist(); from common import END_PAIR_TOKEN_ID as END
    ids = q["input_ids"].clone(); n_ = 0
    for i, (x, y) in enumerate(zip(cu, cu[1:])):
        p = ids[x:y]; pl = torch.cumsum(torch.cat((torch.zeros(1, dtype=torch.long, device=DEV), (p == END).long()[:-1])), 0); z = (pl >= int((p == END).sum()) - ASK) & (p < 10); p[z] = torch.randint(0, 10, (int(z.sum()),), device=DEV); n_ += int(z.sum())
    b2 = dict(b, alone=dict(q, input_ids=ids)); v1, g1 = vec(b2); print("asked pairs' cells replaced by chance:", n_, "| greatest change of codes and colours", float((v1 - v0).abs().max()), "(the same batch twice:", float((v00 - v0).abs().max()), ") | the guess moves:", float((g1 - g0).abs().max()) > 0)
    # the bare input and what a step sees: replace the demonstrations in `bare` by chance: marks must not move
    e = s.settle(v0, s.nearest(v0))[0][b["task"]]; a0 = s.mark(step(b, e, 0)); B_in = b["bare"]; row = B_in["prefix_layout"]["code_once_plan"]["exec_rows"]; ids = B_in["input_ids"].clone(); no = torch.ones(len(ids), dtype=torch.bool, device=DEV); no[row] = False; z = no & (ids < 10); ids[z] = torch.randint(0, 10, (int(z.sum()),), device=DEV); a1 = s.mark(step(dict(b, bare=dict(B_in, input_ids=ids)), e, 0)); print("demonstrations' cells in the step's input replaced:", int(z.sum()), "| greatest change of the marks' numbers", float((a1 - a0).abs().max()))
    # another table over the same demonstrations: code same, colour = translation
    T = b["table"]; T2 = torch.stack([torch.cat((torch.randperm(10), torch.tensor([10]))) for _ in range(len(T))]).to(DEV); v2, _ = vec(dict(b, table=T2)); full = lambda v: torch.cat((v[..., 32:], 1 - v[..., 32:].sum(-1, keepdim=True)), -1).argmax(-1)
    print("other table: the code moves by", float((v2[..., :32] - v0[..., :32]).abs().max()), "| the name in the demonstrations' naming stays:", bool((T.gather(1, full(v0)) == T2.gather(1, full(v2))).all()), "| names none", float((full(v0) == 10).float().mean()))
# ---- how the table is made: what the demonstrations cannot tell keeps its name, everything else goes; is anything of the answer in the table?
r2 = random.Random(3); st = Counter = __import__("collections").Counter(); 
for _ in range(400):
    g = r2.choice(D["train"]); g = r2.sample(g, len(g)); k = min(r2.choice((2, 3)), len(g) - 2); col = torch.arange(14); col[:10] = torch.tensor(r2.sample(range(10), 10)); tab, to = naming(g, k, 2, col, r2); assert sorted(tab.tolist()) == list(range(11)) and tab[10] == 10 and sorted(to.tolist()) == list(range(10)); assert all(int(col[to[o]]) == int(tab[col[o]]) for o in range(10)); demo = set(np.concatenate([a.ravel() for p in g[:k] for a in p[:2]]).tolist()); ask_ = set(np.concatenate([p[0].ravel() for p in g[k:k + 2]]).tolist()); only = set(np.concatenate([p[1].ravel() for p in g[k:k + 2]]).tolist()) - demo - ask_
    st["tasks"] += 1; st["with a colour only the answers show"] += bool(only); st["that keeps its name"] += all(int(tab[col[o]]) == int(col[o]) for o in only) and bool(only); st["others that keep their name"] += sum(int(tab[c]) == c for c in range(10)) ; 
    # colours of asked picture that no demonstration shows but the rule paints/needs
    st["with a colour in the asked picture that no demonstration has"] += bool(ask_ - demo)
print(dict(st)); print("easy marks: is the one marked colour of the asked pictures shown in the demonstrations' marks?", "always, by one_colour over all pairs"); print("seconds", round(time.time() - T0), "peak GiB", round(torch.cuda.max_memory_reserved() / 2**30, 2))
