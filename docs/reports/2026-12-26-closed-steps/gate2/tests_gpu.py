"""tests_gpu.py <gate | off | colour | few>   On the card, a minute each. gate: arm half of gate.py, its first 6 updates (the last 2 with tries) on fixed questions. again: gate.py once more, how exact the card is. off: gate2.py with the colour part off and the demonstrations not renamed: must give the same losses.
colour, few: gradients of the new parts in the first update, do the picks move, stop and go on."""
import sys, os, pickle; WHO = sys.argv[1]; H = os.path.dirname(os.path.abspath(__file__)); FILE = H + "/logs/first_updates.pkl"
def head(p): t = open(p).read(); return compile(t[:t.rindex('if __name__ == "__main__":')], p, "exec")
if WHO in ("gate", "again"): sys.argv = ["gate.py", "half", "1", "3000"]; __file__ = H + "/../../final/arc/gate.py"
else: sys.argv = ["gate2.py", "colour" if WHO == "off" else WHO, "1", "3000"]; __file__ = H + "/gate2.py"
exec(head(__file__)); torch.cuda.set_per_process_memory_fraction(6 * 2**30 / torch.cuda.get_device_properties(0).total_memory); torch.backends.cuda.matmul.allow_tf32 = True
if WHO == "off": naming = lambda g, k, ask, col, r: (torch.arange(11), np.arange(10))
r = random.Random(100); B = [batch(r.sample(D["train"], 24), r, True, True, ask=ASK) for _ in range(6)]; build_all(); m.train(); s.train()
if WHO == "off": s.off = True
def fresh(): return torch.optim.AdamW(groups() if WHO not in ("gate", "again") else [dict(params=[*m.parameters()], lr=2e-4), dict(params=[*s.parameters()], lr=1e-3)], weight_decay=0.01, fused=True)
def update(b, i, tries, show=False):
    torch.manual_seed(i); b = ready(cuda(pickle.loads(pickle.dumps(b))))
    for g, l in zip(opt.param_groups, (2e-4, 1e-3)): g["lr"] = l * min(1, (i + 1) / 60)
    with amp(): l, v, h, parts = losses(b, tries, .2)
    l.backward()
    if show: say(f"  gradient in update {i + 1}:", {n: float(f"{p.grad.norm():.2e}") if p.grad is not None else None for n, p in s.named_parameters()}, "| of the network", round(float(torch.stack([p.grad.norm() for p in m.parameters() if p.grad is not None]).norm()), 3))
    torch.nn.utils.clip_grad_norm_([*m.parameters(), *s.parameters()], 1.0); opt.step(); opt.zero_grad(set_to_none=True); s.after(v.detach(), h); return [round(x, 6) for x in [float(l.detach())] + parts.tolist()]
opt = fresh(); 
if WHO in ("gate", "again", "off"):
    L = [update(b, i, 6 if i > 3 else 0) for i, b in enumerate(B)]
    if WHO == "gate": pickle.dump(L, open(FILE, "wb")); say(L)
    else: old = pickle.load(open(FILE, "rb")); say(f"losses of the first 6 updates, gate.py / {WHO}:"); [say("  ", a, "|", b, "| largest difference", f"{max(abs(x - y) for x, y in zip(a, b)):.1e}") for a, b in zip(old, L)]
else:
    def said():
        s.eval()
        with torch.no_grad(), amp(): v = [read(ready(cuda(pickle.loads(pickle.dumps(b)))))[0] for b in B]
        s.train(); return torch.cat([torch.cat((x[..., 32:], 1 - x[..., 32:].sum(-1, keepdim=True)), -1).argmax(-1) for x in v])
    say(WHO, "code part before the norm, rms", round(float((F.normalize(s.codes[0], dim=-1) @ s.write[0]).square().mean().sqrt()), 3), "| the ten colours' vectors, mean cosine", round(float((s.palette() @ s.palette().T / 384).fill_diagonal_(0).sum() / 90), 3)); start = {n: p.detach().clone() for n, p in s.named_parameters()}
    say("  first update", update(B[0], 0, 0, True)); a = said(); first = a
    for i in range(1, 25):
        L = update(B[i % 6], i, 0, i == 1)
        if i in (1, 2, 6, 12, 24): c = said(); say(f"  after {i + 1} updates: picks changed since the first {round(100 * float((c != first).float().mean()), 1)}%, different names a place {[len(c[:, k].unique()) for k in (0, 1)]}, none {[round(float((c[:, k] == 10).float().mean()), 2) for k in (0, 1)]}", L)
    say("  moved since the start, rms:", {n: float(f"{(p.detach() - start[n]).square().mean().sqrt():.1e}") for n, p in s.named_parameters()})
    P = H + "/logs/stop_test.pt"; torch.save(dict(model=m.state_dict(), steps=s.state_dict(), opt=opt.state_dict(), i=25), P); one = [update(B[1], 25, 0), update(B[2], 26, 6)]; c = torch.load(P, map_location=DEV, weights_only=False); os.remove(P)
    build_all(); m.load_state_dict(c["model"]); s.load_state_dict(c["steps"]); s.seen = 25; m.train(); s.train(); opt = fresh(); opt.load_state_dict(c["opt"]); say("  stopped after 25 and gone on, the next two updates:", one, [update(B[1], 25, 0), update(B[2], 26, 6)])
say(f"{WHO}: {time.time() - T0:.0f} s, peak {torch.cuda.max_memory_reserved() / 2**30:.1f} GiB")
