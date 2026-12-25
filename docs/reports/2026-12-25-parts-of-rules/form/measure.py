# Read into train.py. Everything is asked on test pictures, whole answer right, in percent. In every question the picture is one on which no other rule gives the same answer.
CHUNK, MANY = 1024, ENV("MANY", 4096)
KNOWN = {k: m.nonzero().to(dev) for k, m in GROUPS.items()}
def read(x, y):                                                                # the codes of many pairs, in pieces of one size
    global LASTCUT
    n = len(x); pad = (-n) % CHUNK; x, y = (torch.cat((z, z[:1].expand(pad, -1))) for z in (x, y)); v = []; c = []; G3 = []
    for i in range(0, len(x), CHUNK): xx, yy = x[i:i + CHUNK], y[i:i + CHUNK]; g3 = [cut(xx, yy).argmax(-1)] if READ == "split" else []; G3.extend(g3); a, b, _, _ = prog(xx, yy, *g3); v.append(a); c.append(b)
    LASTCUT = torch.cat(G3)[:n] if G3 else None; return torch.cat(v)[:n], torch.cat(c)[:n]
def words_of(c, a, others):
    x, y, r1, r2 = shown(test, c, a, others); true = shown.between; v, _ = read(x, y); words_of.cut = None if LASTCUT is None else (LASTCUT == true).all(1); w1, w2 = words(v.float(), r1, r2); return w1, w2, (everything(v.float(), r1, r2) if ARM == "sideall" else None)
def other_piece(p, c, a, kind):                                                # another choice (or action) that also tells its rule on this picture; -1 where there is none
    t = test.tells[p]; w = (t[torch.arange(len(p), device=dev), :, a] if kind == "choice" else t[torch.arange(len(p), device=dev), c]).float().scatter(1, (c if kind == "choice" else a)[:, None], 0.); w = w * (torch.arange(w.shape[1], device=dev) != (RC if kind == "choice" else RA)); has = w.sum(1) > 0
    return torch.where(has, torch.multinomial(torch.where(has[:, None], w, torch.ones_like(w)), 1)[:, 0], torch.full_like(c, -1))
@torch.no_grad()
def ask(group, others, full, by=None, table=None):
    """One group of pairings, one kind of demonstrations. table: (words of step 1 by choice, words of step 2 by action), one fixed program each, in place of reading."""
    state = torch.cuda.get_rng_state(); torch.cuda.manual_seed(999); res = {}; tot = {}
    def add(name, ok, on=None): on = torch.ones_like(ok) if on is None else on; v = tot.setdefault(name, [0, 0]); v[0] += float((ok & on).sum()); v[1] += float(on.sum())
    for _ in range(MANY // CHUNK):
        k = KNOWN[group][rnd(len(KNOWN[group]), CHUNK)]; c, a = k[:, 0], k[:, 1]; p = test.draw(c, a); x = test.picture(p); sel = test.chosen(p, c); drawn, y = torch.where(sel, x, torch.zeros_like(x)), do_many(a, x, sel); true = between_of(x, sel)
        with torch.autocast("cuda", torch.bfloat16):
            w1, w2, al = words_of(c, a, others) if table is None else (table[0][c], table[1][a], None); mid, out = carry_out(x, w1, w2, allw=al); right = lambda z, t: (z == t).all(1); good = right(out, y); add("answer", good); (add("what was chosen in a shown pair", words_of.cut) if table is None and READ == "split" else None); add("choice", right(mid, true if ARM == "marked" else drawn))
            if by is not None: by[0].index_put_((c, a), good.float(), accumulate=True); by[1].index_put_((c, a), torch.ones(len(c), device=dev), accumulate=True)
            if not full: continue
            if LIST and TOLD: add("step 2, true choice handed", right(carry_out(x, w1, w2, handed=true)[1], y))
            c2, a2 = other_piece(p, c, a, "choice"), other_piece(p, c, a, "action"); h1, h2 = c2 >= 0, a2 >= 0; c2, a2 = c2.clamp(min=0), a2.clamp(min=0); sel2 = test.chosen(p, c2); yc, ya = do_many(a, x, sel2), do_many(a2, x, sel)
            if table is None:
                o1, _, _ = words_of(c2, partner("action", c2, a, 1)[:, 0], False); _, o2, _ = words_of(partner("choice", a2, c, 1)[:, 0], a2, False)        # programs of another choice and of another action, read from rules met
            else: o1, o2 = table[0][c2], table[1][a2]
            if ARM != "sideall":
                z = carry_out(x, o1, w2)[1]; add("wrong choice program: still right", right(z, y), h1); add("wrong choice program: follows it", right(z, yc), h1)
                z = carry_out(x, w1, o2)[1]; add("wrong action program: still right", right(z, y), h2); add("wrong action program: follows it", right(z, ya), h2)
            if LIST and TOLD:
                z = carry_out(x, w1, w2, handed=between_of(x, sel2))[1]; add("another choice handed: follows it", right(z, yc), h1); add("another choice handed: ignores it", right(z, y), h1)
                m = test.many[p].long(); size = 1 + (torch.rand(CHUNK, device=dev) * (m - 1)).long(); u = torch.rand(CHUNK, MOST, device=dev) + 9 * (torch.arange(MOST, device=dev) >= m[:, None]); bits = ((u.argsort(1).argsort(1) < size[:, None]) * (1 << torch.arange(MOST, device=dev))).sum(1); sr = cells_of(test.mask[p], bits); yr = do_many(a, x, sr); dif = (yr != y).any(1) & (yr != x).any(1)
                z = carry_out(x, w1, w2, handed=between_of(x, sr))[1]; add("random objects handed: follows it", right(z, yr), dif); add("random objects handed: ignores it", right(z, y), dif)
    torch.cuda.set_rng_state(state); return {k: round(100 * v[0] / max(1, v[1]), 1) for k, v in tot.items()}
@torch.no_grad()
def book():
    """Is a piece one program? 512 pairs for every choice and for every action, from rules met: how often two pairs of DIFFERENT partners have the same program; the commonest program of each."""
    res = {}; tabs = []
    for step, many, of in ((0, C, "action"), (1, A, "choice")):
        piece = torch.arange(many, device=dev).repeat_interleave(512); mate = partner(of, piece, piece * 0 + (RA if of == "action" else RC), 2)[torch.arange(len(piece), device=dev), rnd(2, len(piece))]; c, a = (piece, mate) if step == 0 else (mate, piece); p = learn.draw(c, a); x = learn.picture(p)
        with torch.autocast("cuda", torch.bfloat16): v, ch = read(x, do_many(a, x, learn.chosen(p, c)))
        ch = ch[:, step * S:step * S + S]; whole = (ch * K ** torch.arange(S, device=dev)).sum(1).view(many, 512); m = mate.view(many, 512); same, other = [], []
        for i in range(many):
            d = m[i][:, None] != m[i][None]; same.append((whole[i][:, None] == whole[i][None])[d].float().mean()); j = [k for k in range(many) if k != i]; other.append((whole[i][:, None, None] == whole[j][None]).float().mean())
        best = [whole[i].mode().values for i in range(many)]; share = [(whole[i] == best[i]).float().mean() for i in range(many)]; nm = "choice" if step == 0 else "action"
        res[f"{nm}: same program, same piece"] = round(100 * torch.stack(same).nanmean().item(), 1); res[f"{nm}: same program, other piece"] = round(100 * torch.stack(other).mean().item(), 1); res[f"{nm}: share of its commonest program"] = round(100 * torch.stack(share).mean().item(), 1); res[f"{nm}: different commonest programs"] = f"{len({int(b) for b in best})} of {many}"
        cs = torch.stack([ch.view(many, 512, S)[i][(whole[i] == best[i]).nonzero()[0, 0]] for i in range(many)]); val = F.normalize(net.codes.detach(), dim=-1)[cs]; w = norm(val @ net.write) + net.role[step * S:step * S + S]; tabs.append(w.repeat(1, 2, 1))
    return res, tabs
@torch.no_grad()
def by_running(group, tables, n=512):
    """The asked rule's own two pairs are shown, but nobody reads them: every list of one fixed program a choice and one an action (14 x 13) is run on the two pairs, the one that gets most
    of their cells right is kept (whole pairs first) and is asked on the new picture."""
    state = torch.cuda.get_rng_state(); torch.cuda.manual_seed(998); k = KNOWN[group][rnd(len(KNOWN[group]), n)]; c, a = k[:, 0], k[:, 1]; p = test.draw(c, a); x = test.picture(p); y = do_many(a, x, test.chosen(p, c)); q = test.draw(c.repeat_interleave(2), a.repeat_interleave(2)); X = test.picture(q); Y = do_many(a.repeat_interleave(2), X, test.chosen(q, c.repeat_interleave(2))); score = torch.zeros(n, C, A, device=dev)
    with torch.autocast("cuda", torch.bfloat16):
        for i in range(C):
            w1 = tables[0][i].expand(2 * n, -1, -1); mid = carry_out(X, w1, tables[1][0].expand(2 * n, -1, -1), only_first=True)
            for j in range(A): z = carry_out(X, w1, tables[1][j].expand(2 * n, -1, -1), between=mid)[1]; hit = (z == Y).float(); score[:, i, j] = (100 * hit.all(1) + hit.mean(1)).view(n, 2).sum(1)
        top, best = score.flatten(1).max(1); i, j = best // A, best % A; z = torch.cat([carry_out(torch.cat((x, x))[:2 * n], torch.cat((tables[0][i],) * 2), torch.cat((tables[1][j],) * 2))[1][:n]])
    torch.cuda.set_rng_state(state); f = lambda v: round(100 * v.float().mean().item(), 1); return {"answer": f((z == y).all(1)), "a list explains both pairs": f(top >= 200), "the list is the rule's": f((i == c) & (j == a))}
def measure(full=False):
    r = {}; 
    for gname in GROUPS if full else ("met", "never"):
        for others in (False, True): r[f"{gname}, {'others' if others else 'own'}"] = ask(gname, others, full)
    if full:
        r["codes"], tabs = book()
        for gname in GROUPS: r[f"{gname}, one fixed program a piece"] = ask(gname, None, ARM != "sideall", table=tabs) if ARM != "sideall" else {}
        if ARM != "sideall":
            for gname in GROUPS: r[f"{gname}, own pairs, list found by running"] = by_running(gname, tabs)
        by = [torch.zeros(C, A, device=dev), torch.zeros(C, A, device=dev)]; ask("never", True, False, by=by); f = lambda d, nm: {n: round(100 * (by[0].sum(d)[i] / by[1].sum(d)[i].clamp(min=1)).item(), 1) for i, n in enumerate(nm) if by[1].sum(d)[i] > 0}; r["never, others, by action"], r["never, others, by choice"] = f(0, ACTIONS), f(1, CHOICES)
    return r
