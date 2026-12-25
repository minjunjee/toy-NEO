"""What stands between "choose something" and "do something with it"? A small world on one GPU.
    python train.py <arm> <seed> <updates>         settings by environment: OTHERS (share of the training questions asked by demonstrations of OTHER rules), Q (questions an update), NAME
A rule is a choice (14 of them, "the largest") and an action (13, "erase"). A reader sees every shown pair (picture, answer) alone and writes a program for step 1 and one for step 2, S codes
each, all from one book. One executor (the same layers in every step and every arm) carries them out. Two pairs are read for every step.
    own      both programs come from two pairs of the asked rule itself
    others   the program of step 1 comes from two rules with the same choice and other actions, that of step 2 from two rules with the same action and other choices
Every arm is asked the same two things for every training question: draw what is chosen (on black), and give the answer. The arms differ only in what stands between the steps:
    side     nothing: the codes of both steps are read side by side in all rounds, the picture is seen in every round. "Draw what is chosen" is asked with step 2 left empty
    sideall  side, but every pair hands over all its codes and nobody says which pair shares what (the form of the outside plan)
    marked   a list; step 1 writes the picture with the chosen things painted in one marking colour (9), step 2 sees this grid and its own program and nothing else
    free     a list; as marked, but what is written between is not told: the network finds its own use of the ten colours (gradient straight through the hard choice). With step 2 left empty it
             must draw what is chosen
    drawn    a list; step 1 draws what is chosen on black, step 2 sees the ORIGINAL picture and that drawing
    READ=whole (above): the reader sees (picture, answer) and writes both programs at once.
    READ=split: the reader first writes the grid between the steps for the shown pair, "what was chosen here" (taught on the training pairs, where it is known), and then reads step 1 from
                (picture, that grid) and step 2 from (picture, that grid, answer). At test it uses the grid it wrote itself.
    open     drawn, but as in free nobody says what step 1 should write
    GUESS=1  (drawn with READ=split, own demonstrations): what stands between is known on the share KNOW of the questions only. There the reader learns to tell "what was chosen" from (picture,
             answer). On all other questions its guess takes the place of the truth, for the shown pairs and for the asked one. The first WARM updates count the known questions alone.
             KRULES=22: the known questions come from 22 fixed rules, the others from the other rules, for which what stands between is never known.
    random   drawn, but in training the choice handed to step 2 is a random set of objects, and the answer is the action on that set
"""
import sys, os, json, time, math, torch, torch.nn as nn, torch.nn.functional as F
from scenes import C, A, CHOICES, ACTIONS, act, grids, cells_of, MARK, N, SIDE, MOST
ARM, SEED, UP = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); ENV = lambda k, d: type(d)(os.environ.get(k, d)); HERE = os.path.dirname(os.path.abspath(__file__))
assert ARM in ("side", "sideall", "marked", "free", "open", "drawn", "random"); TOLD = ARM not in ("free", "open"); LIST = not ARM.startswith("side")
dev = "cuda"; torch.cuda.set_per_process_memory_fraction(.058); torch.set_num_threads(4); torch.set_float32_matmul_precision("high")
W, D, S, K, ROUNDS, READER, Q, OTHERS, LR, LOOK, READ = ENV("W", 192), 32, ENV("S", 2), ENV("K", 256), ENV("ROUNDS", 4), ENV("READER", 4), ENV("Q", 192), ENV("OTHERS", .5), ENV("LR", 1e-3), ENV("LOOK", .7), ENV("READ", "whole"); COL = 10; TELL, KNOW = ENV("TELL", 1.0), ENV("KNOW", 0.0); HAND = ENV("HAND", "true"); GUESS, WARM, KRULES = ENV("GUESS", 0), ENV("WARM", 2000), ENV("KRULES", 0)      # KNOW: in open, the share of the questions on which what stands between is known (told to step 1, handed to step 2; HAND=random hands step 2 a random choice there, as in the arm random). TELL=0: "draw what is chosen" is never asked in training (side, free, open)
NAME = ENV("NAME", f"{ARM}_{'own' if OTHERS == 0 else 'both'}"); INFO = {"arm": ARM, "read": READ, "tell": TELL, "know": KNOW, "hand": HAND, "guess": GUESS, "rules known": KRULES, "seed": SEED, "others": OTHERS, "name": NAME}
# ---- pictures and rules. Which pairings are met changes with the seed
raw = torch.load(ENV("DATA", f"{HERE}/data/world{SEED}.pt")); g = torch.Generator().manual_seed(77 + SEED)
RC, RA = int(torch.randint(C, (1,), generator=g)), int(torch.randint(A, (1,), generator=g))          # the choice and the action that are met in two pairings only
POSSIBLE = raw["test"]["tells"].any(0)                # "paint the red ones red" does nothing
core = POSSIBLE.clone(); core[RC] = False; core[:, RA] = False; cells = core.nonzero()
while True:
    never = torch.zeros(C, A, dtype=torch.bool); k = cells[torch.randperm(len(cells), generator=g)[:len(cells) // 3]]; never[k[:, 0], k[:, 1]] = True; met = core & ~never
    if (met.sum(1)[torch.arange(C) != RC] >= 6).all() and (met.sum(0)[torch.arange(A) != RA] >= 6).all(): break
ra = [a for a in torch.randperm(A, generator=g).tolist() if a != RA][:2]; rc = [c for c in torch.randperm(C, generator=g).tolist() if c != RC][:2]; met[RC, ra] = True; met[rc, RA] = True; met &= POSSIBLE
few_c, few_a = torch.zeros_like(met), torch.zeros_like(met); few_c[RC] = ~met[RC]; few_c[RC, RA] = False; few_a[:, RA] = ~met[:, RA]; few_a[RC, RA] = False; few_c &= POSSIBLE; few_a &= POSSIBLE
GROUPS = {"met": met & core, "never": never, "few choice": few_c, "few action": few_a}; met_d = met.to(dev)
class Pool:
    """Pictures and, for every rule, the numbers of those on which a pair tells the rule: first a list with the look of the rule's choice, then a list with any look."""
    def __init__(s, r):
        s.mask, s.colour, s.picks, s.many = (r[k].to(dev) for k in ("mask", "colour", "picks", "many")); tells = r["tells"]; s.tells = tells.to(dev) if len(tells) < 500000 else None; most = 60000; n = C * A; s.at = torch.zeros(2 * n, most, dtype=torch.int32); s.len = torch.zeros(2 * n, dtype=torch.long)
        for c in range(C):
            own = r["theme"] == c
            for a in range(A):
                for j, on in enumerate((tells[:, c, a] & own, tells[:, c, a])): i = on.nonzero()[:, 0]; i = i[torch.randperm(len(i), generator=g)[:most]]; s.at[2 * (c * A + a) + j, :len(i)] = i.int(); s.len[2 * (c * A + a) + j] = len(i)
        assert s.len[POSSIBLE.flatten().repeat_interleave(2)].min() > 30; s.at, s.len = s.at.to(dev), s.len.to(dev)
    def draw(s, c, a):                                                         # a picture for each rule
        r = 2 * (c * A + a) + (torch.rand(len(c), device=dev) >= LOOK).long(); return s.at[r, (torch.rand(len(c), device=dev) * s.len[r]).long()].long()
    def picture(s, i): return grids(s.mask[i], s.colour[i])
    def chosen(s, i, c): return cells_of(s.mask[i], s.picks[i, c])
@torch.compile
def do_many(a, g, sel):                                                        # action a[i] on picture i; all 13 are worked out and one is taken, so nothing waits for the GPU
    return torch.stack([act(k, g, sel) for k in range(A)], 1)[torch.arange(len(a), device=a.device), a]
learn, test = Pool(raw["learn"]), Pool(raw["test"]); del raw
torch.manual_seed(SEED); torch.cuda.manual_seed(SEED); rnd = lambda m, *s: torch.randint(m, s, device=dev)
# ---- the network
look = lambda table, i: F.one_hot(i, len(table)).to(table.dtype) @ table                  # table[i], with a fast way back
norm = lambda z: F.rms_norm(z, (z.shape[-1],)); HD = 32
def turn():                                                                    # places as rotations: half of a head for the row, half for the column
    f = 1 / (30 ** (torch.arange(0, HD // 2, 2) / (HD // 2))); r, c = torch.arange(N) // SIDE, torch.arange(N) % SIDE; ang = torch.cat((r[:, None] * f, c[:, None] * f), 1); return ang.cos(), ang.sin()
def rot(q, cs, sn): a, b = q[..., ::2], q[..., 1::2]; return torch.stack((a * cs - b * sn, a * sn + b * cs), -1).flatten(-2)
class Layer(nn.Module):
    def __init__(s, cross):
        super().__init__(); s.q, s.o, s.up, s.down = nn.Linear(W, 3 * W, bias=False), nn.Linear(W, W, bias=False), nn.Linear(W, 5 * W, bias=False), nn.Linear(5 * W // 2, W, bias=False); s.cross = cross; c, d = turn(); s.register_buffer("cs", c), s.register_buffer("sn", d)
        if cross: s.cq, s.ck, s.co = nn.Linear(W, W, bias=False), nn.Linear(W, 2 * W, bias=False), nn.Linear(W, W, bias=False)
    def forward(s, h, c=None):
        n, l, _ = h.shape; q, k, v = s.q(norm(h)).view(n, l, 3, W // HD, HD).permute(2, 0, 3, 1, 4); r = lambda z: torch.cat((rot(z[:, :, :N], s.cs, s.sn), z[:, :, N:]), 2).to(v.dtype)
        h = h + s.o(F.scaled_dot_product_attention(r(q), r(k), v).transpose(1, 2).reshape(n, l, W))
        if s.cross: m = c.shape[1]; q = s.cq(norm(h)).view(n, l, W // HD, HD).transpose(1, 2); k, v = s.ck(c).view(n, m, 2, W // HD, HD).permute(2, 0, 3, 1, 4); h = h + s.co(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(n, l, W))
        a, b = s.up(norm(h)).chunk(2, -1); return h + s.down(a * F.silu(b))
class Net(nn.Module):
    def __init__(s):
        super().__init__(); e = lambda n: nn.Parameter(torch.randn(n, W) * .5); s.x, s.y, s.ask, s.pos, s.pos2 = e(COL), e(COL), e(2 * S), e(N), e(N); s.see, s.second = e(COL), e(COL + 1)
        s.reader = nn.ModuleList([Layer(False) for _ in range(READER)]); s.loop = nn.ModuleList([Layer(True) for _ in range(2)]); s.head = nn.Linear(W, COL); s.keep = nn.Parameter(torch.tensor(2.))
        s.out, s.write = nn.Parameter(torch.randn(2 * S, W, D) * W ** -.5), nn.Parameter(torch.randn(D, W)); s.empty, s.role = e(2), nn.Parameter(torch.randn(2 * S, W) * .3); s.codes = nn.Parameter(F.normalize(torch.randn(K, D), dim=-1))
        for l in [*s.reader, *s.loop]: nn.init.zeros_(l.o.weight); nn.init.zeros_(l.down.weight); (nn.init.zeros_(l.co.weight) if l.cross else None)
        if READ == "split": s.third, s.mode, s.cuthead = e(COL), e(3), nn.Linear(W, COL)
        s.register_buffer("centre", torch.zeros(2 * S, D)); s.register_buffer("usage", torch.full((K,), 1 / K))
    def through(s, h):
        h = torch.cat((h + s.pos, s.ask.expand(len(h), -1, -1)), 1)
        for l in s.reader: h = l(h)
        return h
    def cut(s, x, y): return s.cuthead(norm(s.through(look(s.x, x) + look(s.y, y) + s.mode[0])[:, :N])).float() + s.keep.float() * F.one_hot(x, COL)     # a shown pair -> what was chosen in it, drawn on black
    def program(s, x, y, m=None):                                              # pairs (p, 64), (p, 64) -> values (p, 2S, D), code numbers, book loss, raw vectors
        if m is None: h = s.through(look(s.x, x) + look(s.y, y))[:, N:]
        else: z = s.through(torch.cat((look(s.x, x) + look(s.third, m) + s.mode[1], look(s.x, x) + look(s.third, m) + look(s.y, y) + s.mode[2])))[:, N:]; a, b = z.chunk(2); h = torch.cat((a[:, :S], b[:, S:]), 1)
        with torch.autocast("cuda", enabled=False):
            raw = torch.einsum("psw,swd->psd", norm(h.float()), s.out); v = F.normalize(raw - s.centre, dim=-1); c = F.normalize(s.codes, dim=-1); ch = (v.detach() @ c.detach().t()).argmax(-1); near = F.embedding(ch, c)
            return v + (near - v).detach(), ch, ((near - v.detach()).square() + .25 * (near.detach() - v).square()).sum(-1).mean(), raw
    def forward(s, see, base, c, rounds: int):                                  # what a step sees (n, 64, W), the grid whose colours are the default answer, its codes (n, m, W)
        inp = see + s.pos2; h = inp
        for r in range(rounds):
            if r: h = h + inp
            for l in s.loop: h = l(h, c)
        return s.head(norm(h)).float() + s.keep.float() * F.one_hot(base, COL)
    @torch.no_grad()
    def count(s, raw, ch, move):
        s.centre.mul_(.98).add_(raw.mean(0), alpha=.02); u = torch.bincount(ch.flatten(), minlength=K).float(); s.usage.mul_(.98).add_(u / u.sum(), alpha=.02)
        if move:
            bad = (s.usage < .1 / K).nonzero().flatten(); v = F.normalize(raw - s.centre, dim=-1).reshape(-1, D); far = (2 - 2 * (v @ F.normalize(s.codes, dim=-1).t()).amax(1)).clamp(min=0); far = torch.where(far > 1e-6, far, 0 * far); bad = bad[: int((far > 0).sum())]
            if len(bad): s.codes.data[bad] = v[torch.multinomial(far, len(bad))]; s.usage[bad] = 1 / K
net = Net().to(dev); opt = torch.optim.AdamW(net.parameters(), LR, weight_decay=.01, fused=True, betas=(.9, .98)); prog, run, cut = torch.compile(net.program), torch.compile(net.__call__), torch.compile(net.cut)
def words(v, r1, r2):
    """v (p, 2S, D) values of all pairs, r1 and r2 (n, 2) the pairs that hand over the program of step 1 and of step 2 -> the words of step 1 and of step 2 (n, 2S, W)."""
    w = norm(v @ net.write) + net.role; f = lambda r, k: F.embedding(r, w[:, k * S:k * S + S].flatten(1)).view(len(r), 2 * S, W); return f(r1, 0), f(r2, 1)
def carry_out(x, w1, w2, handed=None, allw=None, between=None, only_first=False):
    """Both steps with the network's own writing between them. handed: what step 2 is given in place of what step 1 wrote. Gives (what stands between or None, answer), as numbers."""
    e = net.empty; n = len(x); no = lambda k: e[k].expand(n, 1, W); blank = net.second[COL].expand(n, N, W); pick = lambda z: z.argmax(-1)
    if between is not None and LIST: return None, pick(run(look(net.see, between) + (blank if ARM in ("marked", "free") else 0), between, w2, ROUNDS) if ARM in ("marked", "free") else run(look(net.see, x) + look(net.second, between), x, w2, ROUNDS))
    if only_first: return pick(run(look(net.see, x) + blank, x, w1, ROUNDS)) if LIST else 0
    if not LIST:
        both = allw if allw is not None else torch.cat((w1, w2), 1); drawn = pick(run(look(net.see, x) + blank, x, torch.cat((w1, no(1)), 1), ROUNDS)) if between is None else None; return drawn, pick(run(look(net.see, x) + blank, x, both, 2 * ROUNDS))
    mid = pick(run(look(net.see, x) + blank, x, w1, ROUNDS)); between = mid if handed is None else handed
    if ARM == "open": see = look(net.see, x) + look(net.second, between); return pick(run(see, x, no(1), ROUNDS)), pick(run(see, x, w2, ROUNDS))
    if ARM in ("marked", "free"): return (mid if ARM == "marked" else pick(run(look(net.see, mid) + blank, mid, no(1), ROUNDS))), pick(run(look(net.see, between) + blank, between, w2, ROUNDS))
    return mid, pick(run(look(net.see, x) + look(net.second, between), x, w2, ROUNDS))
def between_of(x, sel): return torch.where(sel, torch.full_like(x, MARK), x) if ARM == "marked" else torch.where(sel, x, torch.zeros_like(x))    # what step 1 should write
# ---- a batch: which pairs are shown, which question is asked
def partner(of, given, avoid, n):                                              # n different met partners for each piece, not `avoid`; twice the same one where there are not enough
    w = (met_d if of == "action" else met_d.t())[given].float().scatter(1, avoid[:, None], 0.); e = -torch.log(torch.rand_like(w).clamp(min=1e-9)) / w.clamp(min=1e-9); e = torch.where(w > 0, e, torch.full_like(e, 1e30)); o = e.argsort(1)[:, :n]; ok = w.gather(1, o) > 0; return torch.where(ok, o, o[:, :1])
def shown(pool, c, a, others):
    """The pairs for rules (c, a) -> pictures, answers, and per question the numbers of the pairs for step 1 and for step 2."""
    n = len(c); i = torch.arange(2 * n, device=dev).view(n, 2)
    if others: a1, c2 = partner("action", c, a, 2), partner("choice", a, c, 2); cc, aa = torch.cat((c.repeat_interleave(2), c2.flatten())), torch.cat((a1.flatten(), a.repeat_interleave(2))); r1, r2 = i, i + 2 * n
    else: cc, aa = c.repeat_interleave(2), a.repeat_interleave(2); r1 = r2 = i
    p = pool.draw(cc, aa); x = pool.picture(p); sel = pool.chosen(p, cc); shown.between = torch.where(sel, x, torch.zeros_like(x)); return x, do_many(aa, x, sel), r1, r2
RULES = met.nonzero().to(dev); ORDER = torch.randperm(len(RULES), generator=g).to(dev); no_ = int(Q * OTHERS)
def weigh(logits, y, x): ch = (y != x).float(); w = 1 + 4 * ch; return (F.cross_entropy(logits.flatten(0, 1), y.flatten(), reduction="none").view_as(y) * w).sum(1) / w.sum(1)
def loss_of():
    k = RULES[rnd(len(RULES), Q)]
    if KRULES: m = int(Q * KNOW); k = torch.cat((RULES[ORDER[KRULES:]][rnd(len(RULES) - KRULES, Q - m)], RULES[ORDER[:KRULES]][rnd(KRULES, m)]))
    c, a = k[:, 0], k[:, 1]; parts, M = [], []
    for on, o in ((slice(0, no_), True), (slice(no_, Q), False)):
        if len(c[on]): parts.append(shown(learn, c[on], a[on], o)); M.append(shown.between)
    off = 0; X, Y, R1, R2 = [], [], [], []
    for x, y, r1, r2 in parts: X.append(x); Y.append(y); R1.append(r1 + off); R2.append(r2 + off); off += len(x)
    p = learn.draw(c, a); x = learn.picture(p); sel = learn.chosen(p, c); drawn = torch.where(sel, x, torch.zeros_like(x)); y = do_many(a, x, sel)
    if ARM == "random" or HAND == "random":                                                        # any one or more of the objects, not all: how many is drawn first
        m = learn.many[p].long(); size = 1 + (torch.rand(Q, device=dev) * (m - 1)).long(); u = torch.rand(Q, MOST, device=dev) + 9 * (torch.arange(MOST, device=dev) >= m[:, None]); bits = ((u.argsort(1).argsort(1) < size[:, None]) * (1 << torch.arange(MOST, device=dev))).sum(1); sel2 = cells_of(learn.mask[p], bits); sel2 = sel2 if ARM == "random" else torch.where(torch.arange(Q, device=dev)[:, None] >= Q - int(Q * KNOW), sel2, sel); y = do_many(a, x, sel2)
    else: sel2 = sel
    with torch.autocast("cuda", torch.bfloat16):
        cuts = 0.
        if GUESS:
            assert READ == "split" and ARM == "drawn" and no_ == 0; m = int(Q * KNOW); XX, YY, MM = torch.cat((X[0], x)), torch.cat((Y[0], y)), torch.cat((M[0], drawn)); own = torch.cat((torch.arange(2 * (Q - m), 2 * Q, device=dev), torch.arange(3 * Q - m, 3 * Q, device=dev)))
            z = cut(XX[own], YY[own]); weigh(z, MM[own], XX[own]).mean().backward()
            with torch.no_grad(): MM = cut(XX, YY).argmax(-1).index_copy(0, own, MM[own])
            M, drawn = [MM[:2 * Q]], MM[2 * Q:]
        elif READ == "split": z = cut(torch.cat(X), torch.cat(Y)); cl = weigh(z, torch.cat(M), torch.cat(X)).mean(); cl.backward(); cuts = (z.argmax(-1) == torch.cat(M)).all(1).float().mean()
        v, ch, book, raw = prog(torch.cat(X), torch.cat(Y), *([torch.cat(M)] if READ == "split" else [])); r1, r2 = torch.cat(R1), torch.cat(R2); w1, w2 = words(v, r1, r2); e = net.empty; no = lambda k: e[k].expand(Q, 1, W); blank = net.second[COL].expand(Q, N, W)
        if ARM == "side" or ARM == "sideall":
            if ARM == "side": both = torch.cat((w1, w2), 1)
            else: both = everything(v, r1, r2)
            o1 = run(look(net.see, x) + blank, x, torch.cat((w1, no(1)), 1), ROUNDS); o2 = run(look(net.see, x) + blank, x, both, 2 * ROUNDS); l1, l2, t1 = weigh(o1, drawn, x), weigh(o2, y, x), drawn
        elif not TOLD:
            z = run(look(net.see, x) + blank, x, w1, ROUNDS); pr = z.softmax(-1); mid = z.argmax(-1); hard = F.one_hot(mid, COL).float() + pr - pr.detach(); m = int(Q * KNOW); told = 0.
            if m: told = weigh(z[-m:], drawn[-m:], x[-m:]).sum() / Q; hard = torch.cat((hard[:-m], F.one_hot(torch.where(sel2, x, torch.zeros_like(x))[-m:], COL).float()))
            see, base = (hard @ net.see + blank, mid) if ARM == "free" else (look(net.see, x) + hard @ net.second[:COL], x)
            o = run(torch.cat((see, see)), torch.cat((base, base)), torch.cat((w2, no(1).expand(-1, 2 * S, -1))), ROUNDS); o2, o1 = o.chunk(2); l1, l2, t1 = weigh(o1, drawn, x), weigh(o2, y, x) + told, drawn
        else:
            t1, h2 = (drawn, drawn) if GUESS else (between_of(x, sel), between_of(x, sel2)); s2 = look(net.see, h2) + blank if ARM == "marked" else look(net.see, x) + look(net.second, h2); base = torch.cat((x, h2 if ARM == "marked" else x))
            o = run(torch.cat((look(net.see, x) + blank, s2)), base, torch.cat((w1, w2)), ROUNDS); o1, o2 = o.chunk(2); l1, l2 = weigh(o1, t1, x), weigh(o2, y, x)
            if GUESS and loss_of.u <= WARM: on = (torch.arange(Q, device=dev) >= Q - m) * Q / m; l1, l2 = l1 * on, l2 * on
    ok1, ok2 = (o1.argmax(-1) == t1).all(1), (o2.argmax(-1) == y).all(1); return TELL * l1.mean() + l2.mean() + book, ch, raw, torch.stack((ok1[no_:].float().mean(), ok2[no_:].float().mean(), ok1[:no_].float().mean(), ok2[:no_].float().mean()))
def everything(v, r1, r2):                                                     # sideall: all codes of the four pairs; two of them stand twice where the pairs are the rule's own
    w = norm(v @ net.write) + net.role; return F.embedding(torch.cat((r1, r2), 1), w.flatten(1)).view(len(r1), 8 * S, W)
exec(open(f"{HERE}/measure.py").read())
if __name__ == "__main__":
    t0 = time.time(); seen = torch.zeros(4, device=dev); last = 0
    print(json.dumps({**INFO, "updates": UP, "Q": Q, "parameters": sum(p.numel() for p in net.parameters()), "few choice": CHOICES[RC], "with": [ACTIONS[a] for a in ra], "few action": ACTIONS[RA], "with ": [CHOICES[c] for c in rc], "rules met": int(met.sum()), "rules known": sorted(f"{CHOICES[c]} + {ACTIONS[a]}" for c, a in RULES[ORDER[:KRULES]].tolist()), "kept back": int(never.sum())}), flush=True)
    for u in range(1, UP + 1):
        loss_of.u = u; opt.zero_grad(); loss, ch, raw, ok = loss_of(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); q = u / UP
        for gr in opt.param_groups: gr["lr"] = LR * min(1, u / 500) * (1 if q < .4 else .02 + .98 * .5 * (1 + math.cos(math.pi * (q - .4) / .6)))
        opt.step(); net.count(raw.detach(), ch, u % 50 == 0 and q < .7); seen += ok.detach()
        if u == UP: torch.save({"net": net.state_dict(), "info": INFO}, f"{HERE}/out/{NAME}_s{SEED}.pt"); print("saved", round(time.time() - t0), flush=True)
        if u == 500 or u % max(1, UP // 5) == 0 or u == UP:
            tr = (100 * seen / (u - last)).round(decimals=1).tolist(); seen.zero_(); last = u; r = measure(full=u == UP); print(json.dumps({**INFO, "u": u, "s": round(time.time() - t0), "loss": round(loss.item(), 3), "GiB": round(torch.cuda.max_memory_reserved() / 2 ** 30, 1), "training, own choice/answer, others choice/answer": tr, **r}), flush=True)
    json.dump({**INFO, "few choice": CHOICES[RC], "few action": ACTIONS[RA], **r}, open(f"{HERE}/out/{NAME}_s{SEED}.json", "w"), indent=1)
