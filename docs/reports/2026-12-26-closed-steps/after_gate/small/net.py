"""The arms. One reader, one codebook, one looped executor; they differ in how the executor meets the codes.

  once   A  all k codes, each through a matrix of its own place, added up and read in every iteration                    (NEO as it is)
  loop   B  group of iterations t reads code t, the hidden state goes on                                                  (NEO's first form)
  grid   C  after every step the state becomes a finished grid (hard, sampled in training, straight-through), the next step starts from it alone
  marks  D  as C, and beside the grid one hard yes/no layer over the cells
"""
import torch, torch.nn as nn, torch.nn.functional as F

N, V = 10, 11


class RMS(nn.Module):
    def __init__(s, d): super().__init__(); s.g = nn.Parameter(torch.ones(d))
    def forward(s, x): return x * (x.float().square().mean(-1, keepdim=True) + 1e-6).rsqrt().to(x.dtype) * s.g


def rope(d):
    """axial: half of a head's pairs turn with the row, half with the column"""
    f = 1.0 / (30.0 ** (torch.arange(0, d // 4).float() / (d // 4)))
    r = torch.arange(N).repeat_interleave(N)[:, None] * f; c = torch.arange(N).repeat(N)[:, None] * f
    a = torch.cat((r, c), -1)
    return a.cos(), a.sin()


def turned(x, cos, sin):
    a, b = x.chunk(2, -1)
    return torch.cat((a * cos - b * sin, a * sin + b * cos), -1)


class Block(nn.Module):
    def __init__(s, d, heads, mult=2):
        super().__init__(); s.h = heads
        s.n1, s.n2 = RMS(d), RMS(d)
        s.q, s.o = nn.Linear(d, 3 * d, bias=False), nn.Linear(d, d, bias=False)
        s.up, s.down = nn.Linear(d, 2 * mult * d, bias=False), nn.Linear(mult * d, d, bias=False)
        s.dw = nn.Conv2d(mult * d, mult * d, 3, padding=1, groups=mult * d)
        c, q = rope(d // heads); s.register_buffer("c", c, persistent=False); s.register_buffer("s", q, persistent=False)
        nn.init.zeros_(s.o.weight); nn.init.zeros_(s.down.weight)

    def forward(s, x):
        B, T, D = x.shape
        q, k, v = s.q(s.n1(x)).view(B, T, 3, s.h, D // s.h).permute(2, 0, 3, 1, 4)
        c, n = s.c.to(q.dtype), s.s.to(q.dtype)
        a = F.scaled_dot_product_attention(turned(q, c, n), turned(k, c, n), v)
        x = x + s.o(a.transpose(1, 2).reshape(B, T, D))
        a, b = s.up(s.n2(x)).chunk(2, -1)
        a = s.dw(a.transpose(1, 2).reshape(B, -1, N, N)).flatten(2).transpose(1, 2)
        return x + s.down(F.silu(a) * b)


def gumbel(l, tau, hard=True):
    g = -torch.log(-torch.log(torch.rand_like(l.float()).clamp(1e-9, 1 - 1e-7)))
    p = F.softmax((l.float() + g) / tau, -1)
    return st(p) if hard else p


def st(p):
    h = F.one_hot(p.argmax(-1), p.size(-1)).to(p.dtype)
    return h + p - p.detach()


class Neo(nn.Module):
    def __init__(s, arm="marks", k=3, loops=3, book=128, d=128, heads=4, layers=2, read_layers=4, size=64, skip=False, marks=1, noise=1.0, see=False, vq=False, share=0, apart=0, ink=0):
        super().__init__()
        s.soft = False; s.vq = vq; s.ink = ink; s.register_buffer('off', torch.zeros(k, book));
        if apart:                                            # every place has codes of its own
            s.off.fill_(-9.0)
            for p in range(k): s.off[p, p * (book // k):(p + 1) * (book // k)] = 0
        s.look = False; s.cell = 0.0; s.apart = apart; s.arm, s.k, s.loops, s.book, s.skip, s.noise, s.see = arm, k, loops, book, skip, noise, see
        s.m = marks if arm == "marks" else 0
        s.ein, s.eout = nn.Embedding(V, d), nn.Embedding(V, d)
        s.share = share; s.reader = nn.ModuleList(Block(d, heads) for _ in range(0 if share else read_layers))
        s.ask = nn.Parameter(torch.randn(k, d) * .02); s.rn = RMS(d); s.rk, s.rv = nn.Linear(d, d, bias=False), nn.Linear(d, d, bias=False)
        s.rm = nn.Sequential(RMS(d), nn.Linear(d, 2 * d), nn.SiLU(), nn.Linear(2 * d, size)); s.vn = RMS(size)
        s.register_buffer('centre', torch.zeros(k, size)); s.register_buffer('use', torch.full((book,), 1.0 / book)); s.register_buffer('use_at', torch.full((k, book), 1.0 / book))
        s.codes = nn.Parameter(torch.randn(book, size)); s.scale = nn.Parameter(torch.tensor(0.6))
        s.grid = nn.Linear(V, d, bias=False); s.mark = nn.Linear(max(s.m, 1), d, bias=False); s.first = nn.Linear(V, d, bias=False) if see else None
        s.exe = nn.ModuleList(Block(d, heads) for _ in range(layers))
        s.write = nn.Parameter(torch.randn(k if arm == "once" else 1, size, d) * size ** -.5)
        s.same = nn.Linear(2 * d, 64)
        s.guess = nn.Linear(d, s.k * max(s.m, 1))
        s.on = RMS(d); s.out = nn.Linear(d, V + s.m); nn.init.zeros_(s.out.weight); nn.init.zeros_(s.out.bias); s.copy = nn.Parameter(torch.tensor(3.0))

    # ---- reader
    def vectors(s, x, y):
        """x, y (B, 100) -> (B, k, size): one demonstration read alone"""
        h = s.ein(x) + s.eout(y)
        for b in s.reader: h = b(h)
        for _ in range(s.share):                                  # the executor's own looped layers read, as in NEO
            for b in s.exe: h = b(h)
        h = s.rn(h); s.seen = s.same(torch.cat((h.float().mean(1), h.float().amax(1)), -1)); a = F.softmax(torch.einsum("kd,bnd->bkn", s.ask, s.rk(h)).float() / 1.0, -1).to(h.dtype)
        return s.rm(a @ s.rv(h) + s.ask)

    def logits(s, x, y):
        """x, y (B, shown, 100) -> (B, k, book): demonstrations read alone, their vectors averaged, then compared with the codebook"""
        B, D = x.shape[:2]
        v = s.vectors(x.flatten(0, 1), y.flatten(0, 1)).view(B, D, s.k, -1).float().mean(1)
        if s.vq: return 10 * (F.normalize(v - s.centre, dim=-1) @ F.normalize(s.codes, dim=-1).T + s.off)
        return s.scale * (s.vn(v) @ F.normalize(s.codes, dim=-1).T)

    def guessed(s, x, y):
        """training only: from a whole pair, cell by cell, what could be marked after step t (B, k, 100, m)"""
        h = s.ein(x) + s.eout(y)
        for b in s.reader: h = b(h)
        for _ in range(s.share):
            for b in s.exe: h = b(h)
        return s.guess(s.rn(h)).float().view(len(x), 100, s.k, -1).transpose(1, 2)

    def run_guessed(s, z, x, y, e, tau=1.0, pull=0.2, paste=None, may=None, pin=0.0):
        """The asked pair itself says what the state could have been (it knows the answer); the step before has to foretell that from the picture and its code.
        Returns the answer reached over the guessed states, the answer reached over the model's own states, and the price of the guess (KL, a cell)."""
        g0 = F.one_hot(x, V).float(); e = e * s.codes.size(1) ** .5 if s.vq else e; q = s.guessed(x, y)
        if may is not None: q = torch.where(may[:, None, :, None], q + 2.0, q - 4.0)          # it starts from where the pair shows that something happens
        def bern(u):
            r = torch.rand_like(u).clamp(1e-6, 1 - 1e-6); v = (u + torch.log(r) - torch.log1p(-r)) / tau; p = torch.sigmoid(v); return (v > 0).float() + p - p.detach()
        def step(g, m, t):
            o = s.out(s.on(s.think(s.grid(g) + s.mark(m), e[:, t] @ s.write[0], s.loops))).float(); return (50.0 * g if s.look and t < s.k - 1 else o[..., :V] + s.copy * g), o[..., V:]
        zero = x.new_zeros(*x.shape, s.m).float(); ga = gb = g0; ma = mb = zero; kl = 0
        if pin: kl = pin * (F.binary_cross_entropy_with_logits(q[:, 0, :, 0], may.float(), reduction="none") * ((x > 0) & (x < 10)).float()).mean()
        for t in range(s.k):
            if t == 0: la, ua = step(g0, zero, 0); lb, ub = la, ua
            else:
                la, ua = step(ga, ma, t); lb, ub = step(gb, mb, t)
            if t < s.k - 1:
                p, qq = ua, q[:, t]
                if s.ink: ga, gb = gumbel(la, tau), gumbel(lb, tau); p, qq, ub = p + s.bare(ga), qq + s.bare(ga), ub + s.bare(gb)
                far = lambda a, b: (torch.sigmoid(a) * (F.logsigmoid(a) - F.logsigmoid(b)) + torch.sigmoid(-a) * (F.logsigmoid(-a) - F.logsigmoid(-b))).sum(-1).mean()
                kl = kl + far(qq.detach(), p) + pull * far(qq, p.detach())          # the step learns to foretell the guess; the guess is drawn towards the step by `pull`
                ma, mb = bern(qq), bern(ub)
                if not s.ink: ga, gb = gumbel(la, tau), gumbel(lb, tau)
                if s.cell: kl = kl + s.cell * torch.sigmoid(qq).sum(-1).mean()                 # a marked cell costs something
                if paste is not None and t == 0:                                              # foreign things, unmarked
                    u, col = paste; ga = torch.where(u[..., None], F.one_hot(col, V).float(), ga); ma = ma * (~u)[..., None].float()
        return la, lb, kl

    @torch.no_grad()
    def try_codes(s, h, x, y, tries, price, enough=0.0, paste=None, may=None):
        """Every place of a task's program is tried apart, because the states between the steps are guessed from the pair.
        h (B, k) the program that was read, x, y (B, n, 100) pairs of the task, tries (C, B, k) other codes, price (k, book) nats of a code.
        A code pays for: what its step foretells wrongly of the guessed marks, what the rest of the program then gets wrong, and its own price. -> the best program, share changed"""
        B, n = x.shape[:2]; X, Y = x.flatten(0, 1), y.flatten(0, 1); q = s.guessed(X, Y); q = q if may is None else torch.where(may[:, None, :, None], q + 2.0, q - 4.0); g0 = F.one_hot(X, V).float(); book = F.normalize(s.codes.float(), dim=-1) * s.codes.size(1) ** .5
        def step(g, m, c, t):
            o = s.out(s.on(s.think(s.grid(g) + s.mark(m), book[c].repeat_interleave(n, 0) @ s.write[0], s.loops))).float(); return (50.0 * g if s.look and t < s.k - 1 else o[..., :V] + s.copy * g), o[..., V:]
        hard = lambda l: F.one_hot(l.argmax(-1), V).float()
        if paste is not None: u0, col = paste; U = F.one_hot(col, V).float(); Y = torch.where(u0, col, Y); put = lambda g, w: torch.where(w(u0)[..., None], w(U), g); off = (~u0)[..., None].float()
        else: put = lambda g, w: g; off = 1.0
        new = h.clone(); left = torch.zeros(B, s.k, device=x.device); g, m = g0, torch.zeros_like(q[:, 0]); C = len(tries); up = lambda a: a[None].expand(C + 1, *a.shape).flatten(0, 1)
        for t in range(s.k):
            c = torch.cat((h[None, :, t], tries[:, :, t])).flatten(); l, u = step(up(g), up(m), c, t); cost = 0
            if t < s.k - 1:
                Q = up(q[:, t])
                if s.ink: b = s.bare(hard(l)); Q, u = Q + b, u + b
                cost = (torch.sigmoid(Q) * (F.logsigmoid(Q) - F.logsigmoid(u)) + torch.sigmoid(-Q) * (F.logsigmoid(-Q) - F.logsigmoid(-u))).sum((1, 2)); g2 = put(hard(l), up); last = l
                for r in range(t + 1, s.k): last, _ = step(g2, (Q > 0).float() * (up(off) if paste is not None else 1.0) if r == t + 1 else up((q[:, r - 1] > 0).float()), up(h[:, r]), r); g2 = hard(last)
            else: last = l
            cost = cost + F.cross_entropy(last.transpose(1, 2), up(Y), reduction="none").sum(-1)
            cost = cost.view(C + 1, B, n).sum(-1); fails = cost > enough                                   # `enough`: another code is taken over only where it does the job
            bare_cost = cost; cost = cost + price[t][c].view(C + 1, B)
            if enough: fails[0] = False; cost = cost + 1e6 * fails
            win = cost.argmin(0)
            left[:, t] = (bare_cost[win, torch.arange(B, device=x.device)] - enough).clamp(min=0)
            new[:, t] = c.view(C + 1, B)[win, torch.arange(B, device=x.device)]
            if t < s.k - 1:
                k = (win * B + torch.arange(B, device=x.device)); l = l.view((C + 1) * B, n, *l.shape[1:])[k].flatten(0, 1); g = hard(l); m = ((q[:, t] + s.bare(g) if s.ink else q[:, t]) > 0).float() * off; g = put(g, lambda a: a)
        return new, (new != h).float().mean(0), left

    @torch.no_grad()
    def try_programs(s, h, x, y, tries, price, enough=0.0):
        """the same for arms without a state between the steps: only the answer of the whole program can be judged. One place is changed at a time."""
        B, n = x.shape[:2]; X, Y = x.flatten(0, 1), y.flatten(0, 1); me = torch.arange(B, device=x.device); P = [h]
        for t in range(s.k):
            for q in tries: p = h.clone(); p[:, t] = q[:, t]; P.append(p)
        P = torch.stack(P); C = len(P); z = F.one_hot(P, s.book).float()[:, :, None].expand(-1, -1, n, -1, -1).flatten(0, 2)
        cost = F.cross_entropy(s.run(z, X[None].expand(C, -1, -1).flatten(0, 1)).transpose(1, 2), Y[None].expand(C, -1, -1).flatten(0, 1), reduction="none").view(C, B, -1).sum(-1)
        fails = cost > enough; fails[0] = False; full = cost + sum(price[t][P[:, :, t]] for t in range(s.k)) + 1e6 * fails; win = full.argmin(0); new = P[win, me]
        return new, (new != h).float().mean(0), (cost[win, me] - enough).clamp(min=0)[:, None].expand(-1, s.k)

    # ---- executor
    def bare(s, g):
        """-30 on every cell without a colour (background, outside), 0 elsewhere: with `ink` marks can lie on coloured cells only"""
        return -30.0 * (g[..., :1] + g[..., 10:]).detach()

    def think(s, h, c, loops):
        for _ in range(loops):
            h = h + c[:, None]
            for b in s.exe: h = b(h)
        return h

    # NEO's own choice: the nearest code at length 1, straight-through, codes hardly used are moved onto vectors of the batch
    def nearest(s, x, y):
        B, D = x.shape[:2]
        with torch.autocast(x.device.type, enabled=False):
            v = F.normalize(s.vectors_ac(x, y).view(B, D, s.k, -1).mean(1) - s.centre, dim=-1); c = F.normalize(s.codes.float(), dim=-1)
            l = v @ c.T + s.off; h = l.argmax(-1); n = c[h]
            loss = (n - v.detach()).square().sum(-1).mean() + 0.25 * (n.detach() - v).square().sum(-1).mean()
            return l, h, v + (n - v).detach(), loss, v

    def settle(s, v, h):
        """as nearest, for codes h that were chosen in another way (by trying them)"""
        n = F.normalize(s.codes.float(), dim=-1)[h]
        return v + (n - v).detach(), (n - v.detach()).square().sum(-1).mean() + 0.25 * (n.detach() - v).square().sum(-1).mean()

    def vectors_ac(s, x, y):
        with torch.autocast(x.device.type, torch.bfloat16): return s.vectors(x.flatten(0, 1), y.flatten(0, 1)).float()

    @torch.no_grad()
    def after(s, h, v, move=True, fade=0.97, below=0.1, cost=None):
        """v (B, k, size) the vectors of the batch at length 1; keeps the shares, moves unused codes"""
        s.use.mul_(fade).add_(torch.bincount(h.flatten(), minlength=s.book).float() / h.numel(), alpha=1 - fade)
        s.use_at.mul_(fade).add_(F.one_hot(h, s.book).float().mean(0), alpha=1 - fade)
        if not move: return 0
        if s.apart:                                          # as below, place by place
            n = 0; S = s.book // s.k
            for p in range(s.k):
                own = torch.arange(p * S, (p + 1) * S, device=v.device); dead = own[s.use_at[p, own] < below / S]
                if dead.numel():
                    f = v[:, p]; far = (1 - (f @ F.normalize(s.codes[own].float(), dim=-1).T).amax(1)).clamp(min=1e-6)
                    if cost is not None: far = far * (cost[:, p] + 1e-3)          # rather onto a task whose code does not do the job
                    pick = torch.multinomial(far, min(dead.numel(), len(f), 8)); dead = dead[:len(pick)]; s.codes.data[dead] = f[pick].to(s.codes.dtype); s.use_at[p, dead] = 1.0 / S; n += len(pick)
            return n
        dead = (s.use < below / s.book).nonzero().flatten()
        if dead.numel():
            f = v.reshape(-1, v.size(-1)); far = (1 - (f @ F.normalize(s.codes.float(), dim=-1).T).amax(1)).clamp(min=1e-6)
            pick = torch.multinomial(far, min(dead.numel(), f.size(0))); dead = dead[:len(pick)]
            s.codes.data[dead] = f[pick].to(s.codes.dtype); s.use[dead] = 1.0 / s.book
        return dead.numel()

    def run(s, z, x, train=False, tau=1.0, start=None, upto=None, states=None, first=0, e=None):
        """z (B, k, book) one-hot, x (B, 100) -> logits (B, 100, V). start: (grid one-hot, marks) in place of the picture."""
        g0 = F.one_hot(x, V).float(); 
        if e is None: e = z.float() @ (F.normalize(s.codes.float(), dim=-1) if s.vq else s.codes)
        e = e * s.codes.size(1) ** .5 if s.vq else e
        if s.arm in ("once", "loop"):
            h = s.grid(g0)
            if s.arm == "once": h = s.think(h, torch.einsum("bks,ksd->bd", e, s.write), s.k * s.loops)
            else:
                for t in range(s.k): h = s.think(h, e[:, t] @ s.write[0], s.loops)
            return s.out(s.on(h)).float() + s.copy * g0
        g, m = (g0, x.new_zeros(*x.shape, max(s.m, 1)).float()) if start is None else start
        L = 4.0 * g
        for t in range(first, s.k if upto is None else upto):
            c = e[:, t] @ s.write[0]
            h = s.grid(g) + s.mark(m) if s.m else s.grid(g)
            if s.see: h = h + s.first(g0)
            o = s.out(s.on(s.think(h, c, s.loops))).float()
            new = 50.0 * g if s.look and t < s.k - 1 else o[..., :V] + s.copy * g
            if s.skip: q = z[:, t, 0][:, None, None].float(); L = q * L + (1 - q) * new
            else: L = new
            if t < s.k - 1 or states is not None:
                soft = train and s.soft
                g2 = gumbel(L, tau, not soft) if train and s.noise else st(F.softmax(L / tau, -1))
                if s.m:
                    u = o[..., V:]
                    if s.ink: u = u + s.bare(g2)
                    if train and s.noise: r = torch.rand_like(u).clamp(1e-6, 1 - 1e-6); u = (u + torch.log(r) - torch.log1p(-r)) / tau
                    p = torch.sigmoid(u); m2 = p if soft else (u > 0).float() + p - p.detach()
                    m = q * m + (1 - q) * m2 if s.skip else m2
                g = q * g + (1 - q) * g2 if s.skip else g2
                if states is not None: states.append((g.argmax(-1), m.detach() > .5))
        return L

    # ---- for the measurements: whole numbers in, whole numbers out
    @torch.no_grad()
    def read(s, x, y):
        with torch.autocast(x.device.type, torch.bfloat16): return s.logits(x.long(), y.long()).argmax(-1)

    @torch.no_grad()
    def carry(s, codes, x, **kw):
        with torch.autocast(x.device.type, torch.bfloat16): return s.run(F.one_hot(codes, s.book).float(), x.long(), **kw).argmax(-1)
