"""One arm, one seed.   python -B train.py --name D_s1 --arm marks --seed 1 [--dream 1] ...   -> out/<name>.pt, out/<name>.json, logs/<name>.txt"""
import argparse, json, math, os, sys, time
import numpy as np, torch, torch.nn.functional as F
import measure
from net import *
from changed import changed_things

p = argparse.ArgumentParser(); a = p.add_argument
a("--name", required=True); a("--arm", default="marks"); a("--seed", type=int, default=1); a("--steps", type=int, default=8000); a("--batch", type=int, default=256)
a("--k", type=int, default=3); a("--loops", type=int, default=3); a("--book", type=int, default=128); a("--d", type=int, default=128); a("--layers", type=int, default=2)
a("--read_layers", type=int, default=4); a("--skip", type=int, default=0); a("--marks", type=int, default=1); a("--noise", type=float, default=1); a("--see", type=int, default=0)
a("--lr", type=float, default=1.5e-3); a("--tau0", type=float, default=2.0); a("--tau1", type=float, default=0.5); a("--price", type=float, default=0.0); a("--few", type=float, default=0.0)
a("--muon", type=float, default=0.0, help="its step size for the matrices of the blocks"); a("--share", type=int, default=0, help="loops of the executor's layers that read, 0: own reader"); a("--guess", type=float, default=0.0, help="1: states guessed from the asked pair itself, training only"); a("--kl0", type=float, default=0.05); a("--kl1", type=float, default=0.5); a("--cand_every", type=int, default=1); a("--pairup", type=float, default=0.0, help="weight: two demonstrations of one task are recognised among those of the batch"); a("--free", type=float, default=0.0, help="until this share of the training some programs pass without the codebook, ever fewer"); a("--commit", type=float, default=0.25); a("--dream", type=float, default=0.0); a("--dream_from", type=int, default=1500); a("--rounds", type=int, default=4, help="measurements on the way")
a("--dev", default="cuda"); a("--mem", type=float, default=9.0); a("--told", type=int, default=0); a("--soft", type=int, default=0, help="states are soft until this share (in %) of the training, with falling temperature")
a("--cand", type=int, default=0, help="programs tried per task, the best on the two asked pairs is trained"); a("--cand_until", type=float, default=0.8); a("--tries_from", type=float, default=0.0); a("--apart", type=int, default=0, help="every place has codes of its own"); a("--ink", type=int, default=0, help="marks can lie on coloured cells only"); a("--enough", type=float, default=0.0, help="nats on two pairs under which a tried code does the job; 0: any code may be taken over"); a("--split", type=int, default=0, help="freed codes go to tasks whose code does not do the job"); a("--merge_from", type=float, default=2.0, help="from this share on: no new codes, trying at every update, and the next two in place of --enough and --bits"); a("--enough2", type=float, default=6.0); a("--bits2", type=float, default=4.0); a("--teach", type=float, default=0.1); a("--tries", type=int, default=0, help="codes tried for every place apart, over the guessed states"); a("--bits", type=float, default=1.0, help="price of a code: this times -log of its share at its place"); a("--restart_until", type=float, default=0.8); a("--cand_pairs", type=int, default=2); a("--restart", type=int, default=1); a("--mi", type=float, default=0.0, help="put-together programs: their codes must be readable from what they do; this trains the executor too"); a("--vq", type=int, default=1, help="1: the nearest code and moves as in NEO, 0: Gumbel, 2: no codebook"); a("--spread", type=float, default=0.1, help="weight of the entropy of the codes used in a batch, fades to 0 at half time"); a("--per", type=int, default=0, help="training tasks kept per rule, 0 all")
a("--init", default="", help="go on from a finished run (its weights, codes and shares)"); a("--peak", type=float, default=1.0, help="share of the learning rate at its highest")
a("--limit", type=float, default=1380)
a("--twin", type=int, default=1, help="1: the first pasted thing is a twin of a touched thing"); a("--foreign", type=int, default=0, help="things from other pictures put between the steps, at most so many"); a("--look", type=int, default=0); a("--pin0", type=float, default=0.0, help="weight: the guess says what the fixed rule says, at first"); a("--pin1", type=float, default=0.0, help="the same from 60% on"); a("--touched", type=int, default=0, help="1: the guess may mark only things in or round which the pair shows a change"); a("--cell", type=float, default=0.0)
A = p.parse_args(); T_START = time.time()
if os.path.exists(f"{measure.HERE}/out/{A.name}.done"): print(A.name, "is finished"); sys.exit(0)

dev = A.dev
if dev == "cuda": torch.cuda.set_per_process_memory_fraction(A.mem * 2 ** 30 / torch.cuda.get_device_properties(0).total_memory)
else: torch.set_num_threads(8)
torch.manual_seed(A.seed); torch.set_float32_matmul_precision("high"); torch.backends.cudnn.benchmark = True
D = measure.load(dev); w = np.load(f"{measure.HERE}/data/world.npz")
X, Y = torch.from_numpy(w["train_x"]).to(dev).flatten(2), torch.from_numpy(w["train_y"]).to(dev).flatten(2)
if A.per:
    r = w["train_rule"]; keep = np.concatenate([np.nonzero(r == i)[0][:A.per] for i in np.unique(r)]); keep = torch.from_numpy(keep).to(dev); X, Y = X[keep], Y[keep]
TOLD = None
if A.told:                                                       # a ceiling, not an arm: place 0 = which, 1 = what is done, 2 = private rule, code 0 = skip
    rr = D["R"]["rules"]; pr = [i for i, r in enumerate(rr) if r["which"] < 0]
    TOLD = torch.tensor([[1 + r["which"], 20 + r["do"], 0] if r["which"] >= 0 else [0, 0, 45 + pr.index(i)] for i, r in enumerate(rr)], device=dev); RULE = torch.from_numpy(w["train_rule"]).to(dev)
M = Neo(A.arm, A.k, A.loops, A.book, A.d, 4, A.layers, A.read_layers, skip=bool(A.skip), marks=A.marks, noise=A.noise, see=bool(A.see), vq=A.vq > 0, share=A.share, apart=A.apart, ink=A.ink).to(dev)
M.look, M.cell = bool(A.look), A.cell
if A.init: M.load_state_dict(torch.load(f"{measure.HERE}/out/{A.init}.pt", map_location=dev)["model"])
size = sum(q.numel() for q in M.parameters())
decay = [q for q in M.parameters() if q.ndim >= 2]; rest = [q for q in M.parameters() if q.ndim < 2]
mu = [q for n, q in M.named_parameters() if A.muon and q.ndim == 2 and (n.startswith("reader") or n.startswith("exe"))]; ids = {id(q) for q in mu}
opts = [torch.optim.AdamW([dict(params=[q for q in decay if id(q) not in ids], weight_decay=0.05), dict(params=rest, weight_decay=0.0)], lr=A.lr, betas=(0.9, 0.98), fused=dev == 'cuda')]
if mu: opts.append(torch.optim.Muon(mu, lr=A.muon, momentum=0.95, weight_decay=0.05))
for b in list(M.reader) + list(M.exe): b.compile()
if A.foreign:
    q_ = np.load(f"{measure.HERE}/data/things.npz"); LAB, CNT = torch.from_numpy(q_["lab"]).to(dev).flatten(0, 1), torch.from_numpy(q_["cnt"]).to(dev).flatten().float(); XF = X.flatten(0, 1)
def touched(lab, x, y):
    """cells of the things in which, or in the cells round which, picture and answer differ"""
    near = torch.nn.functional.max_pool2d((x != y).view(-1, 1, 10, 10).float(), 3, 1, 1).flatten(1) > 0
    hit = torch.zeros(len(x), 101, dtype=torch.long, device=dev).scatter_add_(1, lab.long(), near.long()) > 0; hit[:, 0] = False
    return hit.gather(1, lab.long())
def twin(lab, x, y, tries=10):
    """a changed thing once more, elsewhere on ground that is free in the picture and in the answer: (where, colours)"""
    B = len(x); me = torch.arange(B, device=dev); full = lambda g: (g > 0) & (g < 10); l = lab.long(); hit = touched(lab, x, y)
    has = torch.zeros(B, 101, device=dev).scatter_reduce(1, l, hit.float(), "amax"); has[:, 0] = 0; any_ = has.any(1); pick = (torch.rand_like(has) * has).argmax(1); u = ((l == pick[:, None]) & any_[:, None]).view(B, 10, 10)
    k = torch.arange(10, device=dev); ro, co = u.any(2), u.any(1); far = lambda o: (torch.where(o, k, 99).amin(1), torch.where(o, k, -1).amax(1)); (r0, r1), (c0, c1) = far(ro), far(co)
    dr = (torch.rand(B, tries, device=dev) * (10 - (r1 - r0))[:, None]).long() - r0[:, None]; dc = (torch.rand(B, tries, device=dev) * (10 - (c1 - c0))[:, None]).long() - c0[:, None]
    R = k[None, None, :, None] - dr[..., None, None]; Q = k[None, None, None, :] - dc[..., None, None]; inside = (R >= 0) & (R < 10) & (Q >= 0) & (Q < 10); at = (R.clamp(0, 9) * 10 + Q.clamp(0, 9)).expand(B, tries, 10, 10).reshape(B, -1)
    v = u.reshape(B, 100).gather(1, at).view(B, tries, 100) & inside.expand(B, tries, 10, 10).reshape(B, tries, 100); c = x.long().gather(1, at).view(B, tries, 100)
    near = torch.nn.functional.max_pool2d(v.view(B * tries, 1, 10, 10).float(), 3, 1, 1).view(B, tries, 100) > 0
    bad = (near & (full(x) | full(y))[:, None]).any(-1) | (v & ((x == 10) | (y == 10))[:, None]).any(-1) | ~v.any(-1); j = (~bad).float().argmax(1); w = v[me, j] & (~bad).any(1)[:, None]
    return w, torch.where(w, c[me, j], 0)
def foreign(x, y, many, tries=10, first=None):
    """things of other tasks' pictures that fit on ground that is free in the picture and in the answer: (where, colours), nowhere where none was found"""
    B = len(x); U = torch.zeros(B, 100, dtype=torch.bool, device=dev); C = torch.zeros(B, 100, dtype=torch.long, device=dev); full = lambda g: (g > 0) & (g < 10)
    if first is not None: U, C = first; many = many - 1
    for r in range(many):
        i = torch.randint(len(LAB), (B, tries), device=dev); l = (torch.rand(B, tries, device=dev) * CNT[i]).long() + 1; u = LAB[i] == l[..., None]
        near = torch.nn.functional.max_pool2d(u.view(B * tries, 1, 10, 10).float(), 3, 1, 1).view(B, tries, 100) > 0
        bad = (near & (full(x) | full(y) | U)[:, None]).any(-1) | (u & ((x == 10) | (y == 10))[:, None]).any(-1) | (CNT[i] == 0)
        j = (~bad).float().argmax(1); ok = (~bad).any(1); me = torch.arange(B, device=dev); w = u[me, j] & ok[:, None]
        U = U | w; C = torch.where(w, XF[i[me, j]].long(), C)
    return U, C
log = open(f"{measure.HERE}/logs/{A.name}.txt", "a")
def say(*t): s = " ".join(map(str, t)); print(f"[{A.name}]", s, flush=True); log.write(s + "\n"); log.flush()
say(json.dumps(vars(A)), f"parameters {size}, tasks {len(X)}")
t0 = time.time(); hist = []; run = torch.zeros(4, device=dev); gain = torch.zeros(()); tl = 0.0; left = None
STATE = f"{measure.HERE}/out/{A.name}_state.pt"; begin = 0; used = 0.0
if os.path.exists(STATE):
    q = torch.load(STATE, map_location=dev, weights_only=False); M.load_state_dict(q["model"]); [o.load_state_dict(z) for o, z in zip(opts, q["opts"])]; begin, hist, run, used = q["next"], q["hist"], q["run"], q["used"]
    torch.set_rng_state(q["rng"].cpu()); torch.cuda.set_rng_state(q["cuda"].cpu()) if dev == "cuda" else None; t0 = time.time() - used; say(f"goes on from step {begin}")
for i in range(begin, A.steps):
    if i > begin and time.time() - T_START > A.limit:
        torch.save(dict(model=M.state_dict(), opts=[o.state_dict() for o in opts], next=i, hist=hist, run=run, used=time.time() - t0, rng=torch.get_rng_state(), cuda=torch.cuda.get_rng_state() if dev == "cuda" else None), STATE); say(f"stopped for others at step {i}"); sys.exit(0)
    u = i / A.steps; fall = min(1, (i + 1) / 300) * A.peak * (0.5 + 0.5 * math.cos(math.pi * u)) + 0.01
    for o, l0 in zip(opts, (A.lr, A.muon)):
        for g in o.param_groups: g["lr"] = l0 * fall
    tau = A.tau0 * (A.tau1 / A.tau0) ** min(1, u / 0.7)
    t = torch.randint(len(X), (A.batch,), device=dev); perm = torch.rand(A.batch, 5, device=dev).argsort(1); x = X[t[:, None], perm].long(); y = Y[t[:, None], perm].long()
    with torch.autocast(dev, torch.bfloat16):
        e = None
        if A.vq:
            l, h, e, vl, v = M.nearest(x[:, :3], y[:, :3]); seen = M.seen.float(); z = F.one_hot(h, A.book).float(); l = 10 * l
            if A.vq == 2: e = v
            elif A.free and u < A.free: loose = torch.rand(A.batch, 1, 1, device=dev) > u / A.free; e = torch.where(loose, v, e)
        else: l = M.logits(x[:, :3], y[:, :3]); z = gumbel(l, tau)
        if A.told: z = F.one_hot(TOLD[RULE[t]], A.book).float()
        ask, want = x[:, 3:].flatten(0, 1), y[:, 3:].flatten(0, 1); M.soft = bool(A.soft) and 100 * u < A.soft
        if A.cand and u < A.cand_until and i % A.cand_every == 0:
            # try programs: what was read, draws from what was read, and these with one place filled at random or from another task of the batch; the best on the asked pairs is trained
            with torch.no_grad():
                C = A.cand; hh = l.argmax(-1); tr = gumbel(l[None].expand(C, -1, -1, -1), max(1 - u, 0.3)).argmax(-1); tr[0] = hh; me = torch.arange(A.batch, device=dev)
                for c in range(C // 2, C):
                    j = torch.randint(A.k, (A.batch,), device=dev); other = hh[torch.randint(A.batch, (A.batch,), device=dev), j]
                    if c % 2: other = torch.randint(A.book, (A.batch,), device=dev)
                    tr[c] = hh; tr[c, me, j] = other
                n = A.cand_pairs; aa, ww = x[:, 5 - n:].flatten(0, 1), y[:, 5 - n:].flatten(0, 1)
                zz = F.one_hot(tr, A.book).float()[:, :, None].expand(-1, -1, n, -1, -1).flatten(0, 2)
                oo = M.run(zz, aa[None].expand(C, -1, -1).flatten(0, 1)); ll = F.cross_entropy(oo.flatten(0, 1), ww[None].expand(C, -1, -1).flatten(), reduction="none").view(C, A.batch, -1).mean(-1)
                ll[0] -= 1e-4; win = ll.argmin(0); h = tr[win, me]; gain = (win != 0).float().mean()
            z = F.one_hot(h, A.book).float(); e, vl = M.settle(v, h)
        late = u >= A.merge_from; my = LAB[(t[:, None] * 5 + perm)[:, 3:].flatten()] if A.foreign else None; paste = foreign(ask, want, A.foreign, first=twin(my, ask, want) if A.twin else None) if A.foreign else None; may = (changed_things(ask, want) if A.touched == 2 else touched(my, ask, want)) if A.touched else None
        if A.tries and A.tries_from <= u < A.cand_until and (late or i % A.cand_every == 0):
            with torch.no_grad():
                C = A.tries; tr = hh = h; tr = torch.stack([torch.stack([h[torch.randint(A.batch, (A.batch,), device=dev), j] for j in range(A.k)], 1) for _ in range(C - 1)] + [gumbel(l, 1.0).argmax(-1)])
                h, gn_, left = (M.try_codes if A.guess else M.try_programs)(h, x[:, 3:], y[:, 3:], tr, -(A.bits2 if late else A.bits * (1.0 if A.init else min(1.0, (u - A.tries_from) / 0.2 + 1e-3))) * torch.log(M.use_at + 1e-4), A.enough2 if late else A.enough, **(dict(paste=paste, may=may) if A.guess else {})); gain = gn_.mean()
            z = F.one_hot(h, A.book).float(); e, vl = M.settle(v, h); tl = F.cross_entropy(l.flatten(0, 1), h.flatten())
        else: tl = 0.0; left = None
        z2 = z[:, None].expand(-1, 2, -1, -1).flatten(0, 1)
        if A.guess:
            og, o, kl = M.run_guessed(z2, ask, want, e[:, None].expand(-1, 2, -1, -1).flatten(0, 1), pull=A.kl0 + (A.kl1 - A.kl0) * min(1, u / 0.6), paste=paste, may=may, pin=A.pin0 + (A.pin1 - A.pin0) * min(1, u / 0.6)); beta = 1.0
        else: o = M.run(z2, ask, train=True, e=None if e is None else e[:, None].expand(-1, 2, -1, -1).flatten(0, 1), tau=(2.0 * 0.15 ** (100 * u / A.soft) if M.soft else 1.0))
        loss = F.cross_entropy(o.flatten(0, 1), want.flatten()); total = loss + A.teach * tl
        if A.guess: goal = want if paste is None else torch.where(paste[0], paste[1], want); gl = F.cross_entropy(og.flatten(0, 1), goal.flatten()); total = total + gl + beta * kl
        if A.vq == 1: total = total + A.commit * vl
        if A.pairup:
            f = F.normalize(seen.view(A.batch, 3, -1), dim=-1); sim = 8.0 * f[:, 0] @ f[:, 1].T; me = torch.arange(A.batch, device=dev)
            pl = 0.5 * (F.cross_entropy(sim, me) + F.cross_entropy(sim.T, me)); total = total + A.pairup * pl
        q = F.softmax(l, -1)
        if A.told: total = total + 0.1 * F.cross_entropy(l.flatten(0, 1).float(), TOLD[RULE[t]].flatten())
        if A.spread and not A.vq and u < 0.5: m = q.float().mean(0); total = total + A.spread * (1 - 2 * u) * (m * torch.log(m + 1e-9)).sum(-1).mean()
        if A.price: total = total + A.price * (1 - q[..., 0]).mean()
        if A.few: total = total + A.few * (1 - torch.exp(torch.log1p(-q.clamp(max=1 - 1e-6)).sum((0, 1)))).sum() / A.book      # expected number of different codes in the batch
        if A.vq == 2 and i == 0: say('no codebook: the marks of moved parts mean nothing here')
        dl = torch.zeros((), device=dev)
        if A.dream and i >= A.dream_from:
            # programs put together from the codes of different tasks, carried out on known grids; the reader has to read them back
            hd = z.argmax(-1); n = A.batch // 2; mix = torch.stack([hd[torch.randint(A.batch, (n,), device=dev), j] for j in range(A.k)], 1); dx = x[:n, :3]
            with torch.no_grad(): dy = M.run(F.one_hot(mix, A.book).float()[:, None].expand(-1, 3, -1, -1).flatten(0, 1), dx.flatten(0, 1)).argmax(-1).view(n, 3, 100)
            good = ((dy != dx).any(-1).sum(1) >= 2)
            dl = (F.cross_entropy(M.logits(dx, dy).flatten(0, 1), mix.flatten(), reduction="none").view(n, A.k).mean(1) * good).sum() / good.sum().clamp(min=1)
            total = total + A.dream * dl
    [o_.zero_grad(set_to_none=True) for o_ in opts]; total.backward(); gn = torch.nn.utils.clip_grad_norm_(M.parameters(), 1.0); [o_.step() for o_ in opts]
    if A.vq: moved = M.after(h, v.detach(), move=u < min(A.restart_until, A.merge_from) and (left is not None or not A.split or u < A.tries_from), cost=left if A.split else None)
    with torch.no_grad(): run += torch.stack((loss.detach(), (o.argmax(-1) == want).all(-1).float().mean(), dl.detach(), gn))
    if os.environ.get('SPEED') and i in (4, 14, 24):
        print('at', i + 1, round(time.time() - t0, 2), flush=True)
        if i == 24: sys.exit(0)
    if (i + 1) % 250 == 0:
        r = (run / 250).tolist(); run.zero_()
        say(f"step {i + 1} {time.time() - t0:.0f}s loss {r[0]:.4f} right {100 * r[1]:.1f} dream {r[2]:.2f} grad {r[3]:.2f} codes {[int(l[:, j].argmax(-1).unique().numel()) for j in range(A.k)]} sure {q.amax(-1).mean().item():.2f}" + (f" vq {vl.item():.3f} moved {moved}" if A.vq else "") + (f" pairup {pl.item():.2f}" if A.pairup else "") + (f" better {gain.item():.2f}" if A.cand or A.tries else "") + (f" guessed {gl.item():.4f} right {100 * (og.argmax(-1) == goal).all(-1).float().mean().item():.0f} price {kl.item():.4f}" if A.guess else "") + (f" pasted {paste[0].any(-1).float().mean().item():.2f}" if A.foreign else "") + (f" skips {(l.argmax(-1) == 0).float().mean(0).tolist()}" if A.skip else ""))
    if (i + 1) % (A.steps // A.rounds) == 0:
        r = measure.short(M, D); r["step"] = i + 1; r["seconds"] = time.time() - t0; hist.append(r); say("   MARKS", measure.line(r))
        json.dump(dict(args=vars(A), size=size, history=hist), open(f"{measure.HERE}/out/{A.name}.json", "w"))
        torch.save(dict(args=vars(A), model={k.replace("_orig_mod.", ""): v for k, v in M.state_dict().items()}), f"{measure.HERE}/out/{A.name}.pt")
say(f"done {time.time() - t0:.0f}s, " + (f"peak {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GiB" if dev == "cuda" else ""))
open(f"{measure.HERE}/out/{A.name}.done", "w").write("1")
if os.path.exists(STATE): os.remove(STATE)
