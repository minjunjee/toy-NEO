"""gate2.py <colour | few | old> <minutes of this turn> <updates in all>   The second gate: arm half of ../../final/arc/gate.py, and one colour or none beside each of the two codes.
colour  "which" and "do" each name one of the ten colours or none, read from the same mean end state as their code, in the manner of the finished colour run (neo_program.py, `asked_and_keys` and `pick`: what all tasks have in common is taken off,
        the mean of the ten colours is taken off, the nearest is taken, the gradient is that of the softmax). No price. In training the demonstrations are shown in another colour naming than the question; the named colour goes through the table, the code does not.
few     the same with 64 first codes in place of 256.        old  no training: the first gate's network (../gate_half.pt) with the colour part off, in the same exam.
Everything else is gate.py's own text: it is read and carried out here, and what changes is put in below by `swap`, which stops if the old line is not there exactly once. The old files are not touched.
gate2_<arm>.pt holds network, optimizer and count; after the last update the exam of gate.py and the new numbers go to gate2_<arm>.json."""
import sys, os; ARM2, TURN2, ALL2 = sys.argv[1], float(sys.argv[2]), int(sys.argv[3]); assert ARM2 in ("colour", "few", "old"); OWN = os.path.dirname(os.path.abspath(__file__)); F_ = os.path.abspath(OWN + "/../../final/arc"); __file__ = F_ + "/gate.py"
import random, numpy as np, torch, torch.nn as nn
MIX = float(os.environ.get("MIX", .1))      # how large a named colour is at the start, against the code's part (rms 1): a tenth, as asked; 1 is the form of the finished colour run
TAKE = os.environ.get("TAKE", "cost"); assert TAKE in ("cost", "right")      # the tries: another task's code is taken if it costs under 4 nats in all, as in the first gate, or (right) also if with it every cell comes out right, and among the codes with which every cell comes out right, the task's own included, the most used one is taken (the price alone decides). 4 nats is a number of the small world: here the own code costs over 20
FIRST = int(os.environ.get("FIRST", 0))      # in the first so many updates half of every batch are tasks whose marked things have one colour that nothing else has (981 of the 8,618)
TELL = float(os.environ.get("TELL", 0))      # weight of the cross-entropy that tells "which" the colour, only in the tasks whose marked things have one colour that nothing else has
NOW, TAKEN = torch.zeros(1, dtype=torch.long).share_memory_(), []      # the count of updates, for the loaders; the shares of tasks that took another code
def one_colour(g):
    yes, no = set(), set()
    for x, _, w in g: b = np.bincount(x.ravel(), minlength=10).argmax(); yes |= set(x[w].tolist()); no |= set(x[(x != b) & ~w].tolist())
    return len(yes) == 1 and not yes & no
def picked(r):
    """the tasks of a training batch"""
    if NOW[0] >= FIRST: return r.sample(D["train"], TASKS)
    return r.sample(EASY, TASKS // 2) + r.sample(D["train"], TASKS - TASKS // 2)
def naming(g, k, ask, col, r):
    """The table of a training question: what the question calls c the demonstrations call table[c]; 10, none, stays. A colour that only the asked answers show keeps its name, as in carried_programs.py: no demonstration can tell it.
    -> table, and for a grid as it is stored: the colours that `col` then turns into the demonstrations' naming. It has its own random numbers, so the questions stay those of the first gate."""
    seen = set(np.concatenate([a.ravel() for p in g[:k] for a in p[:2]] + [p[0].ravel() for p in g[k:k + ask]]).tolist()); hid = {int(col[c]) for p in g[k:k + ask] for c in set(p[1].ravel().tolist()) - seen}
    q = random.Random(hash(r.getstate()[1])); free = [c for c in range(10) if c not in hid]; table = torch.arange(11); table[free] = torch.tensor(q.sample(free, len(free))); back = torch.argsort(col[:10]); return table, back[table[col[:10]]].numpy()
def new_parts():
    """changes trial.py's text, after half.py has changed it"""
    swap("dem = [dict(input=L(x), output=L(y)) for x, y, _ in g[:k]];", "tab, to = naming(g, k, ask, col, r) if train else (torch.arange(11), np.arange(10)); tables.append(tab); dem = [dict(input=L(to[x]), output=L(to[y])) for x, y, _ in g[:k]];")
    swap("[dict(input=L(x), output=L(np.where(w, x, np.bincount(x.ravel(), minlength=10).argmax()))) for x, _, w in g[:k]]", "[dict(input=L(to[x]), output=L(to[np.where(w, x, np.bincount(x.ravel(), minlength=10).argmax())])) for x, _, w in g[:k]]")
    swap("U, halves = [], [], [], [], [], [], [], [], []", "U, halves, tables = [], [], [], [], [], [], [], [], [], []"); swap("out = dict(half=pack(halves),", "out = dict(table=torch.stack(tables), one=torch.tensor([one_colour(g) for g in tasks]), half=pack(halves),")
    swap("v = both(h0, ends[~asked], seq[~asked], len(b[\"asks\"]))", "v = both(h0, ends[~asked], seq[~asked], len(b[\"asks\"]), b[\"table\"])"); swap("s = Steps(m).to(DEV)", "s = Coloured(m).to(DEV)")
    swap("+ .25 * code, v, h,", "+ .25 * code + (TELL * told(b) if TELL else 0), v, h,")
    swap('batch(r.sample(D["train"], TASKS), r, True, ARM == "paste", ask=ASK)', 'batch(picked(r), r, True, True, ask=ASK)')      # ARM has another name here, and things are pasted in every arm
    swap("cost = per_task(far(g, s.mark(step(b, e, 0))[:, 0].float()) if k == 0 else F.cross_entropy(paint(step(b, e, 1, q * free, b[\"x2\"]), b[\"x2\"]), b[\"y2\"], reduction=\"none\"), b); cost = cost + price[k][o] + 1e6 * ((cost > 4) & (t > 0))",
         "z = s.mark(step(b, e, 0))[:, 0].float() if k == 0 else paint(step(b, e, 1, q * free, b[\"x2\"]), b[\"x2\"]); cost = per_task(far(g, z) if k == 0 else F.cross_entropy(z, b[\"y2\"], reduction=\"none\"), b); wrong = per_task((z > 0) != (g > 0) if k == 0 else z.argmax(-1) != b[\"y2\"], b) > 0; bad = cost > 4 if TAKE == \"cost\" else (cost > 4) & wrong; cost = (cost if TAKE == \"cost\" else cost * wrong) + price[k][o] + 1e6 * (bad & (t > 0))")
    swap("            h = torch.stack(new, 1)", "            TAKEN.append((torch.stack(new, 1) != h).float().mean(0)); h = torch.stack(new, 1)")
    swap("H.append(h)", "H.append(h % 256)"); swap("F.normalize(s.codes[j], dim=-1)[h[:, j]]", "s.entry(j, h[:, j])"); swap("C[q[give]][k]", "lent(C[q[give]][k], C[q[\"host\"]][k])")
    for w in ("donor", "wrong"): swap(f'C[q["{w}"]][k] == C[q["want"]][k]', f'C[q["{w}"]][k] % 256 == C[q["want"]][k] % 256')
def put(text, *pairs):
    for a, b in pairs: assert text.count(a) == 1, (text.count(a), a); text = text.replace(a, b)
    return text
sys.argv = ["gate.py", "half", "1", "3000"]; head = open(F_ + "/gate.py").read(); head = head[:head.rindex('if __name__ == "__main__":')]
exec(compile(put(head, ('assert src.count("tiny.epoch150.pt") == 1;', 'new_parts(); assert src.count("tiny.epoch150.pt") == 1;'), ("F.normalize(s.codes[k], dim=-1)[h.roll(q, 0)[:, k]]", "s.entry(k, lent(h.roll(q, 0)[:, k], h[:, k]))"), ("v = s.nearest(read(b, False)[0]).tolist()", "v = (s.nearest(read(b, False)[0]) % 256).tolist()")), F_ + "/gate.py", "exec"))
ARM, TURN, ALL, ME = ARM2, TURN2, ALL2, f"{OWN}/gate2_{ARM2}{'_smoke' if SMOKE else os.environ.get('NAME', '')}"; W_, S_, B_ = 384, 32, 256; NONE, SHARP, FADE = 10, 5.0, .97      # the last two as in neo_program.py

ALONE = False        # exam: an exchanged place gives code and colour (False) or the code alone
def lent(a, own): return a % B_ + own // B_ * B_ if ALONE else a

class Coloured(Steps):
    """A place's vector is its code's 32 numbers and then ten, 1 at the colour it names in the QUESTION's naming, all 0 for none. In training a chosen code is its number; in the exam code and colour travel together as number + 256 x colour."""
    def __init__(s, m):
        super().__init__(m); s.books = (64 if ARM == "few" else B_, B_); s.off = ARM == "old"; s.palette = lambda: F.rms_norm(m.token_embedding.weight[:10].float(), (W_,))      # everything above is drawn before what follows: the old parts start as in gate.py
        s.ask, s.key, s.none, s.lean = nn.Parameter(torch.randn(K, W_, S_) * W_ ** -.5), nn.Parameter(torch.randn(W_, S_) * W_ ** -.5), nn.Parameter(torch.randn(1, S_)), nn.Parameter(torch.zeros(K, S_)); s.register_buffer("usual", torch.zeros(K, W_))
        s.mix = nn.Parameter(MIX * torch.eye(W_).repeat(K, 1, 1))                  # a named colour is first MIX times the network's own vector for it
        if ARM == "few": s.use[0] = 0; s.use[0, :64] = 1 / 64
    def names(s, st, table):
        """st (tasks, places, 384) mean end states -> (tasks, places, 10), what each place names, in the question's naming"""
        if s.off: return st.new_zeros(*st.shape[:2], 10)
        if s.training:
            with torch.no_grad(): s.usual.copy_(FADE * s.usual + (1 - FADE) * st.mean(0) if s.usual.any() else st.mean(0))
        c = s.palette(); asked = F.normalize(torch.einsum("bkw,kws->bks", st - s.usual, s.ask) + s.lean, dim=-1); keys = F.normalize(torch.cat(((c - c.mean(0)) @ s.key, s.none)), dim=-1); likely = (SHARP * asked @ keys.T).softmax(-1); s.likely = likely.gather(-1, table[:, None].expand(-1, K, -1))      # in the question's naming, for told()
        return (torch.zeros_like(likely).scatter(-1, likely.argmax(-1, keepdim=True), 1.0) + (likely - likely.detach())).gather(-1, table[:, None].expand(-1, K, -1))[..., :NONE]
    def nearest(s, v):
        c = torch.einsum("bks,kns->bkn", v[..., :S_].detach(), F.normalize(s.codes, dim=-1)); c[:, 0, s.books[0]:] = -2; h = c.argmax(-1); return h if s.training else h + B_ * torch.cat((v[..., S_:], 1 - v[..., S_:].sum(-1, keepdim=True)), -1).argmax(-1)
    def settle(s, v, h):
        v, col = v[..., :S_], v[..., S_:]; n = torch.stack([F.normalize(s.codes[k], dim=-1)[h[:, k] % B_] for k in range(K)], 1)
        return torch.cat((v + (n - v).detach(), col), -1), ((n - v.detach()).square().mean() + .25 * (n.detach() - v).square().mean()) * S_
    def entry(s, k, h): return torch.cat((F.normalize(s.codes[k], dim=-1)[h % B_], F.one_hot(h // B_, 11)[..., :NONE].float()), -1)
    def pinned(s, e, step):
        with torch.autocast(DEV, enabled=False): return F.rms_norm(e[:, step, :S_].float() @ s.write[step] + e[:, step, S_:].float() @ s.palette() @ s.mix[step], (W_,))
    @torch.no_grad()
    def after(s, v, h, move=True):
        for k, n in enumerate(s.books):
            s.use[k].mul_(.97).add_(torch.bincount(h[:, k], minlength=B_).float() / len(h), alpha=.03)
            if not move: continue
            w = v[:, k, :S_]; dead = (s.use[k, :n] < .1 / n).nonzero().flatten(); far = (1 - (w @ F.normalize(s.codes[k, :n], dim=-1).T).amax(1)).clamp(min=1e-6)
            if len(dead): pick = torch.multinomial(far, min(len(dead), len(far), 8)); s.codes.data[k, dead[:len(pick)]] = w[pick]; s.use[k, dead[:len(pick)]] = 1 / n
def told(b):
    """how far "which" is from naming the colour of the marked things (cross-entropy, the question's naming), mean over the tasks of the batch where that colour alone is the choice"""
    c = torch.zeros(len(b["asks"]), dtype=torch.long, device=DEV); c[b["task"][b["seq"][b["marks"]]]] = b["x"][b["marks"]].long(); return -(s.likely[:, 0].gather(1, c[:, None])[:, 0].clamp(min=1e-6).log() * b["one"]).sum() / b["one"].sum().clamp(min=1)
def both(h0, h1, task, B, table):
    """half.py's, and the colours from the same mean states"""
    with torch.autocast(DEV, enabled=False):
        n = torch.bincount(task, minlength=B)[:, None, None]; st = [F.rms_norm(h.float(), (W_,)) for h in (h0, h1)]; raw = torch.stack([torch.einsum("pw,ws->ps", h, s.read[k]) for k, h in enumerate(st)], 1); raw = raw.new_zeros(B, K, S_).index_add_(0, task, raw) / n
        if s.training:
            with torch.no_grad(): s.centre.copy_(raw.mean(0) if not s.seen else .97 * s.centre + .03 * raw.mean(0)); s.seen += 1
        st = torch.stack(st, 1); return torch.cat((F.normalize(raw - s.centre, dim=-1), s.names(st.new_zeros(B, K, W_).index_add_(0, task, st) / n, table)), -1)

# ---------- what is new in the exam
WORD = lambda w: "a colour" if "=" in w else w.split("|", 1)[1] if w[0] in "om" else w  # noqa: E731
def kind_of(f): c = any("=" in w for w in f); return "colour only" if c and all("=" in w for w in f) else "colour and other" if c else "other only"
pc = lambda v: round(100 * float(np.mean(v)), 1) if len(v) else None  # noqa: E731
@torch.no_grad()
def programs(tasks, shown):
    """code and colour of both places for every task, and whether step 1's marks on the asked picture are right"""
    m.eval(); s.eval(); H, ok = [], []; r = random.Random(5)
    for i in range(0, len(tasks), 40):
        b = ready(cuda(batch(tasks[i:i + 40], r, False, False, shown=shown, guess=False)))
        with amp(): v, _ = read(b, False); h = s.nearest(v); ok += (summed((s.mark(step(b, s.settle(v, h)[0], 0))[:, 0].float() > 0) != b["marks"], b) == 0).tolist(); H += h.tolist()
    m.train(); s.train(); return np.array(H), np.array(ok)
def coloured():
    """the held tasks by what can name their choice; is the named colour the right one?"""
    h, ok = programs(HELD, 3); fit = G["fit"][:len(HELD)]; kind = np.array([kind_of(f) for f in fit]); right = np.array([int(([w for w in f if "=" in w] or ["=-1"])[0].split("=")[-1]) for f in fit]); c = h // B_; out = {}
    for q in ("colour only", "colour and other", "other only"): z = kind == q; out[q] = {"tasks": int(z.sum()), "marks right": pc(ok[z]), "names no colour": pc(c[z, 0] == NONE), **({} if q == "other only" else {"names the right colour": pc(c[z, 0] == right[z]), "chance: another such task's colour": pc((c[z, 0][:, None] == right[z][None])[~np.eye(z.sum(), dtype=bool)]), "marks right where the colour is right": pc(ok[z & (c[:, 0] == right)])})}
    return out
def shared(n=600):
    """names() of gate.py once more, with a choice by colour as ONE choice, and what the two places name on hand-made tasks"""
    T = Q["tasks"]; keys = sorted(T, key=str); random.Random(1).shuffle(keys); keys = keys[:n]; h, ok = programs([T[k] for k in keys], 4); c = h // B_; w = h % B_; N = [Q["names"][k] for k in keys]; fam = np.array([k[0] for k in keys]); num = lambda v: np.unique([str(x) for x in v], return_inverse=True)[1]  # noqa: E731
    ch, deed, bare = num([WORD(a) for a, _ in N]), num([d for _, d in N]), num([d[:3] for _, d in N]); i, j = np.tril_indices(len(keys), -1); z = fam[i] != fam[j]; i, j = i[z], j[z]; same = lambda x: x[i] == x[j]; out = {}  # noqa: E731
    for name, d in (("deeds with their colour, as in the first gate", deed), ("deeds without their colour", bare)):
        out[name] = {f"{'same' if a else 'other'} choice, {'same' if b else 'other'} deed": {"pairs": int(q.sum()), "first": pc(same(w[:, 0])[q]), "second": pc(same(w[:, 1])[q]), "first and its colour": pc(same(h[:, 0])[q])} for a in (True, False) for b in (True, False) if (q := (same(ch) == a) & (same(d) == b)).any()}
    by = np.array([int(a.split("=")[-1]) if "=" in a else -1 for a, _ in N]); q = same(ch) & ~same(deed); x = by[i] >= 0; out["same choice, other deed, taken apart"] = {"a colour": {"pairs": int((q & x).sum()), "first": pc(same(w[:, 0])[q & x])}, "no colour": {"pairs": int((q & ~x).sum()), "first": pc(same(w[:, 0])[q & ~x])}}; good = (ok[i] > 0) & (ok[j] > 0); none = ~same(ch) & ~same(deed); dull = none & ~x & (by[j] < 0); out["same choice, other deed, taken apart"]["no colour, other choice, other deed"] = {"pairs": int(dull.sum()), "first": pc(same(w[:, 0])[dull])}
    out["only pairs with right marks in both"] = {n: {"pairs": int((good & v).sum()), "first": pc(same(w[:, 0])[good & v])} for n, v in (("same choice, a colour", q & x), ("same choice, no colour", q & ~x), ("other choice, other deed", none))}
    do = np.array([d[-1] if d[0] == "paint" else -1 for _, d in N])
    for name, k, t in (("which, choices by colour", 0, by), ("do, deeds that paint", 1, do)): z = t >= 0; out[name] = {"tasks": int(z.sum()), "names the right colour": pc(c[z, k] == t[z]), "chance: another such task's colour": pc((c[z, k][:, None] == t[z][None])[~np.eye(z.sum(), dtype=bool)]), "names none": pc(c[z, k] == NONE), "names none on the others": pc(c[~z, k] == NONE)}
    return out
def over_marks():
    """do_over_marks.py, its own text"""
    text = open(F_ + "/do_over_marks.py").read(); text = text[text.index("m.eval(); s.eval(); T = Q"):]; done = {}
    text = put(text, ("F.normalize(s.codes[k], dim=-1)[torch.tensor([C[q[n]][k] for q in qs], device=DEV)]", 's.entry(k, torch.tensor([lent(C[q[n]][k], C[q["want"]][k]) for q in qs], device=DEV))'), ('json.dump(out, open(f"{HERE}/do_over_marks_{ARM_}.json", "w"), indent=1) if not SMOKE else 0', 'DONE.update(out)'), ("say(ARM_, json.dumps(out, indent=0)); ", ""),
               ('same = np.array([C[q["donor"]][k]', 'unlike = np.array([(WORD(Q["names"][q["want"]][0]) != WORD(Q["names"][q["wrong"]][0])) if not k else Q["names"][q["want"]][1][:3] != Q["names"][q["wrong"]][1][:3] for q in sq]); out[part]["wrong there, the two differing in more than a colour"] = [pc(res["wrong"][known & unlike]), int((known & unlike).sum())]; same = np.array([C[q["donor"]][k]'),
               *((f'C[q["{w}"]][k] == C[q["want"]][k]', f'C[q["{w}"]][k] % 256 == C[q["want"]][k] % 256') for w in ("donor", "wrong"))); g = {**globals(), "ARM_": ARM, "DONE": done, "t0": time.time()}; exec(compile(text, "do_over_marks.py", "exec"), g); m.train(); s.train()
    return done
def verdict(o):
    """the limits of LIMITS.md"""
    f, t, d, k = o["log"][-1][2], o["shared"]["deeds with their colour, as in the first gate"], o["over the right marks"]["do"], o["coloured"]["colour only"]; a, z = (t.get(x, {}).get("first") or 0.0 for x in ("same choice, other deed", "other choice, other deed")); n = o["shared"]["same choice, other deed, taken apart"]["no colour"]["first"] or 0.0; n0 = o["shared"]["same choice, other deed, taken apart"]["no colour, other choice, other deed"]["first"] or 0.0
    V = {"marks right >= 50": (f["own first code"], f["own first code"] >= 50), "another task's first code and colour >= 20 lower": (f["another task's"], round(f["own first code"] - f["another task's"], 1) >= 20), "same first code, same choice and other deed >= 10 and >= 3 x nothing in common": ((a, z), a >= 10 and a >= round(3 * z, 1)),
         "second code over right marks: same deed >= 70, other deed <= 10": ((d["donor there"], d["wrong there"]), (d["donor there"] or 0) >= 70 and (100 if d["wrong there"] is None else d["wrong there"]) <= 10), "NEW marks right on the colour-only tasks >= 50": (k["marks right"], (k["marks right"] or 0) >= 50), "NEW the shared codes are not only those for a colour: the same without the choices by colour >= 10 and >= 3 x": ((n, n0), n >= 10 and n >= round(3 * n0, 1))}
    old = [y for x, (_, y) in V.items() if x[:3] != "NEW"]; V = {x: [v, "passed" if y else "MISSED"] for x, (v, y) in V.items()}; stop = f["own first code"] < 31 or a < 1.5 * z; return {**V, "beside the limits, only pairs with right marks in both": o["shared"]["only pairs with right marks in both"], "the first gate's four": ("GO" if n >= 10 and n >= round(3 * n0, 1) else "shared through the colours only, no GO") if all(old) else "stop, if the other arm says so too" if stop else "between"}
def examine(log):
    global ALONE
    out = {"arm": ARM, "updates": i_done, "colour matrix at the start": START, "taken by": TAKE, "first": FIRST, "log": log, "usual 400": exam(D["held"][:4 if SMOKE else 400], "the 400 held tasks of the trial"), "exchange": exchange(), "names": names(), "over the right marks": over_marks(), "coloured": coloured(), "shared": shared()}; ALONE = True
    out["code alone"] = {"marks right with": foreign(HELD), "exchange": exchange(), "over the right marks": over_marks()}; ALONE = False; out["limits"] = verdict(out)
    for k in ("names", "over the right marks", "coloured", "shared", "code alone", "limits"): say(" ", k + ":", json.dumps(out[k]))
    json.dump(out, open(ME + ".json", "w"), indent=1); return out
def smaller():
    global HELD
    HELD = HELD[:6]; Q["squares"] = Q["squares"][:2] + Q["squares"][-2:]; need = {t for x in Q["squares"] for t in (x["host"], x["donor"], x["wrong"], x["want"])}; Q["tasks"] = {k: v for k, v in Q["tasks"].items() if k in need}
def groups():
    """as in gate.py; the colour matrix is as large as the network's own matrices and goes with them"""
    return [dict(params=[*m.parameters(), s.mix], lr=2e-4), dict(params=[p for n, p in s.named_parameters() if n != "mix"], lr=1e-3)]
def opened():
    """network and steps as they stand; the count"""
    build_all(); path = f"{OWN}/../gate_half.pt" if ARM == "old" else ME + ".pt"
    if not os.path.exists(path): return None
    c = torch.load(path, map_location=DEV, weights_only=False); m.load_state_dict(c["model"]); miss = s.load_state_dict(c["steps"], strict=ARM != "old"); s.seen = c["i"]; assert ARM != "old" or set(miss.missing_keys) == {"ask", "key", "none", "lean", "mix", "usual"}; return c

if __name__ == "__main__":
    if DEV == "cuda": torch.cuda.set_per_process_memory_fraction(10 * 2**30 / torch.cuda.get_device_properties(0).total_memory); torch.backends.cuda.matmul.allow_tf32 = True
    if SMOKE: smaller()
    c = opened(); par = [*m.parameters(), *s.parameters()]; i = turn = 0; run = 0; log = []
    if ARM == "old": i, log = ALL, [(c["i"], exam(HELD, "held, choice can be named"), foreign(HELD))]
    else:
        opt = torch.optim.AdamW(groups(), weight_decay=0.01, fused=DEV == "cuda")
        if c: assert c["all"] == ALL, "another number of updates"; opt.load_state_dict(c["opt"]); i, turn, log = c["i"], c["turn"], c["log"]
    START = c.get("mix") if c else MIX; assert ARM == "old" or not c or (c["take"], c["first"]) == (TAKE, FIRST), "another way of training"; del c; say(ARM, "begins at update", i, "of", ALL, "turn", turn, "| held tasks", len(HELD), "| first and second codes", s.books, "| colour matrix at the start", START, "| another code is taken by", TAKE, "| half one-colour tasks in the first", FIRST, "updates"); m.train(); s.train()
    if i < ALL:
        EASY = [g for g in D["train"] if one_colour(g)]; NOW[0] = i; say(" ", len(EASY), "of", len(D["train"]), "training tasks have marks of one colour")
        ctx = mp.get_context("fork"); q, stop = ctx.Queue(12), ctx.Event(); W = [ctx.Process(target=loader, args=(100 + j + 1000 * turn, q, stop), daemon=True) for j in range(1 if SMOKE else 6)]; [w.start() for w in W]; torch.manual_seed(turn); t0 = time.time(); mute = 0; last = i
        while i < ALL and (now := time.time() - t0) < TURN * 60:
            u = i / ALL
            for g, l in zip(opt.param_groups, (2e-4, 1e-3)): g["lr"] = l * min(1, (i + 1) / 60) * min(1, max(.02, (1 - u) / .4))
            b = ready(cuda(pickle.loads(q.get())))
            with amp(): l, v, h, parts = losses(b, 6 if i % 2 and u > .1 else 0, u)
            l.backward(); torch.nn.utils.clip_grad_norm_(par, 1.0); opt.step(); opt.zero_grad(set_to_none=True); s.after(v.detach(), h, move=u < .8); i += 1; NOW[0] = i; run = run + parts; mute = mute + (v[..., S_:].detach().sum(-1) < .5).float().mean(0)
            if i % 100 == 0 or SMOKE: say(f"  update {i} {now:.0f} s over/own/foretell/guess", [round(x / (i - last), 4) for x in run.tolist()], "in use", [int((u_ > .1 / n_).sum()) for u_, n_ in zip(s.use, s.books)], "names none", [round(x / (i - last), 2) for x in mute.tolist()], "colour matrix", [round(float(x), 3) for x in s.mix.detach().square().sum(-1).mean(-1).sqrt()]); say("    another code taken, first and second place, % of the tasks at a try", [round(100 * float(x), 1) for x in torch.stack(TAKEN).mean(0)] if TAKEN else None); TAKEN.clear(); run = mute = 0; last = i
        stop.set(); [w.terminate() for w in W]; log.append((i, exam(HELD, f"held, choice can be named, after {i} updates"), foreign(HELD), coloured(), shared())); [say(" ", k, json.dumps(v)) for k, v in zip(("marks right with", "coloured:", "shared:"), log[-1][2:])]; torch.save(dict(model=m.state_dict(), steps=s.state_dict(), opt=opt.state_dict(), mix=START, take=TAKE, first=FIRST, i=i, turn=turn + 1, all=ALL, log=log), ME + ".pt.new"); os.replace(ME + ".pt.new", ME + ".pt")
    i_done = i
    if i == ALL: examine(log)
    say(f"turn over at update {i} of {ALL}, {time.time() - T0:.0f} s, peak {torch.cuda.max_memory_reserved() / 2**30 if DEV == 'cuda' else 0:.1f} GiB")
