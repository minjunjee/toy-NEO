"""gate3.py <colour | few> <minutes of this turn> <updates in all>   The third gate: gate2.py (its text, copied beside this file and carried out here), and beside the ordinary tasks SINGLE CHOICES are practised.
PRACTICE=8   of the 24 tasks of every training batch are practised ones: one choice of the project's library and one deed on pictures of one training task (choices.py, plan.py). The other 16 are gate2.py's own questions (it draws 24; the last 4 of each half are left out).
TELL=1       in the practised tasks the pick of the first place is told: cross-entropy toward the colour, in the demonstrations' naming, or toward "none" where the choice is no colour; WEIGHT times. TELL=0: nothing told.
TWICE=1      the practised tasks of a batch are half as many choices, each drawn twice: two deeds, two training tasks, one word as shown. At an update with tries the partner's first code is tried beside the random ones and taken by the same rule. TWICE=0: every task is drawn for itself.
ONE=.1       the ordinary tasks whose marked things have one colour that nothing else has are told that colour too, ONE times. ONE=0: ordinary tasks are told nothing. With TELL=0 nobody is.
NAMES=all    all ten colours are told. NAMES=held: two of them never are (plan.json), which teaches the first place never to name them, in ordinary tasks as well.
PRACTICE=0   is gate2.py, to the last digits the card repeats (tests3_gpu.py off).       colour: 256 first codes, few: 64, as in gate2.py. TAKE is "right" here if nothing else is said.
NET=<file>   no training: the new parts of the exam on another network of this kind (gate2_few_right.pt), for comparison -> gate3_on_<file>.json
Files: gate3_<arm><NAME>.pt and .json, in this folder only."""
import sys, os; OWN3 = os.path.dirname(os.path.abspath(__file__)); os.environ.setdefault("TAKE", "right"); os.environ.setdefault("MIX", "1"); os.environ.setdefault("FIRST", "1000")
PRACTICE, TELL, NET = int(os.environ.get("PRACTICE", 8)), int(os.environ.get("TELL", 1)), os.environ.get("NET"); WEIGHT, ONE, TWICE = float(os.environ.get("WEIGHT", .1)), float(os.environ.get("ONE", .1)), int(os.environ.get("TWICE", 1))      # of the telling, see LIMITS.md for how they were set
def placed(text, *pairs):
    for a, b in pairs: assert text.count(a) == 1, (text.count(a), a); text = text.replace(a, b)
    return text
def more_parts():
    """changes trial.py's text once more, after half.py and gate2.py. With PRACTICE=0 nothing of it acts"""
    swap("    for j, g in enumerate(tasks):\n        g = r.sample(g, len(g)) if train else g; k = min(r.choice((2, 3)) if train else shown, len(g) - ask);",
         "    r0 = r; own = [train and isinstance(g, Practised) for g in tasks]\n    for j, g in enumerate(tasks):\n        r = g.r if own[j] else r0; g = r.sample(g, len(g)) if train and not own[j] else g; k = g.k if own[j] else min(r.choice((2, 3)) if train else shown, len(g) - ask);")
    swap("way = r.randrange(8) if train else 0;", "way = r.randrange(8) if train else 0; way = turned(g, way) if own[j] else way;")
    swap("o = h[torch.randperm(B, device=DEV), k] if t else h[:, k];", "o = h[b[\"mate\"], k] if t > tries else h[torch.randperm(B, device=DEV), k] if t else h[:, k];"); swap("for t in range(tries + 1):", "for t in range(tries + 1 + (k == 0 and \"mate\" in b and TWICE)):")
    swap("+ price[k][o] + 1e6 * (bad & (t > 0))", "+ price[k][o] + 1e6 * (bad & (t > 0)); t > tries and PAIRED.append(torch.stack((o != h[:, k], (o != h[:, k]) & ~bad)).sum(-1))")
    swap("    out = dict(table=torch.stack(tables), half=pack(halves),", "    if any(own): tasks, alone, bare, M, Y, X2, Y2, U, halves, tables = thinned(tasks, ask, alone, bare, M, Y, X2, Y2, U, halves, tables)\n    out = dict(**(dict(wanted=torch.tensor([getattr(g, 'wanted', -1) for g in tasks]), word=torch.tensor([getattr(g, 'word', -1) for g in tasks]), mate=torch.tensor([j + getattr(g, 'mate', 0) for j, g in enumerate(tasks)]), one=torch.tensor([not isinstance(g, Practised) and one_colour(g) for g in tasks])) if any(own) else {}), table=torch.stack(tables), half=pack(halves),")
    swap("batch(picked(r), r, True, True, ask=ASK)", "batch(picked(r) + practised(r), r, True, True, ask=ASK)")
    swap("+ .25 * code, v, h, torch.stack([over, own, kl, pin]).detach()", "+ .25 * code + told(b, h), v, h, torch.stack([over, own, kl, pin]).detach()")
text3 = open(OWN3 + "/gate2.py").read(); at3 = text3.rindex('if __name__ == "__main__":'); __file__ = OWN3 + "/gate2.py"
exec(compile(placed(text3[:at3], ("'new_parts(); assert src.count(", "'new_parts(); more_parts(); assert src.count("), ('f"{OWN}/gate2_{ARM2}', 'f"{OWN}/gate3_{ARM2}'), (".softmax(-1)\n        return (torch.zeros_like(likely)", ".softmax(-1); s.likely = likely\n        return (torch.zeros_like(likely)"),
                    ('out["limits"] = verdict(out)\n', 'out["limits"] = verdict(out); out["third"] = third(True); out["limits of the third gate"] = verdict3(out)\n'), ('"code alone", "limits"): say(', '"code alone", "limits", "third", "limits of the third gate"): say(')), OWN3 + "/gate2.py", "exec"))
sys.path.insert(0, OWN3); import collections; from choices import word, tells, cells, ops, REAL; from plan import orders, DEEDS
assert (os.path.dirname(ME) == OWN3) and "gate2_" not in os.path.basename(ME); P3 = pickle.load(open(OWN3 + "/practice.pkl", "rb")); E3 = pickle.load(open(OWN3 + "/exam3.pkl", "rb")); LONE = set(P3["held"]); NAMES = os.environ.get("NAMES", "all"); assert NAMES in ("held", "all"); HC = SHUT = set(P3["colours"]) if NAMES == "held" else set(); WORDS = P3["words"]
if DEV == "cpu": PRACTICE = min(PRACTICE, 2)
assert not TWICE or PRACTICE % 2 == 0

# ---------- the practised tasks, on the processor
class Practised(list):
    """[(picture, answer, the choice's own cells), ..], first the shown ones. r: its own random numbers, k: how many are shown, colour: the stored colour the choice names or None, word: its number, choice, deed, task: the training task the pictures are of. With TWICE mate: how many places on its partner is, way: the turn both are shown in, where a turn makes another word of theirs"""
def carried(s, p, order, deed, q, picture):
    """choice s and a deed on the pictures `order` of couple p -> the pairs with marks, None if no colour is left to paint with. A thing is never painted in a colour that a marked cell of these pictures has already, so what changes is the marked cells and nothing else;
    a ray of the marked cells paints the free ground from them to the next thing or the rim, both ways, across or down"""
    t, use, _, marks, *rays = p; sizes = [picture(t, u).size for u in use]; at = np.cumsum([0] + [(n + 7) // 8 for n in sizes]); cut = lambda raw, i: np.unpackbits(np.frombuffer(raw, np.uint8)[at[i]:at[i + 1]], count=sizes[i]).astype(bool)  # noqa: E731
    xs = [picture(t, use[i]) for i in order]; ms = [cut(marks, i).reshape(x.shape) for i, x in zip(order, xs)]; ground = [int(np.bincount(x.ravel(), minlength=10).argmax()) for x in xs]; there, new = ms, ground
    if deed == "ray": raw = q.choice([v for v in rays if v]); there = [cut(raw, i).reshape(x.shape) for i, x in zip(order, xs)]
    if deed != "erase":
        free = sorted(set(range(10)) - set(ground) - ({int(c) for x, m in zip(xs, ms) for c in np.unique(x[m])} if deed == "paint" else set()))
        if not free: return None
        new = [q.choice(free)] * len(xs)
    return [(x, np.where(a, np.int8(c), x), m) for x, a, c, m in zip(xs, there, new, ms)]
def of_training(t, u): return D["train"][t][u][0]
def made(s, deed, q, but=None):
    """this choice and this deed on a training task that allows both, another one than `but`"""
    w = word(s); pool = P3["pool"][s, deed]; g = None; assert w not in LONE
    while g is None:
        p = P3["book"][s][q.choice(pool)]; n = len(p[1]); k = min(q.choice((2, 3)), n - ASK)
        for _ in range(12 * (p[0] != but)):
            o = q.sample(range(n), k + ASK)
            if tells(sum(1 << i for i in o[:k]), sum(1 << i for i in o[k:]), p[2]): g = carried(s, p, o, deed, q, of_training); break
    g = Practised(g); g.r, g.k, g.colour, g.word, g.choice, g.deed, g.task, g.mate, g.way = random.Random(q.getrandbits(64)), k, int(s.split("=")[1]) if "=" in s else None, WORDS.index(w), s, deed, p[0], 0, None; return g
def practised(r):
    """PRACTICE tasks. The choice is drawn first, then the deed (TWICE: the two allowed deeds), then a training task that allows both. r is only looked at, so the ordinary questions stay"""
    q = random.Random(hash((3, r.getstate()[1]))); out = []
    while len(out) < PRACTICE:
        s = q.choice(P3["choices"]); ds = [d for d in DEEDS if d != P3["not_with"][word(s)]]
        if not TWICE: out.append(made(s, q.choice(ds), q)); continue
        d, e = q.sample(ds, 2); g = made(s, d, q); h = made(s, e, q, g.task); g.mate, h.mate = 1, -1; out += [g, h]
        if g.word in SIDES: g.way = h.way = q.randrange(8)
    return out
SIDES = {WORDS.index(w): at for w, at in {"*|top": (0, 1), "*|bottom": (2, 1), "*|leftmost": (1, 0), "*|rightmost": (1, 2)}.items() if w in WORDS}
def turned(g, way):
    """the turn a practised task is shown in. "The top one" of a picture that is turned is another word as the question shows it: the word is noted as shown"""
    from common import apply_dihedral_transform as turn
    way = way if g.way is None else g.way
    if g.word in SIDES: a = np.zeros((3, 3), int); a[SIDES[g.word]] = 1; p = tuple(np.argwhere(np.array(turn(a.tolist(), way)))[0].tolist()); g.word = next(w for w, at in SIDES.items() if at == p)
    return way
def thinned(tasks, ask, *lists):
    """all 24 ordinary questions are made, so that the random numbers go on as in gate2.py; the last PRACTICE / 2 of each half are left out (the first half of gate2.py's batch are one-colour tasks in the first 1,000 updates)"""
    n = sum(not isinstance(g, Practised) for g in tasks); a = PRACTICE // 2; keep = [j for j in range(len(tasks)) if j < n // 2 - a or n // 2 <= j < n - (PRACTICE - a) or j >= n]; assert len(keep) == n; out = []
    for v in lists: assert len(v) in (len(tasks), ask * len(tasks)); m = len(v) // len(tasks); out.append([v[m * j + z] for j in keep for z in range(m)])
    return [tasks[j] for j in keep], *out
naming2 = naming
def naming(g, k, ask, col, r):
    """as in gate2.py. In a practised task that chooses by a colour neither the question nor the demonstrations call it by a held name. Notes what is to be told, in the demonstrations' naming"""
    if not isinstance(g, Practised): return naming2(g, k, ask, col, r)
    c = g.colour
    if c is not None and int(col[c]) in SHUT: d = r.choice([d for d in range(10) if int(col[d]) not in SHUT]); a, z = int(col[c]), int(col[d]); col[c], col[d] = z, a
    while True:
        table, to = naming2(g, k, ask, col, r); g.wanted = NONE if c is None else int(table[col[c]])
        if g.wanted not in SHUT or c is None: return table, to
        r.random()
SAID, USUAL, PAIRED = [], [], []      # for the log: what the practised tasks read, what the ordinary ones name, how the partner's code did at the tries
def told(b, h):
    """cross-entropy of the first place's pick, in the demonstrations' naming: the practised tasks toward their colour or none, the ordinary one-colour tasks toward that colour, a mean each"""
    if "wanted" not in b: return 0.0
    p = s.likely[:, 0].float().clamp(min=1e-9).log(); pick = p.argmax(-1); z = b["wanted"] >= 0; t = b["wanted"][z]; l = F.nll_loss(p[z], t); its = torch.full_like(pick, -1); its[b["task"][b["seq"][b["marks"]]]] = b["x"][b["marks"]].long(); one = b["one"] & (its >= 0); c = b["table"].gather(1, its.clamp(min=0)[:, None])[:, 0]; l1 = (F.nll_loss(p, c, reduction="none") * one).sum() / one.sum().clamp(min=1)
    SAID.append(torch.stack([b["word"][z], h[z, 0], t, pick[z], (l.detach() * 1000).long().expand(len(t)), (h[:, 0] == h[b["mate"], 0])[z].long()], 1)); USUAL.append(torch.stack([(pick == NONE)[~z].long(), one[~z].long(), (pick == c)[~z].long()], 1)); return TELL * (WEIGHT * l + ONE * l1)
def heard():
    """over the updates since the last line: the telling loss, how often the first place names the right colour or none, and how often two practised tasks read the same first code, by word as shown"""
    if not SAID: return
    a = torch.cat(SAID).cpu().numpy(); SAID.clear(); w, c, t, p, l, mate = a.T; i, j = np.triu_indices(min(len(a), 1500), 1); same, one = c[i] == c[j], w[i] == w[j]; col = WORDS.index("a colour"); f = t < NONE; o = torch.cat(USUAL).cpu().numpy() > 0; USUAL.clear(); one_ = o[:, 1]
    say("    practised tasks:", len(a), "| told", round(float(l.mean()) / 1000, 3), "| right colour named", pc(p[f] == t[f]), "none where it is no colour", pc(p[~f] == NONE), "| same first code, same word", pc(same[one & (w[i] != col)]), "a colour", pc(same[one & (w[i] == col)]), "other words", pc(same[~one]), "| codes", len(np.unique(c)))
    say("    names none, %: practised that choose by a colour", pc(p[f] == NONE), "practised others", pc(p[~f] == NONE), "ordinary", pc(o[:, 0]), "| ordinary one-colour tasks", int(one_.sum()), "right colour", pc(o[one_, 2]), "none", pc(o[one_, 0]))
    if TWICE: n = torch.stack(PAIRED).sum(0).tolist() if PAIRED else [0, 0]; PAIRED.clear(); say("    the two of a choice in one batch: same first code, no colour", pc(mate[~f]), "a colour", pc(mate[f]), "| the partner's code tried where it was another", n[0], "times, comes out right in %", round(100 * n[1] / n[0], 1) if n[0] else None)

# ---------- the new parts of the exam
@torch.no_grad()
def carried_out(tasks, shown, give=None):
    """number + 256 x colour of both places, marks of the asked picture right, answer right, the marks. give: other first codes, with their colour"""
    m.eval(); s.eval(); H, ok, fine, mk = [], [], [], []; r = random.Random(5)
    for i in range(0, len(tasks), 40):
        b = ready(cuda(batch(tasks[i:i + 40], r, False, False, shown=shown, guess=False)))
        with amp():
            v, _ = read(b, False); h = s.nearest(v)
            if give is not None: h[:, 0] = torch.tensor(give[i:i + 40], device=DEV)
            e = torch.stack([s.entry(k, h[:, k]) for k in range(K)], 1); a = s.mark(step(b, e, 0))[:, 0].float() > 0; ok += (summed(a != b["marks"], b) == 0).tolist(); fine += (summed(paint(step(b, e, 1, a.float()), b["x"]).argmax(-1) != b["y"], b) == 0).tolist(); mk += [z.cpu().numpy() for z in a.split(b["many"].tolist())]
        H += h.tolist()
    m.train(); s.train(); return np.array(H), np.array(ok), np.array(fine), mk
FORMS = collections.defaultdict(list); [FORMS[word(z)].append(z) for z in REAL]
def of_word(x, w):
    """what each form of the word marks here"""
    v = ops.View(x); return [c.ravel() for z in FORMS[w] if (c := cells(v, z)) is not None and c.any()]
def exam_tasks():
    """made once, the same for every network. known: 40 practised tasks a practised word, forms and practised deeds in turn, three shown and one asked, in their own colours. new: exam3.pkl, on pictures no training task has"""
    r = random.Random("gate3 known"); known, new = [], []; few = 2 if SMOKE else 40
    for w in [w for w in WORDS if w not in LONE]:
        forms = [z for z in P3["choices"] if word(z) == w]; ds = [d for d in DEEDS if d != P3["not_with"][w]]; n = 0
        for tries in range(4000):
            z, d = forms[n % len(forms)], ds[n // len(forms) % 2]; p = P3["book"][z][r.choice(P3["pool"][z, d])]; o = orders(len(p[1]), p[2]); g = o and carried(z, p, r.choice(o), d, r, of_training)
            if g: known.append((w, z, d, g)); n += 1
            if n == few: break
    for w, T in E3["tasks"].items():
        for z, p, o, d in T[:few]:
            g = carried(z, p, o, d, r, lambda t, u: E3["pictures"][t][u])
            if g: new.append((w, z, d, g))
    return known, new
def first_codes(tasks): return carried_out([g for *_, g in tasks], 3)
def commonest(c): v, n = np.unique(c, return_counts=True); return int(v[n.argmax()]), pc(n.max(keepdims=True) / len(c))
def third(whole=False):
    """what the practice gave. All pairs by the code without its colour"""
    global ASKED3
    if "ASKED3" not in globals(): ASKED3 = exam_tasks()
    known, new = ASKED3; out = {}; sort = lambda w: "a colour" if w == "a colour" else "held word" if w in LONE else "practised word" if w in WORDS else "too few to practise"  # noqa: E731
    h, ok, fine, _ = first_codes(known); W = np.array([k[0] for k in known]); Z = np.array([k[1] for k in known]); code = {w: commonest(h[W == w, 0] % B_) for w in dict.fromkeys(W)}; form = {z: commonest(h[Z == z, 0] % B_) for z in dict.fromkeys(Z)}
    out["practised tasks, own code"] = {"tasks": len(known), "marks right": pc(ok), "answer right": pc(fine), "share of a word's tasks on its commonest code, mean": round(float(np.mean([c[1] for c in code.values()])), 1), "different commonest codes": len({c[0] for c in code.values()}), "words": len(code)}
    # (c) one fixed first code a word, on new pictures
    hn, okn, finen, _ = first_codes(new); WN = np.array([k[0] for k in new]); colour = lambda z: int(z.split("=")[1]) if "=" in z else NONE; mine = [k for k in new if k[0] in code]; at = np.array([k[0] in code for k in new]); w_ = np.array([k[0] for k in mine]); names = sorted(set(w_)); nxt = {w: names[(i + 1) % len(names)] for i, w in enumerate(names)}  # noqa: E731
    asked = [k[3][-1] for k in mine]; free = [of_word(x, k[0]) if k[0] != "a colour" else [a.ravel()] for k, (x, _, a) in zip(mine, asked)]
    def fixed(of): _, o, _, mk = carried_out([k[3] for k in mine], 3, [of(k) + B_ * colour(k[1]) for k in mine]); return o, np.array([any((a == c).all() for c in f) for a, f in zip(mk, free)])
    strict, loose = fixed(lambda k: code[k[0]][0]); a = {"every word": {w: {"tasks": int((w_ == w).sum()), "code": code[w][0], "marks right": pc(strict[w_ == w]), "right in one of the word's forms": pc(loose[w_ == w])} for w in names}}; mean = lambda v: round(float(np.mean([100 * v[w_ == w].mean() for w in names])), 1)  # noqa: E731
    other, other2 = fixed(lambda k: code[nxt[k[0]]][0]); each, each2 = fixed(lambda k: form.get(k[1], code[k[0]])[0]) if whole else (None, None)
    out["(c) one fixed first code a practised word, new pictures"] = {"marks right, mean over the words": mean(strict), "right in one of the word's forms, mean": mean(loose), "without a colour": round(float(np.mean([100 * loose[w_ == w].mean() for w in names if w != "a colour"])), 1), "words at 70 or more": int(sum(loose[w_ == w].mean() >= .7 for w in names)), "words": len(names), "with the next word's code": (mean(other), mean(other2)), "own code": mean(okn[at]),
                                                                      **({"one code a FORM of a word": (mean(each), mean(each2))} if whole else {}), **a}
    def pairs(c, words):
        """same first code of two tasks with one word each"""
        words = np.array(words); st = np.array([sort(w) for w in words]); i, j = np.tril_indices(len(c), -1); same, one = c[i] == c[j], words[i] == words[j]; res = {}
        for q in ("practised word", "held word", "a colour"):
            for name, z in (("the same", one & (st[i] == q)), ("another" if q != "a colour" else "a colour and none", ~one & ((st[i] == q) & (st[j] == q) if q != "a colour" else (st[i] == q) ^ (st[j] == q)))): res[f"{q}, {name}"] = {"pairs": int(z.sum()), "same first code": pc(same[z])}
        return res
    kept = lambda w, d: P3["not_with"].get(w) == d  # noqa: E731
    out["new pictures"] = {**{q: {"tasks": int(z.sum()), "marks right": pc(okn[z]), "answer right": pc(finen[z])} for q in ("practised word", "held word", "a colour") if (z := np.array([sort(w) == q for w in WN])).any()}, "deed practised with this word": {"tasks": int((z := np.array([w not in LONE and not kept(w, d) for w, _, d, _ in new])).sum()), "marks right": pc(okn[z]), "answer right": pc(finen[z])},
                           "deed never practised with it": {"tasks": int((z := np.array([kept(w, d) for w, _, d, _ in new])).sum()), "marks right": pc(okn[z]), "answer right": pc(finen[z])}, "pairs": pairs(hn[:, 0] % B_, WN), "practised word with the code its practised tasks use": pc([hn[i, 0] % B_ == code[w][0] for i, w in enumerate(WN) if w in code and w != "a colour"])}
    def named(c, right):
        """the colour the first place names, on the tasks that choose by a colour; a held name (NAMES=held only) was never told"""
        right = np.array(right); return {q: {"tasks": int(z.sum()), "names the right colour": pc(c[z] == right[z])} for q, z in (("a practised name", (right != NONE) & ~np.isin(right, list(HC))), ("a held name", np.isin(right, list(HC))), ("no colour, names none", right == NONE)) if HC or q != "a held name"}
    out["new pictures"]["the colour named"] = named(hn[:, 0] // B_, [colour(z) for _, z, _, _ in new])
    # (a) the hand-made tasks of gate 2
    T = Q["tasks"]; keys = sorted(T, key=str); random.Random(1).shuffle(keys); keys = keys[:600]; N = [Q["names"][k] for k in keys]; hh, okh, fineh, _ = carried_out([T[k] for k in keys], 4); words = np.array([word(a_) for a_, _ in N]); deed = ["erase" if d[0] == "erase" else "ray" if "ray" in d[1] else "paint" for _, d in N]; fam = np.array([k[0] for k in keys])
    i, j = np.tril_indices(len(keys), -1); far_ = fam[i] != fam[j]; i, j = i[far_], j[far_]; same = hh[i, 0] % B_ == hh[j, 0] % B_; one = words[i] == words[j]; other_deed = np.array([N[a_][1] != N[b_][1] for a_, b_ in zip(i, j)]); st = np.array([sort(w) for w in words]); never = np.array([kept(w, d) for w, d in zip(words, deed)]); res = {}
    for q in ("practised word", "held word", "a colour"):
        z = one & other_deed & (st[i] == q); n0 = ~one & other_deed & ((st[i] == q) & (st[j] == q) if q != "a colour" else (st[i] == q) ^ (st[j] == q)); res[q] = {"tasks": int((st == q).sum()), "marks right": pc(okh[st == q]), "pairs, same choice and other deed": int(z.sum()), "same first code": pc(same[z]), "pairs, other choice of the same sort and other deed": int(n0.sum()), "nothing in common": pc(same[n0])}
        if q != "held word": z2 = z & (never[i] | never[j]); res[q].update({"pairs in which a deed was never practised with the choice": int(z2.sum()), "same first code there": pc(same[z2])})
    res["answer right, deed practised with the word"] = [pc(fineh[z := np.array([w in WORDS and w not in LONE for w in words]) & ~never]), int(z.sum())]; res["answer right, deed never practised with it"] = [pc(fineh[never]), int(never.sum())]; res["the colour named"] = named(hh[:, 0] // B_, [colour(a_) for a_, _ in N]); out["(a) hand-made tasks"] = res
    # (b) and (d) the held real tasks
    hr, okr, _, _ = carried_out(HELD, 3); fit = [{word(z) for z in f} for f in G["fit"][:len(HELD)]]; c = hr[:, 0] % B_; n = len(c); free = np.array(["a colour" not in f for f in fit]); known_ = {w for w in WORDS if w not in LONE and w != "a colour"}; i, j = np.tril_indices(n, -1); com = [fit[a_] & fit[b_] for a_, b_ in zip(i, j)]; plain = [q - {"a colour"} for q in com]
    kind = {"a common practised word": np.array([bool(q & known_) for q in plain]), "only a common held word": np.array([bool(q) and q <= LONE for q in plain]), "only a colour in common": np.array([q == {"a colour"} for q in com]), "nothing in common": np.array([not q for q in com])}; same = c[i] == c[j]; res = {}
    for name, z in (("tasks that no colour names", free[i] & free[j]), ("all 402", np.ones(len(i), bool))): res[name] = {q: {"pairs": int((v & z).sum()), "same first code": pc(same[v & z])} for q, v in kind.items() if (v & z).any()}
    z = free[i] & free[j] & (okr[i] > 0) & (okr[j] > 0); res["of these with right marks in both"] = {q: {"pairs": int((v & z).sum()), "same first code": pc(same[v & z])} for q, v in kind.items() if (v & z).any()}
    res["each word: tasks, pairs, same first code, the code of its practised tasks is read by its tasks / by tasks without it"] = {w: [int(has.sum()), int((v := np.array([w in q for q in com])).sum()), pc(same[v]), *([pc(c[has] == code[w][0]), pc(c[~has] == code[w][0])] if w in code else [])] for w in [*WORDS] if (has := np.array([w in f for f in fit])).sum() > 1}
    uses = [np.mean([code[w][0] == c[a_] for w in fit[a_] & known_]) for a_ in range(n) if fit[a_] & known_]; lot = [np.mean([code[w][0] == c[a_] for w in known_ - fit[a_]]) for a_ in range(n) if fit[a_] & known_]
    res["reads the code its word's practised tasks use"] = {"tasks": len(uses), "own word": pc(uses), "words it does not have": pc(lot), "one of its words": pc([any(code[w][0] == c[a_] for w in fit[a_] & known_) for a_ in range(n) if fit[a_] & known_])}; out["(b) held real tasks"] = res
    d_ = {"with a practised word": np.array([bool(f & known_) for f in fit]), "only held words": np.array([bool(f - {"a colour"}) and f - {"a colour"} <= LONE for f in fit]), "only a colour": np.array([f == {"a colour"} for f in fit])}; col = np.array([int(next((z.split("=")[1] for z in f if "=" in z), -1)) for f in G["fit"][:n]]); 
    if HC: d_["only a colour, a held one"] = d_["only a colour"] & np.isin(col, list(HC)); d_["only a colour, a practised one"] = d_["only a colour"] & ~np.isin(col, list(HC))
    out["(d) marks right on the held real tasks"] = {q: {"tasks": int(v.sum()), "marks right": pc(okr[v]), **({"names the right colour": pc(hr[v, 0] // B_ == col[v])} if "only a colour" in q else {"of these no colour names it": int((v & free).sum()), "marks right there": pc(okr[v & free])})} for q, v in d_.items() if v.any()}
    return out
def taken_up(o):
    """practised words (no colour) whose practised code their own real tasks read in >= 10%, and >= 3 x as often as the tasks without the word; and how many words can be looked at"""
    v = [v for k_, e in o["third"]["(b) held real tasks"].items() if k_.startswith("each word") for w, v in e.items() if len(v) == 5 and w != "a colour"]; return sum(x[3] >= 10 and x[3] >= round(3 * x[4], 1) for x in v), len(v)
def verdict3(o):
    """the limits of LIMITS.md of this gate: those of gate 2, and the three new ones"""
    r = o["third"]["(b) held real tasks"]["tasks that no colour names"]; a, z, l = (r.get(q, {}).get("same first code") or 0.0 for q in ("a common practised word", "nothing in common", "only a common held word")); c = o["third"]["(c) one fixed first code a practised word, new pictures"]["right in one of the word's forms, mean"]
    f = f"{OWN3}/gate3_on_gate2_{ARM}_right.json"; before = json.load(open(f))["third"]["(b) held real tasks"]["tasks that no colour names"]["a common practised word"]["same first code"] if os.path.exists(f) else None      # gate 2's network of the same size, nothing practised
    V = {"(b) held real tasks, a common practised word >= 15, >= 3 x nothing in common, nothing in common <= 5, >= gate 2's network + 4": ((a, z, before), a >= 15 and a >= round(3 * z, 1) and z <= 5 and before is not None and a >= round(before + 4, 1)), "(b2) practised words whose practised code their own real tasks read, >= 10% and >= 3 x as often as tasks without the word: >= 10 words of 19": (taken_up(o), taken_up(o)[0] >= 10), "(c) one fixed code a practised word, marks right >= 70": (c, c >= 70)}; two = o["limits"]["the first gate's four"]
    return {**{k: [v, "passed" if y else "MISSED"] for k, (v, y) in V.items()}, "beside the limits, a held word: >= 3 x nothing in common": ((l, z), "yes" if l >= round(3 * z, 1) and l > 0 else "no"), "a second mark that decides nothing, (b) with twice gate 2's network": ((a, z, before), "yes" if before is not None and a >= max(15, 2 * before) and a >= round(3 * z, 1) and z <= 5 else "no"), "gate 2": two, "gate 3": "GO: chosen parts are shared, also by real tasks" if all(y for _, y in V.values()) and two == "GO" else "shared where practised, not all limits" if all(y for _, y in V.values()) else "no GO"}
main3 = placed(text3[at3:], ('coloured(), shared())); [say(" ", k, json.dumps(v)) for k, v in zip(("marks right with", "coloured:", "shared:"), log[-1][2:])]', 'coloured(), shared(), third())); [say(" ", k, json.dumps(v)) for k, v in zip(("marks right with", "coloured:", "shared:", "third:"), log[-1][2:])]'), ("TAKEN.clear(); run = mute = 0", "TAKEN.clear(); heard(); run = mute = 0"), ('mute = mute + (v[..., S_:].detach().sum(-1) < .5).float().mean(0)', 'mute = mute + ((v[b["wanted"] < 0] if "wanted" in b else v)[..., S_:].detach().sum(-1) < .5).float().mean(0)'),
               ("take=TAKE, first=FIRST, i=i", "take=TAKE, first=FIRST, practice=PRACTICE, tell=(TELL, WEIGHT, NAMES, ONE, TWICE), i=i"), ('(c["take"], c["first"]) == (TAKE, FIRST)', '(c["take"], c["first"], c.get("practice"), c.get("tell")) == (TAKE, FIRST, PRACTICE, (TELL, WEIGHT, NAMES, ONE, TWICE))'))
if __name__ == "__main__":
    say(f"practised {PRACTICE} of {TASKS}, each choice {1 + TWICE} x in a batch, told {TELL} x {WEIGHT}, ordinary one-colour tasks {TELL} x {ONE}, colour names {NAMES}, held words {sorted(LONE)}, held colours {sorted(HC)} | in the lines below the losses and 'another code taken' are over all {TASKS} tasks of a batch, 'names none' over the ordinary ones")
    if NET:
        if DEV == "cuda": torch.cuda.set_per_process_memory_fraction(6 * 2**30 / torch.cuda.get_device_properties(0).total_memory); torch.backends.cuda.matmul.allow_tf32 = True
        if SMOKE: smaller()
        build_all(); c = torch.load(NET, map_location=DEV, weights_only=False); m.load_state_dict(c["model"]); s.load_state_dict(c["steps"]); s.seen = c["i"]; o = {"network": NET, "updates": c["i"], "third": third(True)}; [say(" ", k + ":", json.dumps(v)) for k, v in o["third"].items()]; json.dump(o, open(f"{OWN3}/gate3_on_{os.path.basename(NET)[:-3]}{'_smoke' if SMOKE else ''}.json", "w"), indent=1); say(f"{time.time() - T0:.0f} s, peak {torch.cuda.max_memory_reserved() / 2**30 if DEV == 'cuda' else 0:.1f} GiB")
    else: exec(compile(main3, OWN3 + "/gate2.py", "exec"))
