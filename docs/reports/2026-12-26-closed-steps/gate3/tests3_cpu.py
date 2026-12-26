"""tests3_cpu.py <loader2 | builder | loader3 | draws>   Processor. What the loaders themselves put into the queue is looked at, not a call beside them.
loader2   40 batches of gate2.py's loader with TAKE, FIRST as in the run, seed 100 -> logs/loader2.pkl, and its time
builder   40 batches of old/gate3.py, the builder's version, with NAMES=all -> logs/loader_builder.pkl
loader3   the same of gate3.py. 0. TWICE=0, ONE=0 gives the builder's batches (but for the word noted, which is now the one that is shown); 1. the 16 ordinary questions of every batch are 16 of gate2.py's 24, token for token; 2. PRACTICE=0 gives gate2.py's batches; 3. every practised task is read back from its TOKENS and worked out anew with the library's own operations (bank.result) under one of the eight turns:
          word, marks, answer, colour to be told, held names, held words, held deeds, exam pictures; the two of a choice: one word as shown, two deeds, two training tasks; 4. the ordinary one-colour tasks: the colour told is the one of their marked cells in the demonstrations; 5. the time
draws     6,000 practised tasks as the loader draws them: how many a word, a deed, a choice"""
import sys, os, pickle, time; WHO = sys.argv[1]; H = os.path.dirname(os.path.abspath(__file__)); os.environ.update(SMOKE="cpu", TAKE="right", FIRST="1000", MIX="1")
def head(p): t = open(p).read(); return compile(t[:t.rindex('if __name__ == "__main__":')], p, "exec")
f_ = "gate2.py" if WHO == "loader2" else "gate3.py"; sys.argv = [f_, "few", "1", "3000"]; __file__ = H + "/" + f_; os.environ["NAMES"] = "all"
if WHO == "builder": t_ = open(H + "/old/gate3.py").read(); exec(compile(t_[:t_.rindex('if __name__ == "__main__":')], __file__, "exec"))
else: exec(head(__file__))
from common import END_PAIR_TOKEN_ID as END, IO_SEPARATOR_TOKEN_ID as IO, NEXT_LINE_TOKEN_ID as NL
TASKS, PRACTICE = 24, 8; EASY = pickle.load(open(H + "/logs/easy.pkl", "rb")) if os.path.exists(H + "/logs/easy.pkl") else [g for g in D["train"] if one_colour(g)]
if WHO == "loader2": pickle.dump(EASY, open(H + "/logs/easy.pkl", "wb"))
def questions(n, start=0):
    class Got(list):
        def put(s, x, timeout=None): s.append(pickle.loads(x)); NOW[0] = start + len(s)
        def is_set(s): return len(s) >= n
    q = Got(); NOW[0] = start; t = time.time(); loader(100, q, q); return list(q), (time.time() - t) / n
def parts(b, name, i):
    q = b[name]; a, z = q["cu_seqlens"][i:i + 2].tolist(); return q["input_ids"][a:z].tolist()
def task(b, i):
    """everything of task i in a batch"""
    A = int(b["asks"][0]); cu = [0] + b["many"].cumsum(0).tolist(); s_ = slice(cu[A * i], cu[A * i + A]); return [parts(b, "alone", i), parts(b, "half", i), *(parts(b, "bare", A * i + j) for j in range(A)), *(b[k][s_].tolist() for k in ("marks", "y", "x2", "y2", "put")), b["table"][i].tolist()]
def pairs(ids):
    """a row of tokens -> its grids, two by two"""
    out, g, row = [], [], []
    for t in ids[1:]:
        if t < 10: row.append(t)
        else:
            if row: g.append(row); row = []
            if t in (IO, END): out.append(np.array(g, np.int8)); g = []
    return out
def same_task(g):
    """written anew, not choices.py's: colours named 0, 1, 2 .. as they come in reading order, the least of the eight turns"""
    out = []
    for q in range(4):
        for a in (np.rot90(g, q), np.fliplr(np.rot90(g, q))): d = {}; out.append((a.shape, tuple(d.setdefault(int(v), len(d)) for row in a for v in row)))
    return min(out)
if WHO == "loader2":
    a, ta = questions(40); c, tc = questions(20, 1500); pickle.dump((a, c), open(H + "/logs/loader2.pkl", "wb")); print("loader of gate2.py:", round(1000 * ta), "ms a batch in the first 1,000 updates,", round(1000 * tc), "ms after")
if WHO == "builder": pickle.dump(questions(40)[0], open(H + "/logs/loader_builder.pkl", "wb"))
if WHO == "loader3":
    import bank; from choices import ALL as EVERY; old = pickle.load(open(H + "/logs/loader2.pkl", "rb")); (a, ta), (c, tc) = questions(40), questions(20, 1500); print("loader of gate3.py:", round(1000 * ta), "ms a batch in the first 1,000 updates,", round(1000 * tc), "ms after")
    keep = [*range(8), *range(12, 20)]; n = 0
    for O, B in zip(old, (a, c)):
        for x, y in zip(O, B):
            assert len(y["asks"]) == 24 and (y["word"] >= 0).tolist() == [False] * 16 + [True] * 8 and (y["wanted"] >= 0).tolist() == [False] * 16 + [True] * 8
            for j, k in enumerate(keep): assert task(x, k) == task(y, j), "an ordinary question has changed"; n += 1
    print("ordinary questions the same as gate2.py's, token for token:", n, "of", n); PRACTICE = 0; z, _ = questions(40); same = lambda p, q: p.keys() == q.keys() and all(same(p[k], q[k]) if isinstance(p[k], dict) else torch.equal(p[k], q[k]) if torch.is_tensor(p[k]) else p[k] == q[k] for k in p); print("PRACTICE=0: batches the same as gate2.py's in every field:", sum(same(p, q) for p, q in zip(old[0], z)), "of 40"); PRACTICE = 8
    TWICE, ONE = 0, 0.0; z, _ = questions(40); print("TWICE=0, ONE=0: batches the same as the builder's in every field he had but the noted word:", sum(all(same(p[k], q[k]) if isinstance(p[k], dict) else torch.equal(p[k], q[k]) for k in p if k != "word") for p, q in zip(pickle.load(open(H + "/logs/loader_builder.pkl", "rb")), z)), "of 40"); TWICE, ONE = 1, .1
    exam = set()
    for g in [*[g for _, g in G["tasks"]], *D["held"], *Q["tasks"].values()]: exam |= {same_task(v) for x, y, _ in g for v in (x, y)}
    seen = collections.Counter(); deeds = collections.Counter(); bad = []; two = collections.Counter(); told_ = [0, 0]; twins = 0; turns = [lambda g: g, lambda g: np.rot90(g), lambda g: np.rot90(g, 2), lambda g: np.rot90(g, 3), lambda g: g[::-1], lambda g: np.rot90(g[::-1]), lambda g: np.rot90(g[::-1], 2), lambda g: np.rot90(g[::-1], 3)]
    def marks_of(v, z): c_ = cells(v, z); return np.zeros(v.g.shape, bool) if c_ is None else c_
    for b in [*a, *c]:
        cu = [0] + b["many"].cumsum(0).tolist(); shown_as = {}
        for i in range(16):      # the ordinary ones
            ha = pairs(parts(b, "half", i)); k = len(ha) // 2; al = pairs(parts(b, "alone", i)); gr = lambda x, y: int(y[x != y][0]) if (x != y).any() else np.bincount(y.ravel(), minlength=10).argmax(); its = {int(v) for j in range(k) for v in ha[2 * j][(ha[2 * j + 1] == ha[2 * j]) & (ha[2 * j] != gr(ha[2 * j], ha[2 * j + 1]))]}; s_ = slice(cu[2 * i], cu[2 * i + 2]); q_ = set(np.concatenate([al[2 * j].ravel() for j in (k, k + 1)])[b["marks"][s_].numpy()].tolist()); told_[0] += 1      # the ground is what the half paints over the rest (two colours may be equally common)
            if b["one"][i]: assert len(its) == 1 and {int(b["table"][i][v]) for v in q_} <= its and q_, "the told colour is not that of the marks"; told_[1] += 1
        assert not b["one"][16:].any() and b["mate"].tolist() == [*range(16), 17, 16, 19, 18, 21, 20, 23, 22]
        for i in range(16, 24):
            w = WORDS[int(b["word"][i])]; al, ha = pairs(parts(b, "alone", i)), pairs(parts(b, "half", i)); k = len(ha) // 2; shown = [(al[2 * j], al[2 * j + 1]) for j in range(k)]; asked = [(al[2 * j], al[2 * j + 1]) for j in range(k, k + 2)]; t = b["table"][i].numpy(); back = np.argsort(t[:10]); assert len(al) == 2 * (k + 2) + 1
            for j in range(k): assert (ha[2 * j] == shown[j][0]).all()
            gr = lambda x: np.bincount(x.ravel(), minlength=10).argmax(); M_ = [ha[2 * j + 1] == ha[2 * j] for j in range(k)]; M_ = [m_ & (x != gr(x)) for m_, (x, _) in zip(M_, shown)]; col3 = None
            for j, (x, y) in enumerate(asked):
                s_ = slice(cu[2 * i + j], cu[2 * i + j + 1]); assert (b["y"][s_].numpy() == y.ravel()).all(); M_.append(b["marks"][s_].numpy().reshape(x.shape)); u = b["put"][s_].numpy(); assert (b["x2"][s_].numpy()[~u] == x.ravel()[~u]).all() and not (u & M_[-1].ravel()).any(); twins += bool(u.any())
            P_ = [(back[x], back[y]) for x, y in shown] + asked      # all in the question's names
            for (x, y), m_ in zip(P_, M_): assert m_.any() and not (m_ & (x == gr(x))).any() and m_.sum() < (x != gr(x)).sum(), "not a real choice"; assert same_task(x) not in exam, "a picture of the exam"
            if w == "a colour": q_ = {int(v) for (x, _), m_ in zip(P_, M_) for v in x[m_]}; assert len(q_) == 1; col3 = q_.pop(); assert int(b["wanted"][i]) == t[col3] and col3 not in HC and t[col3] not in HC; assert all(((x == col3) == m_).all() for (x, _), m_ in zip(P_, M_)); assert {int(v) for j in range(k) for v in ha[2 * j][M_[j]]} == {int(b["wanted"][i])}
            else: assert int(b["wanted"][i]) == 10
            found = []
            for ti, tf in enumerate(turns):
                X = [(tf(x), tf(y), tf(m_)) for (x, y), m_ in zip(P_, M_)]; V_ = [ops.View(np.ascontiguousarray(x)) for x, _, _ in X]; rivals = [z for z in EVERY if all((marks_of(v, z) == m_).all() for v, (_, _, m_) in zip(V_[:k], X))]
                for z in ([f"cells|*|={col3}"] if col3 is not None else FORMS[w]):
                    if not all((marks_of(v, z) == m_).all() for v, (_, _, m_) in zip(V_, X)): continue
                    new_ = {int(v) for x, y, _ in X for v in y[x != y]}; ds = [("erase", ("erase", z))] + [(d, ("paint", z, pl, un, next(iter(new_)))) for d, pl, un in (("paint", "self", "over"), ("ray", "ray:h:until", "under"), ("ray", "ray:v:until", "under")) if len(new_) == 1]      # painting in the ground's colour is erasing
                    for d, op in ds:
                        if all((r_ := bank.result(v, op)) is not None and r_.shape == y.shape and (r_ == y).all() for v, (_, y, _) in zip(V_, X)): found.append((ti, z, d, {word(q) for q in rivals}))
            if not found: bad.append((w, i)); continue
            ok_ = [f for f in found if f[3] == {w}]; assert WORDS.index(w) not in SIDES or any(f[0] == 0 for f in found), 'not the word as shown'; assert ok_, ("another word marks the shown pictures alike", w, found); d = {f[2] for f in found}; d = {'erase'} if 'erase' in d else d; assert len(d) == 1 and not d & {P3["not_with"][w]}, (w, d); assert w not in LONE; seen[w] += 1; d = d.pop(); deeds[d] += 1; shown_as[i] = (w, d, frozenset(same_task(x) for x, _ in P_))
        for i in range(16, 24, 2):
            if i in shown_as and i + 1 in shown_as: (w1, d1, p1), (w2, d2, p2) = shown_as[i], shown_as[i + 1]; assert w1 == w2 and d1 != d2 and p1 != p2, (w1, w2, d1, d2); two['one word, two deeds, other pictures'] += 1; two['none of their pictures in common'] += not p1 & p2; two['a side'] += WORDS.index(w1) in SIDES
    assert HC == SHUT == set(); told_c = P3['colours']; z, _ = questions(40); q_ = collections.Counter(int(v) for b in z for v in b["wanted"] if 0 <= v < 10); SHUT = set(told_c); a2, _ = questions(40); q2 = collections.Counter(int(v) for b in a2 for v in b["wanted"] if 0 <= v < 10); HC = set(told_c); print("told colours, NAMES=held:", sorted(q2.items()), "| NAMES=all:", sorted(q_.items())); assert not set(q2) & HC and HC <= set(q_)
    print("the two of a choice:", dict(two), "| ordinary tasks", told_[0], "told their one colour, each the right one", told_[1]); print("practised tasks read back from the tokens and worked out anew:", sum(seen.values()), "right,", len(bad), "not |", dict(deeds), "| words", dict(seen), "| asked pictures with a pasted thing", twins, "of", 2 * sum(seen.values()))
if WHO == "draws":
    r = random.Random(7); t = time.time(); L = []
    while len(L) < 6000: L += practised(r); r.random()
    assert all(g.choice == h.choice and g.deed != h.deed and g.task != h.task and g.way == h.way for g, h in zip(L[::2], L[1::2]))
    t = time.time() - t; by = collections.defaultdict(collections.Counter); used = collections.defaultdict(set); [(by[WORDS[g.word]].update([g.deed]), used[WORDS[g.word]].add(g.task)) for g in L]; assert not set(by) & LONE and all(P3["not_with"][w] not in v for w, v in by.items())
    n = 0
    for g in L[:1500]:
        V_ = [ops.View(x) for x, _, _ in g[:g.k]]
        for z in REAL:
            if word(z) in LONE: assert not all((c := cells(v, z)) is not None and (c == w_).all() for v, (_, _, w_) in zip(V_, g)), "a held word marks the shown pictures alike"; n += 1
    print("held words tried on the shown pictures of 1,500 practised tasks:", n, "couples, none marks all of them alike; held words in the book:", sum(word(z) in LONE for z in P3["book"])); ch = collections.Counter(g.choice for g in L); print(f"{len(L)} practised tasks, {1000 * t / len(L):.2f} ms each | deeds", dict(collections.Counter(g.deed for g in L)), "| shown", dict(collections.Counter(g.k for g in L)), "| training tasks", len({g.task for g in L}), "| a choice", min(ch.values()), "to", max(ch.values()), "times")
    for w, v in sorted(by.items(), key=lambda x: -sum(x[1].values())): print(f"  {w:24s} {sum(v.values()):5d}  {dict(v)}  different training tasks {len(used[w])}")
