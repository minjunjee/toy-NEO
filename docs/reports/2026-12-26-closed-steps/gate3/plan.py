"""plan.py   (processor, half a minute, after choices.py)  What is practised and what is held out, by a rule written here before any training, and the questions of the new parts of the exam.  -> plan.json (to read), practice.pkl (for the loaders), exam3.pkl
HELD WORDS   A word is held out in all its forms. What a turn of the picture makes of a word goes with it: training shows every task turned, so "top" practised would be "leftmost" practised. A fifth of the 26 words that are no colour: 5.
             May be held: a group of words with 5 or more of the 402 held real tasks that only this group (of the words that are no colour) can name, and 8 or more of the 600 hand-made tasks of the exam. These groups in the order random.Random("gate3 held words") gives them;
             each is taken if with it the held words are 5 at most.
HELD COLOURS Two of the colours that alone name the choice of 4 or more of the 402 tasks, drawn by random.Random("gate3 held colours"). Training renames colours, so a colour is held out as a NAME: in a practised task that chooses by a colour neither the question nor the
             demonstrations call it one of the two. The ordinary tasks do choose by them, untold.
HELD DEEDS   For every practised group of words (top, bottom, leftmost, rightmost are one, since training turns the tasks) one of erase | paint the thing itself | rays: the groups in the order random.Random("gate3 held deeds") gives them, the three deeds in turn.
             Never practised with a word of this group in any of its forms.
A choice is practised if it has 80 training tasks or more; at most 1,000 a choice are written down (3,000 updates draw a choice about 450 times)."""
import sys, os, pickle, random, collections, json, numpy as np
sys.dont_write_bytecode = True; H = os.path.dirname(os.path.abspath(__file__)); C = H + "/../../final/arc"; sys.path.insert(0, H); from choices import word, tells, REAL
import itertools
DEEDS = ("erase", "paint", "ray"); LEAST, MOST, NEWEST = 80, 1000, 45
def group(w): return "outermost" if w[2:] in ("top", "bottom", "leftmost", "rightmost") else w
def pieces(e): s, use, riv, _, marks, ray = e[1:]; return e[0], tuple(use), riv, b"".join(m.tobytes() for m in marks), *(ray[d] and b"".join(m.tobytes() for m in ray[d]) for d in "hv")      # as Practised.of in gate3.py reads it
def allows(p, deed): return deed != "ray" or bool(p[4] or p[5])
def orders(n, riv):
    """3 shown and 1 asked, as in the exam"""
    return [(*a, b) for a in itertools.combinations(range(n), 3) for b in range(n) if b not in a and tells(sum(1 << i for i in a), 1 << b, riv)]
if __name__ == "__main__":
    A = pickle.load(open(H + "/choices.pkl", "rb")); G = pickle.load(open(C + "/gate_held.pkl", "rb")); Q = pickle.load(open(C + "/squares.pkl", "rb")); plain = [{word(s) for s in f if "=" not in s} for f in G["fit"]]; bare = [int(f[0].split("=")[1]) for f in G["fit"] if all("=" in s for s in f)]
    keys = sorted(Q["tasks"], key=str); random.Random(1).shuffle(keys); hand = collections.Counter(group(word(Q["names"][k][0])) for k in keys[:600]); words = sorted({word(s) for s in REAL} - {"a colour"}); groups = sorted({group(w) for w in words}); fifth = round(len(words) / 5)
    real = {g: sum(bool(p) and all(group(w) == g for w in p) for p in plain) for g in groups}; may = [g for g in groups if real[g] >= 5 and hand[g] >= 8]; order = random.Random("gate3 held words").sample(may, len(may)); held = []
    for g in order: more = [w for w in words if group(w) == g]; held += more if len(held) + len(more) <= fifth else []
    ten = sorted(c for c in range(10) if bare.count(c) >= 4); colours = sorted(random.Random("gate3 held colours").sample(ten, 2)); by = collections.defaultdict(list); [by[e[1]].append(e) for e in A["train"]]
    choices = [s for s in REAL if word(s) not in held and len(by[s]) >= LEAST]; few = [s for s in REAL if word(s) not in held and len(by[s]) < LEAST]; W = sorted({word(s) for s in choices}); gs = sorted({group(w) for w in W}); mixed = random.Random("gate3 held deeds").sample(gs, len(gs)); not_with = {w: DEEDS[mixed.index(group(w)) % 3] for w in W}
    r = random.Random("gate3 which tasks"); book = {s: [pieces(e) for e in r.sample(by[s], min(MOST, len(by[s])))] for s in choices}; pool = {(s, d): [i for i, p in enumerate(book[s]) if allows(p, d)] for s in choices for d in DEEDS if d != not_with[word(s)]}
    pickle.dump(dict(book=book, pool=pool, choices=choices, held=held, colours=colours, not_with=not_with, words=[*W, *held]), open(H + "/practice.pkl", "wb"))
    # the exam: tasks on pictures of held tasks for every word, practised and held, the forms in turn; the deed in turn practised, practised, held out (all three for held words). Colours and turn as they are
    new = collections.defaultdict(lambda: collections.defaultdict(list)); r = random.Random("gate3 new pictures")
    for e in A["new"]:
        o = orders(len(e[2]), e[3])
        if o and (word(e[1]) in held or e[1] in choices): new[word(e[1])][e[1]].append((e[1], pieces(e), r.choice(o)))
    exam = {}
    for w, F in sorted(new.items()):
        for v in F.values(): r.shuffle(v)
        turn = [v[i] for i in range(max(map(len, F.values()))) for _, v in sorted(F.items()) if i < len(v)]; used = set(); mine = []; ds = [d for d in DEEDS if d != not_with.get(w)] + [d for d in DEEDS if d == not_with.get(w)]
        for s, p, o in turn:
            d = ds[len(mine) % 3]
            if (p[0], o) not in used and allows(p, d): used.add((p[0], o)); mine.append((s, p, o, d))
            if len(mine) == NEWEST: break
        exam[w] = mine
    pickle.dump(dict(tasks=exam, pictures=A["pictures"]), open(H + "/exam3.pkl", "wb"))
    say = {"held words": held, "held colours": colours, "never practised with": not_with, "groups that may be held, in the order drawn, with their real and hand-made tasks": [(g, real[g], hand[g]) for g in order], "colours that may be held": ten, "too few training tasks to practise": {s: len(by[s]) for s in few},
           "practised choices": {s: {"training tasks": len(by[s]), "written": len(book[s]), **{d: len(pool[s, d]) for d in DEEDS if (s, d) in pool}} for s in choices}, "new pictures, tasks of the exam": {w: len(v) for w, v in exam.items()}}
    json.dump(say, open(H + "/plan.json", "w"), indent=1); print(json.dumps(say, indent=1))
