"""CPU. The ARC training tasks that two halves of A can write (reach.py): 12 of the task's own RE-ARC pairs with the marks in between, and for every half that is needed 16 pairs on training pictures of OTHER tasks, of which one will be the half's fixed program.   -> made/arc.pkl"""
import reach as r, ast, json, pickle, random, sys
import numpy as np
j = r.j; r.setup(r.D, j.RE_ARC, None); t = np.load("made/train.npz"); size = t["picture_size"].astype(int); at = np.concatenate(([0], np.cumsum(size.prod(1)))); names = json.load(open("made/arms.json"))["tasks"]; task = [names[i] for i in t["picture_task"]]; flat = t["pictures"]
pic = lambda i: tuple(tuple(int(v) for v in q) for q in flat[at[i]: at[i + 1]].reshape(size[i]))  # noqa: E731
e14 = lambda g: [[14 if v == -1 else int(v) for v in q] for q in g]; ls = lambda g: [list(map(int, q)) for q in g]  # noqa: E731
Y = {n: [tuple(map(ast.literal_eval, [str(x) for x in ast.literal_eval(v)])) for v in vs] for n, w, vs in json.load(open("made/reach.json"))["reach"] if w == "A" and vs}; H, T = {}, {}
rng0 = random.Random("order"); order = list(range(len(size))); rng0.shuffle(order)
def users(side, n): return set(r.PT[side][n[1]]["tasks"]) if n[0] == "part" else set()
def material(side, n, avoid):
    got, seen = [], set(); rr = random.Random(f"{side} {n}")
    cs = [("part", i) for i in r.SETS["A"]["choice"]]
    for i in order:
        if task[i] in seen or task[i] in users(side, n) or task[i] in avoid: continue
        x = pic(i)
        if side == "choice":
            w = r.ch(n, x)
            if w is None or w == x: continue
            row = [ls(x), e14(w)]
        else:
            w = r.ch(rr.choice(cs), x)
            if w is None or w == x: continue
            y = r.ac(n, x, w)
            if y is None or y in (x, w) or len(y) * len(y[0]) > 200: continue
            row = [ls(x), e14(w), ls(y)]
        got.append(row); seen.add(task[i])
        if len(got) == 16: break
    return got
for n, v in Y.items():
    ps = r.own(n, 12, 250); keep = []
    for c, b in v[:4]: keep.append((c, b, [[ls(x), e14(r.ch(c, x)), ls(y)] for x, y in ps]))
    T[n] = keep
    for c, b, _ in keep:
        for side, h in (("choice", c), ("act", b)):
            if (side, h) not in H: H[side, h] = material(side, h, set(Y))                              # never a picture of one of these tasks
pickle.dump(dict(tasks=T, halves=H), open("made/arc.pkl", "wb")); print(len(T), "tasks", len(H), "halves", {k: len(v) for k, v in H.items()}, {n: len(v[0][2]) for n, v in T.items()})
