"""how_lost.py <checkpoint> <name>     HOW are the old abilities lost? Two operations every model of this project knows, an exchange of two colours and the quarter-turn-free turns (flip, half turn), one pair shown, on exam pictures:
is the whole answer right; how many cells does the network fill with 'empty', the token of marks; and is the answer right if 'empty' may not be written."""
from net import *
import random
from common import EMPTY_TOKEN_ID as EM
ck, NAME = sys.argv[1:3]; m, _ = load(ck); m.eval(); ex = Exam(m); z = np.load(HERE + "/made/exam.npz"); print(list(z.keys())[:12])
t = np.load(HERE + "/made/train.npz"); size = t["picture_size"].astype(int); at = np.concatenate(([0], np.cumsum(size.prod(1)))); flat = t["pictures"]; pic = lambda i: flat[at[i]: at[i + 1]].reshape(size[i])  # noqa: E731
r = random.Random(5); L = lambda g: [list(map(int, q)) for q in g]; qs = {"exchange": [], "half turn": [], "flip": []}  # noqa: E731
while len(qs["flip"]) < 200:
    i, j = r.sample(range(len(size)), 2); a, b = pic(i), pic(j)
    if a.size > 200 or b.size > 200: continue
    both = sorted(set(a.ravel()) & set(b.ravel()))
    if len(both) >= 2 and len(qs["exchange"]) < 200:
        p, q = r.sample(both, 2); e = np.arange(10); e[p], e[q] = q, p; qs["exchange"].append(([dict(input=L(a), output=L(e[a]))], dict(input=L(b), output=L(e[b]))))
    for n, f in (("half turn", lambda g: g[::-1, ::-1]), ("flip", lambda g: g[:, ::-1])):
        if (f(a) != a).any() and (f(b) != b).any() and len(qs[n]) < 200: qs[n].append(([dict(input=L(a), output=L(f(a)))], dict(input=L(b), output=L(f(b)))))
out = {}
for n, todo in qs.items():
    v = [dict(ask(*x), at=i) for i, x in enumerate(todo)]; ok, ok2, em, cells = 0, 0, 0, 0
    for g in ex.batches(v):
        o, cu = ex.forward(g); lg = o["logits"].float(); best = lg.argmax(-1).cpu(); lg[:, EM] = -1e9; best2 = lg.argmax(-1).cpu()
        for q, l in zip(g, cu):
            want = q["tokens"][q["sep"] + 1:]; s = slice(l + q["sep"], l + len(q["tokens"]) - 1); ok += bool((best[s] == want).all()); ok2 += bool((best2[s] == want).all()); c = want < 10; em += int((best[s][c] == EM).sum()); cells += int(c.sum())
    out[n] = {"right": round(100 * ok / len(v), 1), "right when 'empty' is forbidden": round(100 * ok2 / len(v), 1), "cells written as 'empty' %": round(100 * em / cells, 1), "questions": len(v)}
print(NAME, json.dumps(out)); json.dump(out, open(f"{HERE}/out/{NAME}.how_lost.json", "w"), indent=1)
