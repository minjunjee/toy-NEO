"""table.py <processes>   what every piece of the plan and every half of the finished trials draws on RE-ARC pictures that no trial and no run of halves was trained on (nor turned or recoloured ones). -> out/table.pkl"""
import pickle, random, sys, time
from multiprocessing import Pool
import numpy as np
import pieces as P
from pieces import M, S
import json
J = json.load(open(S + "/shared_halves/made/arms.json")); LIB = J["parts"]
def body(q, act):
    s = dict(M.NS); L = q["text"].strip().split("\n"); exec(f"def part(I{', v0' if act else ''}):\n" + "".join("    " + l + "\n" for l in L) + f"    return {L[-1].split(' = ')[0]}", s); return s["part"]
LC, LA = [body(q, False) for q in LIB["choice"]], [body(q, True) for q in LIB["act"]]
def lib_choose(i, x): return M.marks(x, M.run(LC[i], x, sec=0.2), LIB["choice"][i]["kind"])
def lib_act(b, x, w):
    y = M.run(LA[b], x, M.value(w, LIB["act"][b]["kind"]), sec=0.2); return y if M.legal(y) and y != x and y != w else None
def canon(g):
    best = None
    for w in range(8):
        h = M.turn(g, w); seen = {}; k = (len(h), len(h[0]), tuple(seen.setdefault(v, len(seen)) for r in h for v in r)); best = k if best is None or k < best else best
    return best
def load(t): return t, [x for x, _ in M.pictures(t) if 9 <= len(x) * len(x[0]) <= 150 and min(len(x), len(x[0])) > 2 and len({v for r in x for v in r}) > 1]
def row(q):
    t, x = q; loose = [P.choose(i, x, False) for i in range(len(P.C))]; of = [P.choose(i, x) for i in range(len(P.C))]; ms = list(dict.fromkeys(w for w in of if w))
    return dict(task=t, x=x, loose=loose, of=of, lib=[lib_choose(i, x) for i in range(len(LC))], after={w: ([P.act(b, x, w) for b in range(len(P.A))], [lib_act(b, x, w) for b in range(len(LA))]) for w in ms})
if __name__ == "__main__":
    T0 = time.time(); old = set()
    for f in ("train", "exam"):
        t = np.load(f"{S}/shared_halves/made/{f}.npz"); s = t["picture_size"].astype(int); a = np.concatenate(([0], np.cumsum(s.prod(1)))); fl = t["pictures"]; old |= {canon(tuple(map(tuple, fl[a[i]:a[i + 1]].reshape(s[i]).tolist()))) for i in range(len(s))}
    print("pictures of the trials", len(old), round(time.time() - T0), "s", flush=True); todo = []
    with Pool(int(sys.argv[1])) as p:
        for t, v in p.imap(load, sorted(M.PROG), chunksize=2):
            random.Random("pieces " + t).shuffle(v); got = 0
            for x in v[:300]:
                k = canon(x)
                if k in old: continue
                old.add(k); todo.append((t, x)); got += 1
                if got == 14: break
        print("new pictures", len(todo), "of", len({t for t, _ in todo}), "tasks", round(time.time() - T0), "s", flush=True)
        T = p.map(row, todo, chunksize=4)
    pickle.dump(T, open(P.HERE + "/out/table.pkl", "wb")); print("done", len(T), round(time.time() - T0), "s")
