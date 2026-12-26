"""Lists of at most four pieces of the library that write a training task: found by running them, not by reading the solution. search.py <processes> <seconds a task> -> found_train.pkl"""
from places import *
import pickle, time, collections, numpy as np
from cut import *
L = pickle.load(open(HERE / "library.pkl", "rb")); CUT = pickle.load(open(HERE / "pieces.pkl", "rb"))["cut"]
SECONDS = float(sys.argv[2]) if len(sys.argv) > 2 else 60
def far(a, b):
    if len(a) != len(b) or len(a[0]) != len(b[0]): return 1 + .1 * (len(a) != len(b)) + .1 * (len(a[0]) != len(b[0])) + len({c for r in a for c in r} ^ {c for r in b for c in r}) * .02
    return sum(x != y for r, s in zip(a, b) for x, y in zip(r, s)) / (len(a) * len(a[0]))
def look(task):
    try: return look_(task)
    except BaseException as e: return task, 0, [], {"error": repr(e)}, 0, 0
def look_(task):
    start = time.time(); own = json.loads((ARC / f"{task}.json").read_text()); own = own["train"] + own["test"]
    own = sorted(([tup(p["input"]), tup(p["output"])] for p in own), key=lambda p: len(p[0]) * len(p[0][0])); X, Y = tuple(p[0] for p in own), tuple(p[1] for p in own)
    there = sorted({c for g in X + Y for r in g for c in r} - {0}); comes = sorted({c for g in Y for r in g for c in r} - {0})
    F = []                                                               # (group, colours, source, permutation or None, tasks of the group)
    mine = {s: L["member"][s] for s in CUT[task][3].values()}
    for s, g in [(g, g) for g in L["groups"]] + [(s, g) for s, g in mine.items() if s != g]:
        cs = L["colours"][s]
        if L["stat"][s][1] * 160 < 5 and s not in mine and s not in L["groups"]: continue
        if not cs or len(cs) > 3: F.append((g, cs, s, None)); continue
        ways = list(itertools.permutations(there, len(cs)))
        if len(ways) > 24: ways = [w for w in ways if set(w) & set(comes)][:24]
        F += [(g, w, s, None if w == cs else swap(list(zip(cs, w)))) for w in ways]
    order = lambda f: (f[2] not in mine, -len(L["tasks"][f[0]]), -L["stat"][f[2]][1])
    F.sort(key=order); dead = set(); slow = collections.Counter(); lim = .15
    def do(i, g):
        g_, w, s, to = F[i]
        if slow[s] >= 3: return None
        t0 = time.time(); y = run(s, g, lim) if to is None else under(s, g, to, lim)
        if time.time() - t0 > .1: slow[s] += 1
        return y
    out, seen, level, done = [], {X}, [(X, ())], {}
    for depth in range(1, 5):
        new = {}; stop = start + SECONDS * (.3, .75, .9, 1)[depth - 1]; full = True
        for st, path in level:
            if time.time() > stop: full = False; break
            for i in range(len(F)):
                y = do(i, st[0])
                if y is None or y == st[0] and all(do(i, g) == g for g in st[1:]): continue
                if y == Y[0]:
                    if all(do(i, g) == a for g, a in zip(st[1:], Y[1:])):
                        out.append(path + ((F[i][0], F[i][1], F[i][2]),)); continue
                if depth == 4: continue
                z = [y]
                for g in st[1:]:
                    y = do(i, g)
                    if y is None: break
                    z.append(y)
                z = tuple(z)
                if len(z) == len(st) and z not in seen and len({c for g in z for r in g for c in r}) > 1: seen.add(z); new[z] = path + ((F[i][0], F[i][1], F[i][2]),)
        done[depth] = full
        if len(new) > 2000 or depth >= 1:
            level = sorted(new.items(), key=lambda q: sum(far(a, b) for a, b in zip(q[0], Y)))
        if depth >= 2: level = level[:60]
        if not level: break
    # new grids of RE-ARC
    fresh = [(tup(p["input"]), tup(p["output"])) for p in new_pairs(task, 60)]; fresh = [p for p in fresh if len(p[0]) * len(p[0][0]) <= 400][-20:]; res = []
    for l in sorted(out, key=len)[:250]:
        ok = 0
        for a, b in fresh:
            for g, w, s, in l:
                cs = L["colours"][s]; a = run(s, a) if w == cs or not cs or len(cs) > 3 else under(s, a, swap(list(zip(cs, w))))
                if a is None: break
            ok += a == b
        res.append((l, ok))
    return task, len(F), res, done, len(fresh), time.time() - start
if __name__ == "__main__":
    out = {}; t0 = time.time(); order = sorted(TASKS); random.Random(1).shuffle(order)
    with multiprocessing.Pool(int(sys.argv[1])) as pool:
        for r in pool.imap_unordered(look, order[:int(sys.argv[3])] if len(sys.argv) > 3 else order):
            out[r[0]] = r[1:]
            if len(out) % 40 == 0 or len(sys.argv) > 3:
                print(len(out), "tasks", sum(bool(v[1]) for v in out.values()), "with a list", sum(any(len(l) > 1 for l, _ in v[1]) for v in out.values()), "with two or more", round(time.time() - t0), "s", flush=True); pickle.dump(out, open(HERE / "found_train.pkl", "wb"))
    pickle.dump(out, open(HERE / "found_train.pkl", "wb")); print("done", round(time.time() - t0))
