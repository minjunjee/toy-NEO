"""A second round for a library of library_bank.py: the first tries every pair only with the programs that look most like its own reading. Where one operation is read in several places far from each other, as without a codebook,
a place with fewer than three readings never enters, though one reading does the operation on all of its pairs (alike.py). Here every pair that is left is run with EVERY library program, and what is then left with every reading of a pair that
is left; a program enters as before, when it gives three new pairs or more, from three tasks. No names. run.sh <run> <GPU> library_more.py --out <folder>/<any name>      reads the library in <folder>, writes the longer one, then the counts of library_bank.py"""
from trained import *
from library_bank import Pairs
a = arguments(__doc__); t0 = time.time(); e = Run(a.run, 20000); s = Pairs(e); pool = s.turned(True, 8) + s.banked(True, 8); L = library(e.tag, a.out.parent, "library_bank"); clock = lambda: f"{time.time() - t0:.0f} s"  # noqa: E731
name = lambda o: group(o[1]) if o[0] == "simple" else "bank"; mine = [tuple(map(int, d)) for d in e.programs_of([{"input": x[1], "output": x[2]} for x in pool], short=False)]  # noqa: E731
W, X = (np.stack([e.look(d) for d in D]) for D in (L, mine)); near = np.argsort(-(X @ W.T), 1, kind="stable"); left = list(range(len(pool)))
for part in (slice(0, 8), slice(8, 40), slice(40, None)):
    ks = [(i, k) for i in left for k in near[i][part]]; gives = {i for (i, _), ok in zip(ks, e.check([(*pool[i][1:3], L[k]) for i, k in ks])[0]) if ok}; left = [i for i in left if i not in gives]; print("left", len(left), collections.Counter(name(pool[i][3]) for i in left), clock(), flush=True)
D = list(dict.fromkeys(mine[i] for i in left)); ks = [(c, i) for c in range(len(D)) for i in left]; does = collections.defaultdict(set)
for (c, i), ok in zip(ks, e.check([(*pool[i][1:3], D[c]) for c, i in ks])[0]):
    if ok: does[c].add(i)
new, rest = [], set(left)
while does:
    c = max(does, key=lambda c: len(does[c] & rest)); got = does.pop(c) & rest
    if len(got) < 3: break
    if len({pool[i][0] for i in got}) >= 3: new.append(D[c]); rest -= got; print("enters for", collections.Counter(str(pool[i][3][1] if pool[i][3][0] == "simple" else s.b.ops[pool[i][3][1]]) for i in got).most_common(2), flush=True)
lib = L + new; print("library", len(L), "+", len(new), "| pairs explained", {n: f"{np.mean([i not in rest for i, x in enumerate(pool) if name(x[3]) == n]):.0%}" for n in (*GROUPS, "bank")}, clock(), flush=True); save_programs(lib, a.out, "library_bank", e.tag)
