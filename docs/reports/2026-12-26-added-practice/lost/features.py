"""What each evaluation task looks like, from its demonstrations only (and the size of the question's input for the length of the sequence)."""
from core import *
R = json.loads((HERE / "rules.json").read_text())


def tokens(g): return len(g) * (len(g[0]) + 1)                                      # every cell and the end of every row (grid_to_tokens)
def within(small, big):
    a, b = np.array(small), np.array(big)
    if a.shape[0] > b.shape[0] or a.shape[1] > b.shape[1]: return False
    return bool((np.lib.stride_tricks.sliding_window_view(b, a.shape) == a).all((2, 3)).any())
def common(g): return collections.Counter(c for r in g for c in r).most_common(1)[0][0]
def one_to_one(a, b):
    if shape(a) != shape(b): return None
    f, g = {}, {}
    for r, s in zip(a, b):
        for p, q in zip(r, s):
            if f.setdefault(p, q) != q or g.setdefault(q, p) != p: return None
    return {p: q for p, q in f.items() if p != q}


def features(t):
    P = [(p["input"], p["output"]) for p in EV[t]["train"]]; size = lambda g: len(g) * len(g[0])  # noqa: E731
    same = all(shape(a) == shape(b) for a, b in P); f = {}
    f["tokens of the demonstrations and the question"] = 1 + sum(tokens(a) + tokens(b) for a, b in P) + np.mean([tokens(x) for x in EV[t]["test"]])
    f["cells of the largest grid shown"] = max(size(g) for p in P for g in p)
    f["cells of an output, mean"] = np.mean([size(b) for _, b in P])
    f["cells of an input, mean"] = np.mean([size(a) for a, _ in P])
    f["demonstrations"] = len(P)
    f["colours in all, mean of a pair"] = np.mean([len(of(a) | of(b)) for a, b in P])
    f["share of cells that change (same size only)"] = np.mean([np.mean(np.array(a) != np.array(b)) for a, b in P]) if same else np.nan
    b = {}
    b["sizes of input and output agree"] = same
    b["output smaller than input"] = all(size(o) < size(a) for a, o in P)
    b["output larger than input"] = all(size(o) > size(a) for a, o in P)
    b["a new colour in the output"] = np.median([len(of(o) - of(a)) for a, o in P]) >= 1
    b["output size the same in all demonstrations"] = len({shape(o) for _, o in P}) == 1
    b["two questions or more"] = len(EV[t]["test"]) > 1
    b["background not black"] = not all(common(a) == 0 for a, _ in P)
    b["one bank operation explains it"] = "alone" in R[t]
    b["one bank operation, then a practised turn or exchange"] = bool({"turn", "exchange"} & set(R[t]))
    r = [one_to_one(a, o) for a, o in P]; b["a renaming of colours"] = all(x for x in r)
    sym = lambda g: any(turned(g, k) == g for k in range(1, 8))  # noqa: E731
    b["every output looks the same after some turn or flip, not every input"] = all(sym(o) for _, o in P) and not all(sym(a) for a, _ in P)
    b["a turned copy of the input stands in the output"] = all(any(within(turned(a, k), o) for k in range(1, 8) if turned(a, k) != a) for a, o in P)
    b["output is a piece of the input, turned or not"] = not same and all(any(within(turned(o, k), a) for k in range(8)) for a, o in P)
    b["output is a turned piece of the input, not a straight one"] = not same and all(any(within(turned(o, k), a) for k in range(8)) for a, o in P) and not all(within(o, a) for a, o in P)
    names = ("one bank operation, then a practised turn or exchange", "a renaming of colours", "every output looks the same after some turn or flip, not every input", "a turned copy of the input stands in the output", "output is a turned piece of the input, not a straight one")
    b["any sign of a turn, flip, mirror or exchange (the five above)"] = any(b[n] for n in names)
    return f, {k: bool(v) for k, v in b.items()}


F = {t: features(t) for t in T}; NUM, YES = list(F[T[0]][0]), list(F[T[0]][1])
if __name__ == "__main__":
    for k in NUM: v = np.array([F[t][0][k] for t in T], float); print(f"{k:50} median {np.nanmedian(v):.1f}, thirds at {np.nanpercentile(v,33.3):.1f} and {np.nanpercentile(v,66.7):.1f}")
    for k in YES: ts = [t for t in T if F[t][1][k]]; print(f"{k:75} {len(ts):3} tasks", ts[:8])
