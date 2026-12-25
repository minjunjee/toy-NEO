"""Groups of tasks from the demonstrations only (rules of MARKS.md, part 2), checked on the training tasks against the hand-written programs."""
from common_counts import *
P = json.loads((HERE / "programs.json").read_text())
P["54d9e175"]["named"] = [1, 2, 3, 4, 6, 7, 8, 9]                       # by hand: 1 2 3 4 become 6 7 8 9; the free pair 0 and 5 ties with 0 and 4 in the automatic count


def common_colour(g): return collections.Counter(c for r in g for c in r).most_common(1)[0][0]


def demo_group(pairs):
    """"0", "0 told apart", "1", "2+" """
    new = float(np.median([len(of(p["output"]) - of(p["input"])) for p in pairs]))
    if new >= 1: return "1" if new < 2 else "2+"
    if all(shape(p["input"]) == shape(p["output"]) for p in pairs):
        put, gone = [], []
        for p in pairs:
            ch = [(a, b) for r, s in zip(p["input"], p["output"]) for a, b in zip(r, s) if a != b]; bg = {common_colour(p["input"])}
            put.append(frozenset(b for _, b in ch) - bg); gone.append(frozenset(a for a, _ in ch) - bg)
        many = max(len(of(p["input"]) - {common_colour(p["input"])}) for p in pairs) >= 2
        if many and any(len(set(v)) == 1 and v[0] for v in (put, gone)): return "0 told apart"
    return "0"


if __name__ == "__main__":
    L = json.loads(LISTS.read_text()); ev = evaluation()
    g = {t: demo_group(L["own"][t]) for t in L["own"]}
    named = lambda t: len(set(P[t]["named"]) - {P[t]["background"]})  # noqa: E731
    print("training tasks: group by demonstrations against colours named by the program, without the background")
    for k in ("0", "0 told apart", "1", "2+"):
        ts = [t for t in g if g[t] == k]; c = collections.Counter(min(named(t), 4) for t in ts); print(f"  {k:13} {len(ts):4} tasks; names none {c[0]}, one {c[1]}, two {c[2]}, three {c[3]}, four or more {c[4]}")
    e = collections.Counter(demo_group(v["train"]) for v in ev.values()); print("evaluation tasks:", dict(e))
