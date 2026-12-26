"""Puts pieces together that act the same on foreign grids -> library.pkl. Two pieces are one when, on the probes where both give a grid and at least one of them changes it (ten or more), they agree on nine in ten,
and both are defined on at least half of the probes where either is. Colours 1..9 that a piece names are parameters (put to 3, 6, 8 in every order)."""
from places import *
import pickle, collections, numpy as np
from cut import *
if __name__ == "__main__":
    P = pickle.load(open(HERE / "pieces.pkl", "rb")); acts, cut = P["acts"], P["cut"]; x = np.array([h(g) for g in P["probes"]])
    of = collections.defaultdict(set)
    for t, (_, last, n, p) in cut.items():
        for (a, b), s in p.items(): of[s].add(t)
    srcs = sorted(acts, key=lambda s: (-len(of[s]), s.count("\n"), len(s))); rows = {s: acts[s][1] for s in srcs}
    stat = {}
    for s in srcs:
        r = rows[s][0]; stat[s] = ((r > 0).mean(), ((r > 0) & (r != x)).mean())      # defined; defined and something changed
    leaders, member = [], {}
    for s in srcs:
        hit = None
        if stat[s][1] * len(x) >= 5:
            for L in leaders:
                if len(acts[L][0]) != len(acts[s][0]): continue
                for r in rows[s]:
                    q = rows[L][0]; both, either = (q > 0) & (r > 0), (q > 0) | (r > 0); some = both & ((q != x) | (r != x))
                    if some.sum() >= 10 and both.sum() >= .5 * either.sum() and (q == r)[some].mean() >= .9: hit = L; break
                if hit: break
        if hit is None: leaders.append(s); hit = s
        member[s] = hit
    groups = collections.defaultdict(list)
    for s, L in member.items(): groups[L].append(s)
    tasks = {L: set().union(*(of[s] for s in g)) for L, g in groups.items()}
    print(len(srcs), "texts,", len(groups), "groups;", sum(len(t) >= 2 for t in tasks.values()), "in two tasks or more")
    print("pieces that name colours", sum(len(acts[s][0]) > 0 for s in srcs), "; change something on fewer than 5 of", len(x), "probes:", sum(stat[s][1] * len(x) < 5 for s in srcs))
    pickle.dump({"member": member, "groups": dict(groups), "tasks": tasks, "stat": stat, "colours": {s: acts[s][0] for s in srcs}}, open(HERE / "library.pkl", "wb"))
    # --- as cut: the verifier's own chain, every step a closed piece
    group = lambda s: member[s]; support = tasks
    def lists(t, most, ok):
        """lists of at most `most` closed pieces from input to answer, every one with ok(group); by depth first search"""
        grids, last, n, p = cut[t]; out = []
        def go(a, l):
            if a == last: out.append(l); return
            if len(l) == most: return
            for (c, b), s in p.items():
                if c == a and ok(member[s], t): go(b, l + (member[s],))
        go("I", ()); return out
    for most in (1, 2, 3, 4, 9):
        every = {t: lists(t, most, lambda g, t: True) for t in cut}
        some = {t: l for t in cut if (l := lists(t, most, lambda g, t: len(support[g]) >= 2))}
        part = [t for t in cut if any(any(len(support[g]) >= 2 for g in l) for l in every[t])]
        cutn = sum(any(len(l) >= 2 for l in v) for v in every.values())
        # keep only pieces that two of these tasks really use, until nothing changes
        keep = dict(some)
        while True:
            used = collections.Counter(g for t, ls in keep.items() for g in set().union(*map(set, ls)))
            new = {t: [l for l in ls if all(used[g] >= 2 for g in l)] for t, ls in keep.items()}; new = {t: l for t, l in new.items() if l}
            if new == keep: break
            keep = new
        # greedy: fewest pieces for most tasks
        have, curve, left = set(), [], {t: [set(l) for l in ls] for t, ls in keep.items()}
        while left:
            gain = collections.Counter()
            cand = {frozenset(l - have) for ls in left.values() for l in ls}
            best = max(cand, key=lambda c: (sum(any(l <= have | c for l in ls) for ls in left.values()) / max(1, len(c)), -len(c)))
            have |= best; left = {t: ls for t, ls in left.items() if not any(l <= have for l in ls)}; curve.append((len(have), len(keep) - len(left)))
        print(f"as cut, at most {most} steps: {cutn} tasks come apart into two closed steps or more; every step stands in another task too: {len(some)}; the same, settled: {len(keep)} with {len(have)} operations; at least one shared step: {len(part)}; curve {curve[::max(1, len(curve) // 12)]}")
