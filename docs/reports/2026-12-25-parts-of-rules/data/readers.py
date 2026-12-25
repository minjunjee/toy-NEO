"""Readers that know every part of the library, on pairings never met. One question a family (two with --, see main). See joined_tasks_limits.read for `own` and `told`."""
import collections, itertools, json, random, sys
from multiprocessing import Pool
import joined_tasks as j, joined_tasks_limits as l
from cuts_read import D
FAM = []


def job(a):
    number, q = a; rng = random.Random(f"{number} {q}"); notes, tasks = FAM[number]; P = l.everything(); kind = lambda s, n: P[s][n][0]
    (x, y), *own = rng.sample(tasks[0], 5); left = None; out = {}
    for n, pair in enumerate(own):
        left = l.fitting(pair, P, False, left)
        if n in (0, 1): out[f"{n+1} own pair"] = l.answer(x, left, P) == y
    out["4 own pairs"] = l.answer(x, left, P) == y
    sets = [l.fitting(rng.choice(t), P, True) for t in tasks[1:5]]
    def cand(front, back):
        f = {f for f, _ in sets[front[0]]} & {f for f, _ in sets[front[1]]}; b = {b for _, b in sets[back[0]]} & {b for _, b in sets[back[1]]} - {"drawn"}
        return {(p, r) for p in f for r in b if kind("front", p) == kind("back", r)}
    pick = lambda s: set(rng.sample(sorted(s), min(400, len(s))))
    told = cand((0, 1), (2, 3)); out["four sources, told which"] = l.answer(x, pick(told), P) == y; out["programs left, told"] = len(told)
    votes = collections.Counter(); many = 0
    for f in itertools.combinations(range(4), 2):
        c = cand(f, tuple(i for i in range(4) if i not in f)); many += len(c)
        got = collections.Counter()
        for p, r in pick(c):
            v = j.run(P["front"][p][1], x, seconds=.1); w = None if v is None else j.run(P["back"][r][1], x, v, seconds=.1)
            if w is not None: got[w] += 1
        for w, m in got.items(): votes[w] += m / sum(got.values())               # every way to share out the four pairs weighs the same
    out["four sources, not told"] = bool(votes) and votes.most_common(1)[0][0] == y; out["programs left, not told"] = many
    out["answers left, not told"] = len(votes)
    fronts = {f for f, _ in sets[0]} & {f for f, _ in sets[1]}; backs = {b for _, b in sets[2]} & {b for _, b in sets[3]} - {"drawn"}
    out["front sources alone"] = l.answer(x, pick({(f, b) for f in fronts for b in P["back"] if kind("front", f) == kind("back", b)}), P) == y
    out["back sources alone"] = l.answer(x, pick({(f, b) for f in P["front"] for b in backs if kind("front", f) == kind("back", b)}), P) == y
    return out


if __name__ == "__main__":
    FAM.extend(j.families_of(sorted((D / "given/test").glob("pairing_never_met_*[0-9].npz"))))
    jobs = [(n, q) for q in range(int(sys.argv[2])) for n in range(len(FAM))]
    with Pool(int(sys.argv[1]), j.start, (D / "given", j.RE_ARC, None)) as p: R = list(p.imap_unordered(job, jobs))
    json.dump(R, open(D / "readers.json", "w")); n = len(R); print("families", len(FAM), "questions", n)
    for k in R[0]:
        v = sorted(r[k] for r in R); print(f"{k:28}", f"{100*sum(v)/n:.1f}% ({sum(v)}/{n})" if isinstance(v[0], bool) else f"median {v[n//2]}, 90% {v[9*n//10]}")
    s = sum(r["4 own pairs"] and r["four sources, told which"] for r in R); print("told, of those right from own:", s, "/", sum(r["4 own pairs"] for r in R))
    s = sum(r["4 own pairs"] and r["four sources, not told"] for r in R); print("not told, of those right from own:", s, "/", sum(r["4 own pairs"] for r in R))
