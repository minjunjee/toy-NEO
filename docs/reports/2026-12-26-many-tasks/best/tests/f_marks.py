"""CPU, some minutes. python -B f_marks.py <tree>: do the two old marks about what is never practised still mean anything for this run? Counted over the 100,149 tasks of many.txt, with the operations of the practice itself (bank.py, bank_practice.py):
  held-out kinds     tasks of which every pair is what one operation of a kind of HELD_OUT makes of the input, and how often such a question comes in 330 epochs
  held-out colours   tasks of which every pair is one operation of the four kinds of HELD_COLOURS, and in how many of their questions the network sees the paint in one of the two colours that the practice never paints for that kind"""
import sys, multiprocessing as mp, collections, types; sys.dont_write_bytecode = True
import harness as H
tree = sys.argv[1]; H.switches(**H.further(4000)); sys.path.insert(0, tree + "/src")
import torch, numpy as np, more_tasks as M, ops, bank, bank_practice as BP; torch.set_num_threads(1)
like = types.SimpleNamespace(attention_pattern="pair_group", pair_identity_vertices=0, include_outputs=True, spliced=0.0, iterations=6); d = M.More(like, questions=4000, updates=120, seed=42); p = BP.practice(); B = p.bank
away = [(k, i) for k in BP.HELD_OUT for i in p.every[k]]; painted = [(k, i) for k in BP.HELD_COLOURS for i in p.every[k]]; pairs = lambda t: [tuple(np.asarray(g, np.int8) for g in d.pool.pair(t, n).values()) for n in range(int(d.pool.many[t]))]
def fits(view, y, op):
    g = bank.result(view, op); return g is not None and g.shape == y.shape and (g == y).all()
def look(t):
    """[(kind, painted colour or None)] of the operations that explain every pair of the task"""
    ps = pairs(t); x, y = ps[0]; new = np.unique(y[x != y]) if x.shape == y.shape else (); cand = [(k, i) for k, i in away + painted if not (isinstance(B.ops[i][-1], int) and k[0] == "paint") or len(new) == 1 and new[0] == B.ops[i][-1]]
    if any((a.shape == b.shape and (a == b).all()) for a, b in ps): return t, []
    views = {}
    def all_fit(i):
        for n, (a, b) in enumerate(ps):
            if n not in views: views[n] = ops.View(a)
            if not fits(views[n], b, B.ops[i]): return False
        return True
    return t, [(k, B.ops[i][-1] if k in BP.HELD_COLOURS else None) for k, i in cand if all_fit(i)]
if __name__ == "__main__":
    print("operations of the held-out kinds:", {k: len(p.every[k]) for k in BP.HELD_OUT}, "| of the kinds with held-out colours:", {k: (len(p.every[k]), "never in", BP.HELD_COLOURS[k]) for k in BP.HELD_COLOURS}, flush=True)
    ok = tried = 0
    for k, i in away + painted:                                                # control: the operation on grids of the bank is found again
        for g in B.where[i][:2]: a, b = B.pair(int(g), i); tried += 1; ok += fits(ops.View(a), b, B.ops[i])
    print(f"control: {ok} of {tried} pairs of the bank are explained by their operation", flush=True)
    with mp.Pool(8) as pool: got = dict(pool.imap_unordered(look, range(len(d.pool)), chunksize=200))
    last = {int(t): n for n, t in enumerate(d.order(13))}; times = {t: 13 + (last[t] < 4000 * 330 - 13 * len(d.pool)) for t, v in got.items() if v}
    for k in BP.HELD_OUT: ts = [t for t, v in got.items() if any(x == k for x, _ in v)]; print(f"held-out kind {k}: {len(ts)} tasks, {sum(times[t] for t in ts)} questions in 330 epochs, for instance {[d.pool.ids[t] for t in sorted(ts)[:4]]}", flush=True)
    everything = {t for t, v in got.items() if any(k in BP.HELD_OUT for k, _ in v)}; print("all five held-out kinds:", len(everything), "tasks", sum(times[t] for t in everything), "questions")
    whole = [0, 0, 0]
    for k in BP.HELD_COLOURS:
        ts = {t: next(c for x, c in v if x == k) for t, v in got.items() if any(x == k for x, _ in v)}; asked = seen = 0
        for t, c in ts.items():
            for visit in range(times[t]): d._pairs = {}; ex = d.question(t, visit); m, _ = d.colours(ex); asked += 1; seen += int(m[c]) in BP.HELD_COLOURS[k]
        whole = [whole[0] + len(ts), whole[1] + asked, whole[2] + seen]; print(f"kind with held-out colours {k}: {len(ts)} tasks, {asked} questions, of these painted in a held-out colour as the network sees it: {seen} ({100 * seen / max(asked, 1):.1f}%)", flush=True)
    print("all four kinds:", whole)
