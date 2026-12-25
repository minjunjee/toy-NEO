"""How well could a perfect reader do on parts_test.json?  It knows all 277 choices and 117 acts in all 8 turned forms, sees what a question shows and answers with the likeliest grid.  ceilings.py <processes>
Also: what the asked marks are (the changed cells, everything that is not ground), so that a question that asks for less can be told apart."""
import collections, json, pickle, sys, time; sys.dont_write_bytecode = True; sys.argv = ["x", "made", sys.argv[1]]
import make_parts as mp
from make_parts import act, choose, turn, back, j
G = lambda g: tuple(tuple(-1 if v == "." else int(v) for v in r) for r in g)  # noqa: E731
def choice(i):
    q = Q[i]; shown = [(G(x), G(w)) for x, w in q["marks"]["choice"]]; x, d, _ = map(G, q["triples"]["asked"]); votes = collections.Counter()
    for p in mp.PARTS["choice"]:
        for t in range(8):
            if all((w := choose(p, turn(a, t))) is not None and back(w, t) == b for a, b in shown):
                w = choose(p, turn(x, t))
                if w is not None: votes[back(w, t)] += 1 / 8
    return votes[d] / sum(votes.values()) if votes[d] else 0.0, max(votes.values()) / sum(votes.values()) if votes else 0.0, bool(votes) and votes.most_common(1)[0][0] == d
def acts(i):
    q = Q[i]; shown = [tuple(map(G, t)) for t in q["triples"]["act"]]; x, d, y = map(G, q["triples"]["asked"]); votes = collections.Counter()
    for p in mp.PARTS["act"]:
        for t in range(8):
            if all((w := act(p, turn(a, t), turn(b, t))) is not None and back(w, t) == c for a, b, c in shown):
                w = act(p, turn(x, t), turn(d, t))
                if w is not None: votes[back(w, t)] += 1 / 8
    return votes[y] / sum(votes.values()) if votes[y] else 0.0, max(votes.values()) / sum(votes.values()) if votes else 0.0, bool(votes) and votes.most_common(1)[0][0] == y
def about(q):
    x, d, y = map(G, q["triples"]["asked"]); same = len(x) == len(y) and len(x[0]) == len(y[0]); g = collections.Counter(v for r in x for v in r).most_common(1)[0][0]
    return same and tuple(tuple(a if a != b else -1 for a, b in zip(r, s)) for r, s in zip(x, y)) == d, tuple(tuple(a if a != g else -1 for a in r) for r in x) == d
if __name__ == "__main__":
    T = json.load(open("made/parts_test.json")); Q = T["questions"]; mp.PARTS = pickle.load(open("made/parts.pkl", "rb")); j.start(mp.D, j.RE_ARC, None); t0 = time.time()
    with mp.pool() as p: C = p.map(choice, range(len(Q)), chunksize=4); A = p.map(acts, range(len(Q)), chunksize=4)
    mean = lambda v: round(100 * sum(v) / max(1, len(v)), 1)  # noqa: E731
    for g in dict.fromkeys(q["group"] for q in Q):
        I = [i for i, q in enumerate(Q) if q["group"] == g]; sc, sa = [i for i in I if Q[i]["choice_settled"]], [i for i in I if Q[i]["act_settled"]]; ab = [about(Q[i]) for i in I]
        print(f"{g}: questions {len(I)}, joinings {len({(Q[i]['choice'], Q[i]['act']) for i in I})}, classes of choices {len({Q[i]['classes'][0] for i in I})}, of acts {len({Q[i]['classes'][1] for i in I})} | likeliest answer right: choice {mean([C[i][2] for i in I])}, where settled {mean([C[i][2] for i in sc])} of {len(sc)}; act {mean([A[i][2] for i in I])}, where settled {mean([A[i][2] for i in sa])} of {len(sa)} | both settled {len(set(sc) & set(sa))} | own pairs settled {sum(Q[i]['own_settled'] for i in I)} | own pairs with one marking possible {sum(v for i in I for v in Q[i]['no_other_marks'])}, with one before the same act {sum(v for i in I for v in Q[i]['no_other_choice'])}, of {3 * len(I)} | asked marks are the changed cells {mean([a for a, _ in ab])}, everything not ground {mean([b for _, b in ab])} | act only paints {mean([Q[i]['act_only_paints'] for i in I])}", flush=True)
    print(round(time.time() - t0), "s")
