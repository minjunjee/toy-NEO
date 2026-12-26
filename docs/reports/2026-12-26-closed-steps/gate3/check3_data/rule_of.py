"""rule_of.py   Does the choice or the deed hang on the training task's own rule? And deeds of the hand-made tasks as gate3.py sorts them; what other pictures with a cut border are"""
import pickle, os, collections, numpy as np, random, sys
A = os.path.dirname(os.path.abspath(__file__)); G3 = A + "/../gate3"; F = A + "/../../final/arc"; D = [g for _, g in pickle.load(open(F + "/data.pkl", "rb"))["train"]]; left = set(pickle.load(open(G3 + "/choices.pkl", "rb"))["left_out"]); P3 = pickle.load(open(G3 + "/practice.pkl", "rb"))
N = [n for f in ("103", "1101", "2104", "3105") for ns in pickle.load(open(f"{A}/out/gate3_{f}_p8.pkl", "rb"))[1] for n in ns]; print(len(N), "practised tasks, from left out training tasks:", sum(n[3] in left for n in N))
by = collections.defaultdict(list); ans = 0; notmine = 0
for w, s, d, t, k, c, P in N:
    own = []
    for x, y, m in P:
        q = [p for p in D[t] if p[0].shape == x.shape and (p[0] == x).all()]; notmine += not q; own.append(any((p[2] == m).all() for p in q)); 
    by[d].append(all(own)); ans += all(any((p[1] == y).all() for p in D[t] if p[0].shape == x.shape and (p[0] == x).all()) for x, y, m in P)
print("pictures that are not of the noted training task:", notmine, "| marks are also the training task's own marks on all pictures, by deed:", {d: (len(v), round(100 * np.mean(v), 1)) for d, v in by.items()}, "| whole practised task is the training task itself:", ans)
W = sorted({n[1] for n in N}); chi = 0; df = 0
for s in W:
    v = collections.Counter(n[2] for n in N if n[1] == s); e = sum(v.values()) / 2; chi += sum((v[d] - e) ** 2 / e for d in ("erase", "paint", "ray") if d != P3["not_with"][next(n[0] for n in N if n[1] == s)]); df += 1
print("the two deeds of a choice equally often: chi2", round(chi, 1), "with", df, "degrees of freedom; choices", len(W), "each", min(collections.Counter(n[1] for n in N).values()), "to", max(collections.Counter(n[1] for n in N).values()))
Q = pickle.load(open(F + "/squares.pkl", "rb")); keys = sorted(Q["tasks"], key=str); random.Random(1).shuffle(keys); keys = keys[:600]; word = lambda s: "a colour" if "=" in s else s.split("|", 1)[1] if s[0] in "om" else s  # noqa: E731
L = [(word(a), "erase" if d[0] == "erase" else "ray" if "ray" in d[1] else "paint", d) for a, d in (Q["names"][k] for k in keys)]; print("hand-made tasks, deed as gate3.py sorts it:", collections.Counter(x[1] for x in L), "| the real place painted:", collections.Counter(x[2][1] if x[2][0] == "paint" else "erase" for x in L))
z = [x for x in L if x[0] not in P3["held"] and P3["not_with"].get(x[0]) != x[1]]; print('counted as "deed practised with the word":', len(z), "of these painted in holes or round the thing, never practised with any word:", sum(x[2][0] == "paint" and x[2][1] in ("holes", "out8") for x in z)); z = [x for x in L if P3["not_with"].get(x[0]) == x[1]]; print('counted as "deed never practised with it":', len(z), "of these in holes or round it", sum(x[2][0] == "paint" and x[2][1] in ("holes", "out8") for x in z))
