"""Three counts. (1) different marks among the 102 choices on one picture, and choices that are the same thing twice; (2) the 1,148 kept-back joinings: is there anything about the PAIRING that a question could show?
(3) how often the asked act question shows the marks of a choice that was practised with that act."""
import pickle, sys, collections, statistics as st
R = pickle.load(open(sys.argv[1], "rb")); of, J = R["of"], R["J"]
g = collections.defaultdict(list); [g[v[0, None]].append(n) for n, v in of["choice"].items() if v[0, None]]
print("choices", len(of["choice"]), "different on 60 pictures", len(g) + sum(v[0, None] is None for v in of["choice"].values()), "groups", [v for v in g.values() if len(v) > 1])
