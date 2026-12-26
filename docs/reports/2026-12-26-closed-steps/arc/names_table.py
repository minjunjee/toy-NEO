import pickle, glob, os, sys, itertools, collections, numpy as np
H = os.path.dirname(os.path.abspath(__file__)); net = sys.argv[1]; T = {}
for f in glob.glob(f"{H}/logs/names_{net}_*.pkl"): T.update(pickle.load(open(f, "rb")))
L = [(k[0], n[0].split("|", 1)[1] if n[0][0] in "om" else n[0], n[1], v) for k, (n, v) in T.items()]; R = collections.defaultdict(list)
for a, b in itertools.combinations(L, 2):
    if a[0] == b[0]: continue                                             # never the same grids
    R["same choice" if a[1] == b[1] else "other choice", "same deed" if a[2] == b[2] else "other deed"].append((a[3][0] == b[3][0], a[3][1] == b[3][1]))
print(net, len(L), "hand-made tasks"); [print("  ", k, len(v), "pairs of tasks on other grids: same first code", round(100 * np.mean([x for x, _ in v]), 1), "% same second code", round(100 * np.mean([y for _, y in v]), 1), "%") for k, v in sorted(R.items())]
for place in (0, 1):
    c = collections.Counter(x[3][place] for x in L); print("  place", place + 1, "codes in use", len(c), "commonest", [(k, n, "erase %.0f%%" % (100 * np.mean([x[2][0] == "erase" for x in L if x[3][place] == k])), collections.Counter(x[1] for x in L if x[3][place] == k).most_common(3)) for k, n in c.most_common(5)])
