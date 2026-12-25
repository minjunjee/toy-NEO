"""Why one code for each exchange in the base setting? The vectors before a code is chosen, for the 45 exchanges, at every place, at every kept checkpoint."""
from mine import *
import mdl_primitives as P
sys.path.append("/data/minjun_dev/toy-NEO/arc/external/mdlARC_neo_spliced/src")
import output_rules as rules
PAIRS = list(itertools.combinations(range(10), 2)); area = lambda g: len(g) * len(g[0])
def ask():
    pool = [(t, g) for t in TASKS for q in OWN[t] for g in (q["input"], q["output"]) if 9 <= area(g) <= 150]; random.Random(7).shuffle(pool); a, k = [], []
    for ab in PAIRS:
        used = set()
        for t, g in pool:
            if t in used or not set(ab) <= of(g): continue
            used.add(t); a.append(dict(input=g, output=rules.carried_out(("exchange", *ab), g))); k.append(ab)
            if len(used) == 32: break
    return a, k
a, k = ask(); X = np.zeros((45, 10))
for i, ab in enumerate(PAIRS): X[i, list(ab)] = 1
at = {ab: i for i, ab in enumerate(PAIRS)}; idx = np.array([at[x] for x in k]); out = {}
for ck in sys.argv[2:] or ["tiny.pt"]:
    r = Mine(sys.argv[1], ck); codes, vec = r.raw(a); book = r.net.codes.numpy(); rows = []
    for p in range(6):
        c, v = codes[:, p], vec[:, p]; top = [collections.Counter(c[idx == i]).most_common(1)[0] for i in range(45)]; commonest = [int(t[0]) for t in top]; share = np.mean([t[1] / (idx == i).sum() for i, t in enumerate(top)])
        M = np.stack([v[idx == i].mean(0) for i in range(45)]); C = M - M.mean(0)
        full = 1 - ((C - X @ np.linalg.lstsq(X, C, rcond=None)[0]) ** 2).sum() / (C ** 2).sum()                           # colour a + colour b, one vector a colour
        left = np.stack([X[i] @ np.linalg.lstsq(np.delete(X, i, 0), np.delete(M, i, 0) - np.delete(M, i, 0).mean(0), rcond=None)[0] + np.delete(M, i, 0).mean(0) for i in range(45)])
        out_of = 1 - ((M - left) ** 2).sum() / (C ** 2).sum()                                                              # the same, every exchange foretold from the other 44
        # both colours read off the vector: nearest of the 45 means, made from the other half of the grids
        half = np.arange(len(idx)) % 2 == 0; A = np.stack([v[(idx == i) & half].mean(0) for i in range(45)]); near = (v[~half] @ (A / np.linalg.norm(A, axis=1, keepdims=True)).T).argmax(1); got = np.array(PAIRS)[near]; true = np.array(PAIRS)[idx[~half]]
        exact = float((near == idx[~half]).mean()); n_shared = np.array([len(set(g) & set(t)) for g, t in zip(got, true)])
        # does one code say one colour? information of the code about the pair, and codes whose readings all hold one colour
        used = collections.defaultdict(collections.Counter); [used[int(d)].update([PAIRS[i]]) for d, i in zip(c, idx)]
        kinds = collections.Counter()
        for d, n in used.items():
            total = sum(n.values())
            if total < 8: continue
            best = max(range(10), key=lambda z: sum(m for ab, m in n.items() if z in ab)); hold = sum(m for ab, m in n.items() if best in ab) / total; one = n.most_common(1)[0][1] / total
            kinds["one exchange" if one >= .8 else "one colour" if hold >= .8 else "neither"] += total
        near_code = lambda i: int((book @ (left[i] / np.linalg.norm(left[i]))).argmax())
        foretold = float(np.mean([near_code(i) == commonest[i] for i in range(45)])); B = book[commonest]; G = B @ B.T; same = np.array([[len(set(x) & set(y)) for y in PAIRS] for x in PAIRS]); iu = np.triu_indices(45, 1); diff = np.array([commonest[i] != commonest[j] for i, j in zip(*iu)])
        row = dict(place=p + 1, codes=len(set(commonest)), share=round(float(share), 2), readings={x: round(m / len(c), 2) for x, m in kinds.items()}, sum_of_two_colours=round(float(full), 3), foretold_from_other_44=round(float(out_of), 3), exact_pair_from_vector=round(exact, 3), one_colour_right=round(float((n_shared >= 1).mean()), 3),
                   code_foretold=round(foretold, 3), cos_codes_sharing_a_colour=round(float(G[iu][(same[iu] == 1) & diff].mean()), 3) if ((same[iu] == 1) & diff).any() else None, cos_codes_sharing_none=round(float(G[iu][(same[iu] == 0) & diff].mean()), 3) if ((same[iu] == 0) & diff).any() else None, to_code=round(float((v * book[c]).sum(1).mean()), 3))
        rows.append(row)
    both = len({tuple(collections.Counter(map(tuple, codes[idx == i])).most_common(1)[0][0]) for i in range(45)})
    print("==", r.tag, "epoch", r.epoch, "| whole programs different", both, "| readings", len(idx)); [print("  ", x) for x in rows]; out[ck] = rows
    del r; import torch; torch.cuda.empty_cache()
json.dump(out, open(OUT / f"geometry-{sys.argv[1]}.json", "w"), indent=0)
