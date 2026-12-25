"""Do programs of tasks no run was ever trained on (the 2,721 BARC tasks of the set "unseen") share codes when the tasks share a concept word of their source program? The words are never told to any model.
Common codes of two programs: size of the multiset intersection, 0 to 6. Concept pairs: both tasks name the same word, words of 10 to 300 tasks, at most 200 pairs a word, every word the same weight."""
import json, pickle, re, collections, sys
import numpy as np
from pathlib import Path
N = Path(__file__).resolve().parent; C = N.parent / "cause"; Q = pickle.load(open(C / "lists.pkl", "rb"))
good = lambda g: isinstance(g, list) and 1 <= len(g) <= 30 and all(isinstance(r, list) and len(r) == len(g[0]) and 1 <= len(r) <= 30 for r in g) and all(isinstance(v, int) and 0 <= v <= 9 for r in g for v in r)
words, seeds, grids = [], [], []
for line in open("/data/minjun_dev/toy-NEO/arc/barc/data_100k.jsonl"):
    try: r = json.loads(line); P = r["examples"][:5]
    except (json.JSONDecodeError, KeyError): continue
    if len(P) == 5 and all(len(p) == 2 and good(p[0]) and good(p[1]) for p in P):
        m = re.search(r"# concepts?:\s*\n((?:#.*\n)+?)\s*(?:# description|\n)", r["source"], re.I)
        words.append({w.strip().lower() for w in m.group(1).replace("#", " ").replace("\n", " ").split(",") if w.strip()} if m else set()); seeds.append([x for x in r["seeds"] if x.endswith(".py")][:1]); grids.append(P[0][0])
at = {q["key"][1]: n for n, q in enumerate(Q) if q["key"][0] == "unseen"}; T = sorted(at); idx = np.array([at[t] for t in T]); bid = [int(t[4:]) for t in T]
ok = np.mean([any(p["input"] == grids[b] for p in Q[at[t]]["pairs"] + [dict(input=Q[at[t]]["x"])]) for t, b in zip(T, bid)]); print(f"names lead to the same grids in {100 * ok:.1f}% of {len(T)} tasks"); assert ok > .99
by = collections.defaultdict(list)
for i, b in enumerate(bid):
    for w in words[b]: by[w].append(i)
by = {w: v for w, v in by.items() if 10 <= len(v) <= 300}; sd = collections.defaultdict(list)
for i, b in enumerate(bid):
    for s in seeds[b]: sd[s].append(i)
rng = np.random.default_rng(0); print(len(by), "words,", len(sd), "seed tasks")
def pairs(groups, most=200):
    out = []
    for g, v in groups.items():
        v = np.array(v); a, b = np.triu_indices(len(v), 1); k = rng.permutation(len(a))[:most]; out.append(np.stack([v[a[k]], v[b[k]]], 1))
    return [o for o in out if len(o)]
WP, SP = pairs(by), pairs({s: v for s, v in sd.items() if len(v) >= 5}); RP = rng.integers(0, len(T), (40000, 2)); RP = RP[RP[:, 0] != RP[:, 1]]
def common(a, b): return (np.minimum(*[(x[..., None] == np.arange(512)).sum(1) for x in (a, b)])).sum(-1)
for run in ("neo_on_arc_rearc_s42", "neo_on_arc_rearc_all6_s42", "neo_on_arc_rearc_spliced_off_s42", "neo_on_arc_rearc_spliced_off_added_practice_s42"):
    z = np.load(C / f"out/{run}-e330.npz"); c, right = z["codes"].astype(int), z["wrong"] == 0; u = c[idx]; first, second = u[:, 0], u[:, 1]
    f = np.array([n for n, q in enumerate(Q) if q["key"][0] == "few" and (c[n, 1] >= 0).all()]); same_few = common(c[f, 0], c[f, 1]); same = common(first, second)
    word = np.array([common(first[p[:, 0]], first[p[:, 1]]).mean() for p in WP]); seed = np.array([common(first[p[:, 0]], first[p[:, 1]]).mean() for p in SP]); other = common(first[RP[:, 0]], first[RP[:, 1]]).mean(); r = right[idx]
    b = [word[rng.integers(0, len(word), len(word))].mean() - other for _ in range(2000)]
    print(f"{run:52} codes in common of 6: two pairs of one trained task {same_few.mean():.2f}, of one never-trained task {same.mean():.2f} (when answered right {same[r].mean():.2f}, wrong {same[~r].mean():.2f}); two never-trained tasks: same word {word.mean():.3f}, same seed {seed.mean():.3f}, any {other:.3f}; word less any {word.mean() - other:.3f} [{np.percentile(b, 2.5):.3f}, {np.percentile(b, 97.5):.3f}]; best words", ", ".join(f"{w} {v:.2f}" for v, w in sorted(zip(word, by), reverse=True)[:6]))
