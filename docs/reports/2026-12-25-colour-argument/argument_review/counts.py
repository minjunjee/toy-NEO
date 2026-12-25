"""Counts from the stored answers of the cost colleague; no network. (1) codes free of colour that are still names of one task; (2) how wide an interval one seed gives, by group of tasks."""
import collections, gzip, json, sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent / "cost"))
import numpy as np
from common_counts import HERE, LISTS, interval, show, stored, evaluation
P = json.loads((HERE / "programs.json").read_text()); T = sorted(P); K = {t: len(P[t]["named"]) for t in T}
print("(1) one pair a task, 64 recolourings; rules that name no colour. Clean = the commonest program stands in at least 90% of the recolourings")
for run in ("neo_on_arc_base_s42", "neo_on_arc_base_s43", "neo_on_arc_rearc_s42"):
    C = np.load(HERE / f"recolour-{run}-end.npz")["colours"][:, 2:]
    common = {t: collections.Counter(map(tuple, C[i])).most_common(1)[0] for i, t in enumerate(T)}
    clean = [t for t in T if K[t] == 0 and common[t][1] >= 0.9 * 64]
    for n in (6, 4):
        every = collections.Counter(common[t][0][:n] for t in T)
        print(f"  {run}: {len(clean)} of {sum(K[t] == 0 for t in T)} are clean; codes 1 to {n} belong to this task alone, among all 400, in {sum(every[common[t][0][:n]] == 1 for t in clean)} of them = {show({t: float(every[common[t][0][:n]] == 1) for t in clean})}%")
print("(2a) evaluation, two answers, paired differences over tasks (own count of the votes)")
E = evaluation()
def score(run):
    s = stored(run); out = {}
    for t in E:
        ok = []
        for i, y in enumerate(E[t]["out"]):
            c = [g for g, n, copy in sorted(s[t, i][0], key=lambda v: -v[1]) if not copy][:2]; ok.append(y in c)
        out[t] = float(np.mean(ok))
    return out
S = {r: score(r) for r in ("neo_on_arc_base_s42", "neo_on_arc_base_s43", "neo_on_arc_base_vectors_s42", "neo_on_arc_base_vectors_s43", "neo_on_arc_base_all6_s42", "neo_on_arc_rearc_s42", "neo_once_rearc")}
print("  ", {k: round(100 * np.mean(list(v.values())), 2) for k, v in S.items()})
half = lambda d: (lambda v: (v[2] - v[1]) / 2)(interval(d))  # noqa: E731
for a, b in (("neo_on_arc_base_s42", "neo_on_arc_base_s43"), ("neo_on_arc_base_vectors_s42", "neo_on_arc_base_vectors_s43"), ("neo_on_arc_rearc_s42", "neo_once_rearc")):
    d = {t: S[a][t] - S[b][t] for t in E}; print(f"  {a} - {b}: {show(d)}  half width {half(d):.1f}; tasks answered differently {np.mean([v != 0 for v in d.values()]) * 100:.0f}%")
two = {t: (S["neo_on_arc_base_s42"][t] + S["neo_on_arc_base_s43"][t] - S["neo_on_arc_base_vectors_s42"][t] - S["neo_on_arc_base_vectors_s43"][t]) / 2 for t in E}
print(f"  two seeds against two seeds: half width {half(two):.1f}")
print("(2b) new grids of the training tasks, the same comparison by group; half widths")
L = json.loads(LISTS.read_text()); bg = lambda t: P[t]["background"]; N = {t: len([c for c in P[t]["named"] if c != bg(t)]) for t in T}  # noqa: E731
G = {"all 400": T, "names a colour": [t for t in T if N[t]], "names one": [t for t in T if N[t] == 1], "names two or more": [t for t in T if N[t] > 1], "names none": [t for t in T if not N[t]]}
def new(run):
    by = collections.defaultdict(dict)
    for t, n, a, _ in json.load(gzip.open(HERE / f"answers-{run}.json.gz")): by[t][n] = float(a == L["unseen"][t][n]["output"])
    return by
A = {r: new(r) for r in ("neo_on_arc_base_s42", "neo_on_arc_base_s43", "neo_on_arc_rearc_s42", "neo_once_rearc", "neo_on_arc_base_vectors_s42", "neo_on_arc_base_vectors_s43")}
def diff(a, b, ts): return {t: float(np.mean([A[a][t][n] - A[b][t][n] for n in A[a][t] if n in A[b][t]])) for t in ts}  # noqa: E302
for a, b in (("neo_on_arc_base_s42", "neo_on_arc_base_s43"), ("neo_on_arc_base_vectors_s42", "neo_on_arc_base_vectors_s43"), ("neo_on_arc_rearc_s42", "neo_once_rearc")):
    for g, ts in G.items():
        d = diff(a, b, ts); print(f"  {a} - {b} | {g:18} {len(ts):3} tasks: {100 * np.mean([np.mean(list(A[a][t].values())) for t in ts]):5.1f} and {100 * np.mean([np.mean(list(A[b][t].values())) for t in ts]):5.1f}, difference {show(d):>22}, half width {half(d):.1f}")
print("(3) bits: six picks out of eleven", round(6 * np.log2(11), 1), "| patterns of equal and empty places that every renaming leaves alone: 877 =", round(np.log2(877), 1), "bits | six codes of 512:", 54)
