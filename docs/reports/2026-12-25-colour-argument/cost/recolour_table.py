"""Part 4, tables from recolour-<run>-<checkpoint>.npz and .json."""
import math
from groups import *
T = sorted(P); K = {t: min(len(P[t]["named"]), 3) for t in T}; Q = json.loads((HERE / "recolour_questions.json").read_text())
NAMES = ["neo_on_arc_base_s42-end", "neo_on_arc_base_s43-end", "neo_on_arc_base_all6_s42-end", "neo_on_arc_rearc_s42-end", "neo_on_arc_base_s42-epoch050", "neo_on_arc_base_s42-epoch100", "neo_on_arc_base_vectors_s42-end", "neo_once_rearc-end"]
def H(v): n = np.unique(v, return_counts=True)[1]; q = n / n.sum(); return float(-(q * np.log2(q)).sum())
def rows(a): return np.unique(a, axis=0, return_inverse=True)[1].ravel()
for name in NAMES:
    f = HERE / f"recolour-{name}.npz"
    if not f.exists(): continue
    z = np.load(f); C = z["colours"][:, 2:]; perms = z["perms"][:, 2:]; steps = C.shape[2]; print(f"\n{name}: programs of one pair a task in 64 recolourings")
    diff = {t: len(np.unique(C[i], axis=0)) for i, t in enumerate(T)}; turns = {t: len(np.unique(z['turns'][i], axis=0)) for i, t in enumerate(T)}
    hp = {t: H(rows(C[i])) for i, t in enumerate(T)}
    a, b = np.triu_indices(64, 1); same = {t: (C[i][a] == C[i][b]).mean(0) for i, t in enumerate(T)}; whole = {t: float((C[i][a] == C[i][b]).all(1).mean()) for i, t in enumerate(T)}
    ta, tb = np.triu_indices(8, 1); st = np.mean([(z["turns"][i][ta] == z["turns"][i][tb]).mean() for i in range(400)])
    print("  colours the rule names | tasks | different programs of 64 | bits of the program that are recolouring (at most 6) | bits the named colours need | the same code in two recolourings, by place | mean | the same whole program")
    for k in (0, 1, 2, 3, None):
        ts = [t for t in T if k is None or K[t] == k]; s = np.mean([same[t] for t in ts], 0)
        need = np.mean([sum(math.log2(10 - j) for j in range(len(P[t]["named"]))) for t in ts])
        print(f"  {'all' if k is None else str(k) + ('+' if k == 3 else ''):4} {len(ts):4} {np.mean([diff[t] for t in ts]):6.1f} (median {np.median([diff[t] for t in ts]):.0f}) {np.mean([hp[t] for t in ts]):6.2f} {need:6.2f}   {' '.join(f'{100 * v:3.0f}' for v in s)}   {100 * s.mean():5.1f}   {100 * np.mean([whole[t] for t in ts]):5.1f}")
    print(f"  over 8 turns: different programs {np.mean(list(turns.values())):.1f} of 8, the same code {100 * st:.1f}")
    every = [H(C[:, :, s]) for s in range(steps)]; given = [np.mean([H(C[i, :, s]) for i in range(400)]) for s in range(steps)]
    print("  bits of a place's code, everything:", " ".join(f"{v:.2f}" for v in every), "| given the pair (recolouring only):", " ".join(f"{v:.2f}" for v in given), "| share that is recolouring %:", " ".join(f"{100 * g / e:.0f}" for g, e in zip(given, every)), f"| all places {100 * sum(given) / sum(every):.0f}")
    boot = np.random.default_rng(0).integers(0, 400, (300, 400)); g = np.array([[H(C[i, :, s]) for s in range(steps)] for i in range(400)]); q = [100 * g[ids].mean(0).sum() / sum(H(C[ids][:, :, s]) for s in range(steps)) for ids in boot[:100]]
    print(f"    95% over tasks [{np.percentile(q, 2.5):.0f}, {np.percentile(q, 97.5):.0f}]; tasks that name no colour: {100 * g[[K[t] == 0 for t in T]].mean(0).sum() / sum(H(C[[K[t] == 0 for t in T]][:, :, s]) for s in range(steps)):.0f}")
    ones = [i for i, t in enumerate(T) if len(P[t]["named"]) == 1]; eq, ne = [], []
    for i in ones:
        c = perms[i][:, P[T[i]]["named"][0]]; m = c[a] == c[b]; w = C[i][a] == C[i][b]; eq.append(w[m].mean(0)); ne.append(w[~m].mean(0))
    print(f"  rules that name one colour ({len(ones)}): the same code when that colour has the same new name", " ".join(f"{100 * v:.0f}" for v in np.mean(eq, 0)), "| another name", " ".join(f"{100 * v:.0f}" for v in np.mean(ne, 0)))
print("\ndemonstrations in p1, question in p2, right % (questions of 400 tasks; 95% over tasks)")
for name in NAMES:
    f = HERE / f"recolour-{name}.json"
    if not f.exists(): continue
    ans = collections.defaultdict(dict)
    for i, how, v in json.loads(f.read_text()): ans[how][i] = v
    print("  " + name)
    for kind in ("own", "new"):
        for k in (0, 1, 2, 3):
            ids = [i for i, q in enumerate(Q) if q["kind"] == kind and K[q["task"]] == k]
            def pc(how, among=None):
                by = collections.defaultdict(list)
                for i in ids:
                    if i in ans[how] and (among is None or i in among): by[Q[i]["task"]].append(ans[how][i])
                return show({t: float(np.mean(v)) for t, v in by.items()}) if by else "-"
            good = {i for i in ids if ans["p1"][i] and ans["p2"][i]}
            print(f"    {kind} {'names ' + str(k) + ('+' if k == 3 else ''):9} {len(ids):4} questions: own colours {pc('own colours')}, p1 {pc('p1')}, p2 {pc('p2')}, read in p1 and asked in p2 {pc('read in p1, asked in p2')}, answer in the colours of p1 {pc('read in p1, asked in p2: the answer in the colours of p1')}"
                  f" | where p1 and p2 are both right ({len(good)}): asked across {pc('read in p1, asked in p2', good)}, in the colours of p1 {pc('read in p1, asked in p2: the answer in the colours of p1', good)}")
