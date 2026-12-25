"""Which named colours cross between recolourings: rules that name one colour, split by where the colour is seen; and codes spent on colour."""
from groups import *
L = json.loads(LISTS.read_text()); Q = json.loads((HERE / "recolour_questions.json").read_text()); T = sorted(P)
def kind(t):
    n = P[t]["named"]
    if len(n) != 1: return None
    c = n[0]; ps = L["own"][t]
    if all(common_colour(p["input"]) == c for p in ps): return "the background"
    if all(c in of(p["output"]) - of(p["input"]) for p in ps): return "new in every output"
    if all(c in of(p["input"]) for p in ps): return "in every input"
    return "in some inputs"
KIND = {t: kind(t) for t in T}
for f in sorted(HERE.glob("recolour-*.json")):
    if "vectors" in f.name or "once" in f.name or f.name == "recolour_questions.json": pass
    ans = collections.defaultdict(dict)
    for i, how, v in json.loads(f.read_text()): ans[how][i] = v
    print(f.stem[9:])
    for k in ("the background", "new in every output", "in every input", "in some inputs"):
        ts = [t for t in T if KIND[t] == k]; ids = [i for i, q in enumerate(Q) if q["kind"] == "own" and q["task"] in ts and ans["p1"][i] and ans["p2"][i]]
        same = [i for i in ids if Q[i]["p1"][P[Q[i]["task"]]["named"][0]] == Q[i]["p2"][P[Q[i]["task"]]["named"][0]]]; other = [i for i in ids if i not in same]; m = lambda how, ids: f"{100 * np.mean([ans[how][i] for i in ids if i in ans[how]]):.0f}" if ids else "-"  # noqa: E731, B023
        print(f"  one colour, {k:20} {len(ts):3} tasks; own pairs right in p1 and p2 {len(ids):3}: colour with another name in p1 ({len(other)}): right across {m('read in p1, asked in p2', other)}, in the colours of p1 {m('read in p1, asked in p2: the answer in the colours of p1', other)}")
for f in sorted(HERE.glob("recolour-*.npz")):
    z = np.load(f); C = z["colours"][:, 2:]; own = z["colours"][:, 0]; used = [len(np.unique(C[:, :, s])) for s in range(C.shape[2])]; none = np.array([len(P[t]["named"]) == 0 for t in T])
    hold = lambda c: len(np.unique(c))  # noqa: E731
    print(f.stem[9:], "| different codes at a place, 64 recolourings:", used, "all places", hold(C), "| tasks that name no colour", hold(C[none]), "| tasks that name one", hold(C[~none]), "| own colours only", hold(own),
          "| codes that change when the named colour does (rules that name one):", round(float(np.mean([(C[i][a] != C[i][b]).sum(1)[p[a] != p[b]].mean() for i, t in enumerate(T) if len(P[t]["named"]) == 1 for p in [z["perms"][i, 2:, P[t]["named"][0]]] for a, b in [np.triu_indices(64, 1)]])), 2))
