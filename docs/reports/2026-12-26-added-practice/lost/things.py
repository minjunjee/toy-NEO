"""Added after looking at the ten tasks lost by both practised runs: does a THING (not the whole grid) come back turned or flipped, in the demonstrations and in the wrong answers?
A thing: cells that touch, also by a corner, in any colours but the commonest one, 4 cells or more, that does not look the same after every turn. "Turned": the answer holds a thing that is a turn or flip of a thing of the input and no straight copy of any."""
from features import *
import pickle
sys.path.insert(0, "/data/minjun_dev/toy-NEO/arc/external/mdlARC_neo_bank/src")
import ops
from functools import lru_cache


@lru_cache(None)
def things(k):
    g = np.array(k, np.int8); v = ops.View(g); out = set()
    for kind in ("m8", "o8"):
        ts = v.things(kind)
        if len(ts) > 60: continue
        for t in ts:
            if t.size < 4: continue
            p = np.where(t.mask, g, -1)[t.r0:t.r1 + 1, t.c0:t.c1 + 1]; out.add(tuple(map(tuple, p.tolist())))
    return frozenset(out)
@lru_cache(None)
def orbit(p): return frozenset(tuple(map(tuple, turned(p, k))) for k in range(1, 8)) - {p}
def turned_things(x, a):
    """the things of a that are a turned or flipped thing of x and not a straight one"""
    X = things(key(x)); O = set().union(*[orbit(p) for p in X]) if X else set(); return (things(key(a)) & O) - X


D1 = {t: all(turned_things(p["input"], p["output"]) for p in EV[t]["train"]) for t in T}; D2 = {t: any(turned_things(p["input"], p["output"]) for p in EV[t]["train"]) for t in T}
WHOLE = {t: F[t][1]["any sign of a turn, flip, mirror or exchange (the five above)"] for t in T}
if __name__ == "__main__":
    print("a thing comes back turned in ALL demonstrations:", sum(D1.values()), [t for t in T if D1[t]]); print("in at least one:", sum(D2.values()))
    Z = np.load(HERE / "best.npz"); d2 = (Z["S_replaced"] + Z["S_added"] - Z["S_plain"] - Z["S_six"]) / 2; d1 = (Z["one_replaced"] + Z["one_added"] - Z["one_plain"] - Z["one_six"]) / 2; B0 = np.load(HERE / "base.npz")
    both = (Z["S_plain"] == 1) & (Z["S_six"] == 1); lost = both & (Z["S_replaced"] + Z["S_added"] < 2); kept = both & ~lost; L = json.load(open(HERE / "lost.json")); rng = np.random.default_rng(0)
    for n, D in (("a thing turned in all demonstrations", D1), ("a thing turned in at least one", D2), ("any sign of a turn, flip, mirror, exchange, of the whole grid or of a thing in all", {t: D1[t] or WHOLE[t] for t in T})):
        x = np.array([D[t] for t in T]); p = [np.mean([abs((s := rng.permutation(x)) @ d / x.sum() - (~s) @ d / (~x).sum()) >= abs(x @ d / x.sum() - (~x) @ d / (~x).sum()) - 1e-12 for _ in range(4000)]) for d in (d2, d1)]
        print(f"  {n}: {x.sum()} tasks; best: two answers {show(d2[x],1)} others {show(d2[~x],1)} p={p[0]:.3f}, one view {show(d1[x],1)} others {show(d1[~x],1)} p={p[1]:.3f}; among the 36 lost {int((x&lost).sum())}, among the 210 kept {int((x&kept).sum())}, among the ten lost by both {[t for t in L['lost'] if D[t]]} | base: two answers {show(B0['g2'][x],1)} others {show(B0['g2'][~x],1)}, one view {show(B0['g1'][x],1)} others {show(B0['g1'][~x],1)}")
    print("WRONG ANSWERS WITH A TURNED THING THAT THE RIGHT ANSWER DOES NOT HAVE: share of the 80 views, %")
    from basekinds import G as BG, use
    def leak(run):
        a = answers(run); return per_task(lambda t, i: sum(n for n, ok, _, g in a[t, i] if not ok and turned_things(EV[t]["test"][i], g) - turned_things(EV[t]["test"][i], EV[t]["out"][i])) / 80)
    def missing(run):
        a = answers(run); return per_task(lambda t, i: sum(n for n, ok, _, g in a[t, i] if not ok and (w := turned_things(EV[t]["test"][i], EV[t]["out"][i])) and not w & things(key(g))) / 80)
    for n, f in (("a thing turned that should not be", leak), ("the thing that should be turned is not there", missing)):
        v = {k: f(r) for k, r in BEST.items()}; d = (v["replaced"] + v["added"] - v["plain"] - v["six"]) / 2; print(f"  best, {n}:", " ".join(f"{k} {100*v[k].mean():.2f}" for k in v), "| practised less plain", show(d, 2), "| most in", [(T[i], [round(80 * v[k][i]) for k in v]) for i in np.argsort(-d)[:8]])
        b = {r: f(r) for r in sorted({r for k in use for s in BG[k] for r in s})}; m = lambda rs: np.mean([b[r] for r in rs], 0)  # noqa: E731
        d = np.mean([m(BG[k][1]) - m(BG[k][0]) for k in use], 0); print(f"  base, {n}: {100*np.mean([m(BG[k][0]).mean() for k in use]):.2f} -> {100*np.mean([m(BG[k][1]).mean() for k in use]):.2f}", show(d, 2), "| most in", [(T[i], round(80 * d[i])) for i in np.argsort(-d)[:8]])
    print("WITHOUT THE TASKS THAT GAVE THE IDEA (the ten lost by both)")
    for n, D in (("a thing turned in all demonstrations", D1), ("a thing turned in at least one", D2)):
        x = np.array([D[t] and t not in L["lost"] for t in T]); y = np.array([not D[t] and t not in L["lost"] for t in T]); print(f"  {n}: {x.sum()} tasks {show(d2[x],1)} (one view {show(d1[x],1)}), others {show(d2[y],1)} (one view {show(d1[y],1)})", {t: [round(80 * Z['one_' + k][INDEX[t]]) for k in BEST] for t in T if D1[t]} if D is D1 else "")
