"""Seed noise: pairs of runs that differ in the seed alone."""
from core import *
PAIRS = {"NEO": (B+"s42", B+"s43"), "all six": (B+"all6_s42", B+"all6_s43"), "six vectors": (B+"vectors_s42", B+"vectors_s43"), "code after code": (B+"each_s42", B+"each_s43"),
         "NEO, practice replaced": (B+"spliced_off_s42", B+"spliced_off_s43"), "NEO, practice first": (B+"spliced_off_practice_s42", B+"spliced_off_practice_s43"),
         "all six, 22 kinds": (B+"spliced_off_bank_all6_s42", B+"spliced_off_bank_all6_s43"), "one vector": ("neo_once_base", "neo_once_base_s43"), "one vector, tail 64": ("neo_once_tail64_base", "neo_once_tail64_base_s43"),
         "no NEO, base": ("repro_base", "repro_base_s43")}


def main():
    print("BASE SETTING, pairs of seeds (last two rows and the two one-vector rows are other models of the same size)")
    rows = []; cache = {}
    def S(r):
        if r not in cache: cache[r] = score(r)
        return cache[r]
    one = {}
    def O(r):
        if r not in one: a = answers(r); one[r] = per_task(lambda t, i: sum(n for n, ok, *_ in a[t, i] if ok) / 80)
        return one[r]
    for k, (a, b) in PAIRS.items():
        d = S(a) - S(b); up, down = int((d > 0).sum()), int((d < 0).sum()); se = 100 * np.sqrt((d ** 2).sum()) / 400; o = O(a) - O(b)
        rows.append((k, 100 * d.mean(), se, up, down, 100 * o.mean(), 100 * np.sqrt((o ** 2).sum()) / 400)); print(f"  {k:24} {100*S(a).mean():6.2f} {100*S(b).mean():6.2f}  difference {100*d.mean():6.2f}  tasks that change: {up:2} up, {down:2} down  expected size if every change is a coin {se:.2f}  ratio {100*d.mean()/se:5.2f} | one view {100*O(a).mean():.2f} {100*O(b).mean():.2f} difference {100*o.mean():5.2f}")
    def noise(rows, name):
        d = np.array([r[1] for r in rows]); z = d / np.array([r[2] for r in rows]); n = len(d); sd = np.sqrt((d ** 2).mean() / 2); o = np.array([r[5] for r in rows])
        from math import sqrt
        print(f"  {name}: {n} pairs; standard deviation of one run's score between seeds {sd:.2f} points; of a difference of two runs {sd*sqrt(2):.2f}; mean square of the ratio {np.mean(z**2):.2f} (1 = seeds change tasks one by one like coins, more = whole-run drift); one view: sd of one run {np.sqrt((o**2).mean()/2):.2f}")
        return sd
    sd = noise(rows, "all"); noise(rows[:7], "the seven NEO kinds and the six vectors"); 
    print("  tasks that change between two seeds, mean", np.mean([r[3] + r[4] for r in rows]))
    R = ["repro_rearc", "rearc_s43", "rearc_s44", "rearc_s45", "rearc_s46", "rearc_s47"]
    print("BEST SETTING, six seeds of the model without NEO (no program at all):", [round(100 * S(r).mean(), 2) for r in R], "sd", round(float(np.std([100 * S(r).mean() for r in R], ddof=1)), 2), "| one view", [round(100 * O(r).mean(), 2) for r in R], "sd", round(float(np.std([100 * O(r).mean() for r in R], ddof=1)), 2))
    rr = []
    for a, b in itertools.combinations(R, 2):
        d = S(a) - S(b); rr.append((100 * d.mean(), 100 * np.sqrt((d ** 2).sum()) / 400, int((d != 0).sum())))
    print("  15 pairs: mean tasks that change", np.mean([r[2] for r in rr]), "| mean square of the ratio", round(float(np.mean([(r[0] / r[1]) ** 2 for r in rr])), 2), "| largest difference", max(abs(r[0]) for r in rr))
    # lost by two runs and won by two others when all four are of ONE kind
    W = np.array([S(r) == 1 for r in R]); c = []
    for q in itertools.combinations(range(6), 4):
        for p in itertools.combinations(q, 2):
            o = [x for x in q if x not in p]; c.append(int((W[p[0]] & W[p[1]] & ~W[o[0]] & ~W[o[1]]).sum()))
    print("  lost by two and won by two others among four seeds of ONE kind (90 ways):", f"mean {np.mean(c):.1f}, from {min(c)} to {max(c)}")
    from math import sqrt, erfc, gamma
    diff = -5.62; k = 10
    for s, n in ((sd, len(rows)),):
        t = diff / s                                                    # difference of two means of two runs each: variance s^2/2 + s^2/2 = s^2
        print(f"THE LOSS AGAINST SEED NOISE: mean of two practised less mean of two plain {diff}; its standard deviation from seeds alone {s:.2f}; ratio {t:.2f}; one pair (-5.38, -5.88) against {s*sqrt(2):.2f}: ratios {-5.38/s/sqrt(2):.2f}, {-5.88/s/sqrt(2):.2f}")
        x = np.random.default_rng(0).standard_t(n, 4_000_000); print(f"   chance of a ratio this large or larger either way (t with {n} degrees of freedom, my model): two against two {np.mean(np.abs(x) >= abs(t)):.4f}; one against one {np.mean(np.abs(x) >= 5.38/s/sqrt(2)):.4f}")



if __name__ == "__main__":
    main()
