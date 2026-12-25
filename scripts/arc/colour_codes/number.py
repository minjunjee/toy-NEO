"""Section 3 as far as it goes without the network: works, cut in two parts that two other tasks of another rule have, place by place; and the level by chance."""
import collections, json, random, sys
from alike import *
def parts(prog, names, ok_pair):
    """task -> [(k, A's, C's)]"""
    front, back = [collections.defaultdict(list) for _ in range(6)], [collections.defaultdict(list) for _ in range(6)]
    for t in names:
        for k in range(1, 6): front[k][prog[t][:k]].append(t); back[k][prog[t][k:]].append(t)
    out = {}
    for t in names:
        for k in range(1, 6):
            a = [x for x in front[k][prog[t][:k]] if x != t and prog[x] != prog[t] and ok_pair(t, x, True)]; c = [x for x in back[k][prog[t][k:]] if x != t and prog[x] != prog[t] and ok_pair(t, x, False)]
            if a and c: out.setdefault(t, []).append((k, a, c))
    return out
def places(prog, names, ok_pair):
    at = [collections.defaultdict(list) for _ in range(6)]
    for t in names:
        for i in range(6): at[i][prog[t][i]].append(t)
    return [t for t in names if all(any(x != t and ok_pair(t, x, True) for x in at[i][prog[t][i]]) for i in range(6))]
if __name__ == "__main__":
    for run in ("neo_on_arc_rearc_spliced_off_s42", "neo_on_arc_rearc_s42", "neo_on_arc_base_spliced_off_s42"):
        d = json.load(open(HERE / f"out/programs-{run}.json")); prog = {t: tuple(p) for t, p in d["program"].items()}; works = {t for t in TASKS if sum(d["right"][t][8:]) >= 4}
        rel = {(a, b): relation(a, b) for a in TASKS for b in TASKS if a < b}; R = lambda a, b: rel[min(a, b), max(a, b)]
        strict = lambda t, x, front: R(t, x) == "different"; loose = lambda t, x, front: R(t, x) == "different" or (front and R(t, x) == "same act")
        s, l = parts(prog, TASKS, strict), parts(prog, TASKS, loose); ps = places(prog, TASKS, strict)
        rng = random.Random(0); dealt = []
        for _ in range(200):
            cols = [rng.sample(c, 400) for c in zip(*[prog[t] for t in TASKS])]; q = dict(zip(TASKS, zip(*cols))); dealt.append((len(set(parts(q, TASKS, strict)) & works), len(set(places(q, TASKS, strict)) & works)))
        print(run, "| works", len(works), "| two parts, strict", len(s), "and works", len(set(s) & works), "| loose", len(l), "and works", len(set(l) & works), "| each code at its place in a task of another rule", len(ps), "and works", len(set(ps) & works),
              "| dealt anew: two parts", round(float(np.mean([x for x, _ in dealt])), 1), max(x for x, _ in dealt), "each place", round(float(np.mean([y for _, y in dealt])), 1), max(y for _, y in dealt), "| cuts used", collections.Counter(k for t in s if t in works for k, *_ in s[t]))
        json.dump({"strict": s, "loose": l, "places": ps}, open(HERE / f"out/parts-{run}.json", "w"))
