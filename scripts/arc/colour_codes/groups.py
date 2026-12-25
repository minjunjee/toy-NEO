"""groups of tasks that share the first k codes but not the whole program. Prints sizes only; the members go to a file that is not looked at before the labels are written."""
import collections, json, random
from pathlib import Path
HERE = Path("/data/minjun_dev/toy-NEO/runs_mdlarc/colour_codes")
def groups(prog, k):
    g = collections.defaultdict(list)
    for t, p in sorted(prog.items()): g[tuple(p[:k])].append(t)
    return {f: v for f, v in g.items() if len({tuple(prog[t]) for t in v}) > 1}
def chance(prog, k, draws=1000):
    """codes dealt anew at every place"""
    rng = random.Random(0); names = sorted(prog); cols = [[prog[t][i] for t in names] for i in range(6)]; n = []
    for _ in range(draws):
        new = list(zip(*[rng.sample(c, len(c)) for c in cols])); n.append(sum(len(v) for v in groups(dict(zip(names, new)), k).values()))
    return sum(n) / draws, max(n)
if __name__ == "__main__":
    out = {}
    for run in ("neo_on_arc_rearc_spliced_off_s42", "neo_on_arc_rearc_s42", "neo_on_arc_base_spliced_off_s42"):
        prog = json.load(open(HERE / f"out/programs-{run}.json"))["program"]; whole = collections.Counter(map(tuple, prog.values()))
        for k in (5, 4, 3, 1):
            g = groups(prog, k); out[f"{run} {k}"] = sorted(g.values())
            print(run, "first", k, "| groups", len(g), "sizes", sorted(map(len, g.values()), reverse=True), "tasks", sum(map(len, g.values())), "| tasks by chance, mean and most", chance(prog, k, 200))
        print("   tasks with the very same whole program as another task", sum(c for c in whole.values() if c > 1), "in", sum(c > 1 for c in whole.values()), "groups")
        b = collections.defaultdict(set)
        for t, p in prog.items(): b[tuple(p[4:])].add(tuple(p))
        print("   tasks that share codes 5-6 but not all", sum(sum(1 for t in prog if tuple(prog[t][4:]) == k) for k, v in b.items() if len(v) > 1), "| code 6 used by more than one task", sum(1 for t in prog if sum(prog[u][5] == prog[t][5] for u in prog) > 1))
    json.dump(out, open(HERE / "out/groups-SECRET.json", "w"))
