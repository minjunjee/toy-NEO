"""The answer of a task's lists: every list that gives all demonstrations in at least `least` of its eight ways has one voice for each asked grid in each way that gives them all; only the shortest length that has such a list speaks"""
import collections, json
from pathlib import Path
OUT = Path(__file__).resolve().parent / "out"
load = lambda name: json.loads((OUT / f"{name}.json").read_text())  # noqa: E731
text = lambda g: json.dumps(g)  # noqa: E731
right_ways = lambda l: sum(map(all, l["shown"]))  # noqa: E731


def voices(v, grid, least=1, shortest=True):
    """(length, [(list number, way number, answer)]) for one asked grid"""
    ls = [(i, l) for i, l in enumerate(v["lists"]) if right_ways(l) >= least]
    if not ls: return 0, []
    n = min(len(l["acts"]) for _, l in ls); return n, [(i, w, a[grid] and text(a[grid])) for i, l in ls if len(l["acts"]) == n or not shortest for w, (a, s) in enumerate(zip(l["answers"], l["shown"])) if all(s)]


def lists_say(v, grid, **how):
    """{answer, voices for it, voices, lists for it, length}; answer None where nothing is written"""
    n, vs = voices(v, grid, **how); c = collections.Counter(a for *_, a in vs if a); best = c.most_common(1)[0] if c else (None, 0)
    return {"answer": best[0], "for": best[1], "of": len(vs), "lists": len({i for i, _, a in vs if a and a == best[0]}), "all lists": len({i for i, *_ in vs}), "length": n, "ranked": c.most_common()}
