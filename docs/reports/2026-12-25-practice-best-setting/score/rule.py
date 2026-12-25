"""The rule of RULE.md. It is fixed on the training tasks and reads only the demonstrations' colours, the lists of search.py and, for a private rest, the votes of vote.py"""
import json
from pathlib import Path
from pooled import *
ARC, LEAST = Path("/data/minjun_dev/toy-NEO/arc/ARC-AGI/data"), 5
FAMILIES = json.loads((OUT / "acts.json").read_text())["families"]


def untested(split, task, l):
    """Does the list begin with an exchange of two colours of which one is in no demonstration's input? What it does to that colour nobody has seen"""
    a = l["acts"][0]; seen = {x for p in json.loads((ARC / split / f"{task}.json").read_text())["train"] for r in p["input"] for x in r}
    return a[0] != "alone" and FAMILIES[a[0]]["either"] and len(a[1]) == 2 and not set(a[1]) <= seen


def believed(split, task, v):
    """The lists that count: they give all demonstrations in at least LEAST of their eight ways; an untested exchange only if there is nothing else"""
    ls = [l for l in v["lists"] if right_ways(l) >= LEAST]; return [l for l in ls if not untested(split, task, l)] or ls


def two(first, second, said):
    """The two answers to hand in: the vote's first stays, what the lists say comes next, then the vote's second"""
    return (list(dict.fromkeys(a for a in (first, said, second) if a)) + [None, None])[:2]
