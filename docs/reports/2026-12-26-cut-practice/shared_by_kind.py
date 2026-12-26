"""shared_by_kind.py [cut-*.json ...]: looser counts, without the condition that an operation runs anywhere: of the tasks of the final list, written and shared, with the pieces of at most 10 lines apart. The mean of the exams."""
import collections, glob, json, sys; sys.dont_write_bytecode = True
from pathlib import Path
from count import LINES, LISTS as ch, NEW, PACK, mean
short = lambda t: all(LINES(g) <= 10 for g in ch[t])  # noqa: E731
for f in sys.argv[1:] or sorted(glob.glob(str(PACK / "results/cut-*.json"))):
    rows = []
    for x in json.loads(Path(f).read_text())["exams"]:
        w = {t for t, n in x["tasks"].items() if n >= 8}; use = collections.defaultdict(set)
        for t in w:
            for g in ch[t]: use[g].add(t)
        rows.append((len(w), sum(any(len(use[g]) > 1 for g in ch[t]) for t in w), sum(any(len(use[g]) > 2 for g in ch[t]) for t in w), sum(bool(NEW[t]) for t in w), sum(map(short, w)), sum(len(ch[t]) > 1 for t in w)))
    a, b, c, d, e, s = (mean(v) for v in zip(*rows)); print(Path(f).stem[4:], "written", a, "of", len(ch), "| of these an operation used by two written tasks", b, "by three", c, "| with a piece", d, "of", sum(map(bool, NEW.values())), "| operations of at most 10 lines only", e, "of", sum(map(short, ch)), "| two steps or more", s, "of", sum(len(l) > 1 for l in ch.values()))
