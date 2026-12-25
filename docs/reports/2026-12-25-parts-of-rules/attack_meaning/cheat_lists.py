"""How many of the 400 training tasks can be written as a list of two WITHOUT a shared piece doing any work:
  first step  = "the cells that will change" (this choice is the whole rule of the task), second step = "paint what is marked in one fixed colour".
Marks hold the picture's own colours only, so the list obeys every rule of DESIGN.md section 2. Counted on RE-ARC pairs (16 a task, at most 300 cells). cheat_lists.py"""
import collections, json, pickle, random, sys
sys.path.insert(0, sys.argv[1]); sys.dont_write_bytecode = True
import joined_tasks as j, matrix as m
from cuts_read import D
j.start(D, j.RE_ARC, None); I = j.MAKER.inputs; tasks = sorted({c["task"] for c in j.MAKER.cuts}); print("tasks with cuts", len(tasks), "in the packed file", len(I.names) if hasattr(I, "names") else "?")
got = {}
for t in json.load(open(D / "rearc_tasks.json")) if (D / "rearc_tasks.json").exists() else tasks:
    t = t if isinstance(t, str) else t["task"]
    try: rows = [(x, I.grid(t, i, 1)) for i, x in m.grids_of(t, "cheat", 16)]
    except Exception as e: print("no", t, e); continue
    if len(rows) < 8: got[t] = "few small grids"; continue
    if any(len(x) != len(y) or len(x[0]) != len(y[0]) for x, y in rows): got[t] = "size changes"; continue
    new = [{b for r, s in zip(x, y) for a, b in zip(r, s) if a != b} for x, y in rows]
    if any(not n for n in new): got[t] = "sometimes nothing changes"; continue
    if any(len(n) > 1 for n in new): got[t] = "several new colours"; continue
    got[t] = "one new colour, always %d" % next(iter(new[0])) if len(set.union(*new)) == 1 else "one new colour a pair, differs between pairs"
c = collections.Counter(got.values()); [print(n, k) for k, n in c.most_common()]
fixed = {t: int(v[-1]) for t, v in got.items() if v.startswith("one new colour, always")}; by = collections.Counter(fixed.values()); print("tasks written by the empty list", len(fixed), "sharing the second step with another task", sum(n for n in by.values() if n > 1), by)
json.dump(dict(kind=got, fixed=fixed), open(sys.argv[2], "w"))
