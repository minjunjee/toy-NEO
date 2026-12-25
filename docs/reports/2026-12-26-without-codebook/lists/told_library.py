"""A library that owes nothing to how it was found, to compare two kinds of run with: one program for each of the 431 practised operations, told by name. It is one reading, of the up to 8 pairs of that operation that library_bank.py reads,
the one that is right on the most of them (then the first). run.sh <run> <GPU> told_library.py --out <folder of its own>        Writes library_bank-<run>.json there. For measuring only: a search with it is not a search without names"""
from trained import *
from library_bank import Pairs
a = arguments(__doc__); e = Run(a.run, 20000); s = Pairs(e); pool = s.turned(True, 8) + s.banked(True, 8); mine = [tuple(map(int, d)) for d in e.programs_of([{"input": x[1], "output": x[2]} for x in pool], short=False)]; by = collections.defaultdict(list)
for i, x in enumerate(pool): by[x[3]].append(i)
ks = [(i, j) for v in by.values() for i in v for j in v]; does = dict(zip(ks, map(bool, e.check([(*pool[j][1:3], mine[i]) for i, j in ks])[0]))); best = {o: max(v, key=lambda i: sum(does[i, j] for j in v)) for o, v in by.items()}
lib = [mine[i] for i in best.values()]; print("operations", len(best), "| different programs", len(set(lib)), "| right on all the pairs of its operation", sum(all(does[i, j] for j in by[o]) for o, i in best.items())); save_programs(list(dict.fromkeys(lib)), a.out, "library_bank", e.tag)
