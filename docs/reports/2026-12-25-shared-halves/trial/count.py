"""What could shared halves give ARC's own 400 training tasks at best? Counted, no network.   count.py <processes>  -> made/count.json
Cuts: every place where a task's hand-written program comes apart into a choice (marked cells in the picture's own colours) and an act that is enough from (picture, marks); checked by running on up to 8 pictures.
Halves are the same when they do the same on common probes (parts/design/natural.py). Shared: in the programs of two or more of the 400 tasks. Also by class: the same up to a turn or an exchange of two colours (halves of at most 8 lines, parts.pkl)."""
import collections, json, pickle, random, sys
sys.dont_write_bytecode = True; Q = "/tmp/claude-1005/-home-minjun-dev-probefree-darkhole-/6fc75ba4-ff2e-53f3-9940-d34b112b8298/scratchpad/parts"
sys.path[:0] = [Q + "/plan", Q + "/design", "/data/minjun_dev/toy-NEO/arc/external/mdlARC_neo_bank/src"]
from multiprocessing import Pool
import numpy as np
import joined_tasks as j, matrix as m, pure as pu
from cuts_read import D
import bank as BK, bank_practice as BP, ops, kinds
def single(task):
    """is the task's whole rule one operation? on 12 of its own RE-ARC pairs, every one right"""
    I = j.MAKER.inputs; r = random.Random(f"single {task}"); ps = [(I.grid(task, i), I.grid(task, i, 1)) for i in r.sample(range(I.many(task)), min(I.many(task), 60))]
    ps = sorted(ps, key=lambda p: len(p[0]) * len(p[0][0]))[:40]; ps = r.sample(ps, min(12, len(ps))); left = list(range(len(OPS)))
    for x, y in ps:
        v = ops.View(np.asarray(x, np.int8)); left = [o for o in left if (z := BK.result(v, OPS[o])) is not None and tuple(map(tuple, z.tolist())) == y]
        if not left: break
    return task, [str(OPS[o]) for o in left], sorted({str(kinds.general(OPS[o])) for o in left})
p0 = BP.practice(); PR = [p0.bank.ops[i] for k in BP.KINDS for i in p0.members[k]]; SI = [p0.bank.ops[i] for i in p0.simple]; OPS = PR + SI; N22 = len(PR)
if __name__ == "__main__":
    j.start(D, j.RE_ARC, None); L = j.MAKER.language; R = [r for r in pickle.load(open(D / "natural.pkl", "rb")) if r[2] == "choice"]; kind = {(c["task"], c["value"]): c for c in j.MAKER.cuts}; tasks = sorted(j.MAKER.split); print("tasks", len(tasks))
    with Pool(int(sys.argv[1]), j.start, (D, j.RE_ARC, None)) as p: U = p.map(pu.pure, [kind[r[0], r[1]] for r in R], chunksize=8); S = p.map(single, tasks, chunksize=2)
    R = [r for r, q in zip(R, U) if q[2] > 0 and q[2] == q[3]]; count = lambda r, *w: sum(bool(l.strip()) for l in L.text(r[0], *w).split("\n"))  # noqa: E731
    F, B = collections.defaultdict(set), collections.defaultdict(set)
    for r in R: r[3] is not None and F[r[3]].add(r[0]); r[4] is not None and B[r[4]].add(r[0])
    rows = [dict(task=r[0], value=r[1], front=r[3], back=r[4], fl=count(r, r[1]), bl=count(r, "RETURN", (r[1],)), ft=len(F[r[3]]) if r[3] is not None else 1, bt=len(B[r[4]]) if r[4] is not None else 1, choice=L.text(r[0], r[1]).strip().replace("\n", " ; "), act=L.text(r[0], "RETURN", (r[1],)).strip().replace("\n", " ; ")) for r in R]
    json.dump(dict(rows=rows, single={t: [o, k] for t, o, k in S}, n22=N22, names22=sorted({str(kinds.general(o)) for o in PR}), simple=sorted({str(kinds.general(o)) for o in SI}), split=j.MAKER.split), open("made/count.json", "w")); print("cuts", len(rows), "tasks that come apart", len({r["task"] for r in rows}), "tasks that are one operation", sum(bool(o) for _, o, _ in S))
