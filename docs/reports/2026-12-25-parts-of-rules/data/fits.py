"""Of the pairs the outside code accepted: how many fit a second part, tried against the WHOLE library (it tried eight). And the same for four pairs together.
other front: with the task's own back another front gives this output as well; other job: that other part is wrong on at least one of the task's other nine pairs.
Also the readers of four pairs: told which two share the front (the outside plan's 93%), not told, and from one side's sources alone."""
import collections, itertools, json, random, sys, statistics as st
from multiprocessing import Pool
import joined_tasks as j, joined_tasks_limits as l
from cuts_read import D
PARTS = None


def job(a):
    global PARTS
    if PARTS is None: PARTS = l.everything()
    note, pairs, i = a; x, y = pairs[i]; f0, b0 = note["parts"]; k = note["kind"]; F, B = PARTS["front"], PARTS["back"]; T = l.SECONDS
    fit = l.fitting((x, y), PARTS, False); own = (f0, b0) in fit
    def right(f, b, x, y):
        v = j.run(F[f][1], x, seconds=T); return v is not None and j.run(B[b][1], x, v, seconds=T) == y
    rest = [p for n, p in enumerate(pairs) if n != i]
    other_job = lambda f, b: not all(right(f, b, *p) for p in rest)
    fr = [f for f, b in fit if b == b0 and f != f0]; ba = [b for f, b in fit if f == f0 and b != b0]; both = [(f, b) for f, b in fit if f != f0 and b != b0]
    return dict(kind=k, own=own, fronts=len(fr), backs=len(ba), both=len(both), fronts_job=sum(other_job(f, b0) for f in fr), backs_job=sum(other_job(f0, b) for b in ba),
                both_job=sum(other_job(f, b) for f, b in both[:40]))


if __name__ == "__main__":
    fam = j.families_of(sorted((D / "given/stream").glob("*[0-9].npz"))); rng = random.Random(7)
    jobs = [(n, p, rng.randrange(10)) for n, p in ((q[0][r], q[1][r]) for q in fam for r in (0,)) ]; jobs = rng.sample(jobs, int(sys.argv[2]))
    with Pool(int(sys.argv[1]), j.start, (D / "given", j.RE_ARC, None)) as p: R = list(p.imap_unordered(job, jobs))
    json.dump(R, open(D / "fits.json", "w")); n = len(R); pc = lambda c: f"{100*sum(map(bool,c))/n:.1f}% ({sum(map(bool,c))}/{n})"
    print("pairs", n, "own programme found within the time", pc([r["own"] for r in R]))
    print("another front fits too", pc([r["fronts"] for r in R]), "... with another job", pc([r["fronts_job"] for r in R]))
    print("another back fits too ", pc([r["backs"] for r in R]), "... with another job", pc([r["backs_job"] for r in R]))
    print("other front or other back", pc([r["fronts"] or r["backs"] for r in R]), "... with another job", pc([r["fronts_job"] or r["backs_job"] for r in R]))
    print("any other program at all", pc([r["fronts"] or r["backs"] or r["both"] for r in R]), "... with another job", pc([r["fronts_job"] or r["backs_job"] or r["both_job"] for r in R]))
    print("median number of programs that fit", st.median(r["fronts"] + r["backs"] + r["both"] + 1 for r in R))
    for k in j.KINDS:
        q = [r for r in R if r["kind"] == k]
        if q: print(f"  {k:8} {len(q):4} other front {100*sum(bool(r['fronts_job']) for r in q)/len(q):.0f}%  other back {100*sum(bool(r['backs_job']) for r in q)/len(q):.0f}%")
