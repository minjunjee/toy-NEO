"""Reading ONE pair with every part of the library known: is the likeliest front / back the true one? And do two pairs of one task get one name? Pairs of the outside code's stream."""
import json, random, sys, math
from multiprocessing import Pool
import joined_tasks as j, joined_tasks_limits as l
from cuts_read import D


def job(a):
    note, two = a; P = l.everything(); r = []
    for p in two:
        fit = l.fitting(p, P, True); r.append((l.likeliest(fit, "front", P), l.likeliest(fit, "back", P)) if fit else (None, None))
    f, b = note["parts"]; both = l.fitting(two[1], P, True, l.fitting(two[0], P, True)); g = (l.likeliest(both, "front", P), l.likeliest(both, "back", P)) if both else (None, None)
    return dict(front=r[0][0] == f, back=r[0][1] == b, whole=r[0] == (f, b), same_front=r[0][0] == r[1][0], same_back=r[0][1] == r[1][1], front2=g[0] == f, back2=g[1] == b, whole2=g == (f, b))


if __name__ == "__main__":
    fam = j.families_of(sorted((D / "given/stream").glob("*[0-9].npz"))); rng = random.Random(3)
    jobs = [(q[0][0], rng.sample(q[1][0], 2)) for q in rng.sample(fam, int(sys.argv[2]))]
    with Pool(int(sys.argv[1]), j.start, (D / "given", j.RE_ARC, None)) as p: R = list(p.imap_unordered(job, jobs))
    n = len(R); json.dump(R, open(D / "names_right.json", "w"))
    for k in R[0]: s = sum(r[k] for r in R); print(f"{k:11} {100*s/n:.1f}% ({s}/{n})  +-{196*math.sqrt(s/n*(1-s/n)/n):.1f}")
