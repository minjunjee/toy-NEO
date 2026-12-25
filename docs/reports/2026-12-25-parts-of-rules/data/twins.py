"""A pairing kept back for the test: does another pairing, one the stream may hold, give all its ten outputs? Drawn as the test draws them, one usable task a draw."""
import json, math, random, sys
from multiprocessing import Pool
import joined_tasks as j
from cuts_read import D


def job(n):
    rng = random.Random(f"twins {n}"); way = j.ways("pairing never met")[0]
    for _ in range(60):
        for b, a in way(rng):
            t = j.MAKER.new_task(b, a, rng)
            if t: return dict(kind=a["kind"], twin=bool(j.MAKER.met_as(t)), parts=[b["front"], a["back"]])
    return None


if __name__ == "__main__":
    with Pool(int(sys.argv[1]), j.start, (D / "given", j.RE_ARC, None)) as p: R = [r for r in p.imap_unordered(job, range(int(sys.argv[2]))) if r]
    n = len(R); s = sum(r["twin"] for r in R); print(f"twin {s}/{n} = {100*s/n:.1f}% +-{196*math.sqrt(s/n*(1-s/n)/n):.1f}")
    u = {tuple(r["parts"]): r for r in R}.values(); s = sum(r["twin"] for r in u); print(f"different pairings {s}/{len(u)} = {100*s/len(u):.1f}%")
    for k in j.KINDS:
        q = [r for r in R if r["kind"] == k]
        if q: print("  ", k, sum(r["twin"] for r in q), "/", len(q))
