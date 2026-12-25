"""Small test groups made with the outside code's own shard(): pairings never met, as trained, three parts, new front/back. No evaluation answers: the group `evaluation` is not made."""
import sys, multiprocessing
import joined_tasks as j
from cuts_read import D
G = {"pairing never met": 10, "as trained": 6, "three parts": 2, "many sources": 1}
if __name__ == "__main__":
    jobs = [(D / "given/test" / f"{g.replace(' ', '_')}_{i:02d}.npz", g, n, f"joined-v2 {g} {i}") for g, n in G.items() for i in range(14)]
    jobs = [q for q in jobs if not q[0].exists()]
    with multiprocessing.Pool(int(sys.argv[1]), j.start, (D / "given", j.RE_ARC, j.EVALUATION)) as p:
        for r in p.imap_unordered(j.shard, jobs): print(r, flush=True)
