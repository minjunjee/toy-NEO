"""Test families with exactly one new part (a front or a back of a program that was kept out), made with the outside code's own shard(). No evaluation answers."""
import sys, multiprocessing
from pathlib import Path
import joined_tasks as j
D = Path(__file__).resolve().parent / "made"
G = {"new front": 4, "new back": 4}
if __name__ == "__main__":
    jobs = [(D / "test" / f"{g.replace(' ', '_')}_{i:02d}.npz", g, n, f"joined-v2 {g} {i}") for g, n in G.items() for i in range(15)]
    jobs = [q for q in jobs if not q[0].exists()]
    with multiprocessing.Pool(int(sys.argv[1]), j.start, (D, j.RE_ARC, j.EVALUATION)) as p:
        for r in p.imap_unordered(j.shard, jobs): print(r, flush=True)
