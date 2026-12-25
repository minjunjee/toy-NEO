import collections, os, sys; sys.dont_write_bytecode = True
os.environ.update(CUDA_VISIBLE_DEVICES="", MDLARC_NEO_TWO_GRIDS="0"); H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H + "/a/src", H]
from two_grids import Steps
s = Steps(); f = collections.Counter(); fit = 0; ok = 0
for seed in range(2000):
    q = s.draw_numbers(seed); t = [g for at in (*q["shown"], q["asked"]) for g in s.grids(at, q["second"])]; n = 10 - len({int(c) for g in t for c in g.ravel()}); f[n] += 1; fit += max(max(g.shape) for g in t) <= 14; ok += n > 0 and max(max(g.shape) for g in t) <= 14 and sum(g.size for g in t) <= 700
print("free colours in a practice question", dict(sorted(f.items())), "| all sides at most 14:", fit, "| all three conditions of the trial", ok, "of 2000")
