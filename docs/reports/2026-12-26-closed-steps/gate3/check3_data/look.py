"""look.py <gate2 | gate3> <seed> <count at the start> <batches> <PRACTICE> <out>   What the real loader puts into the queue, with the settings of the run (no SMOKE). The practised tasks drawn are noted beside it."""
import sys, os, pickle, time
WHO, SEED, START, N, PR, OUT = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5], sys.argv[6]
HERE_ = os.path.dirname(os.path.abspath(__file__)); GATE = HERE_ + "/../" + WHO; os.environ.update(TAKE="right", FIRST="1000", MIX="1", PRACTICE=PR, TELL="1", WEIGHT=".1", CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1")
f_ = os.path.abspath(GATE) + f"/{WHO}.py"; sys.argv = [f_, "few", "1", "3000"]; __file__ = f_; t_ = open(f_).read(); exec(compile(t_[:t_.rindex('if __name__ == "__main__":')], f_, "exec"))
assert TASKS == 24 and DEV == "cuda"
EASY = [g for g in D["train"] if one_colour(g)]; NOTES = []
if WHO == "gate3":
    old_p = practised
    def practised(r):
        g = old_p(r); NOTES.append([(WORDS[a.word], a.choice, a.deed, a.task, a.k, a.colour, [(x.copy(), y.copy(), m_.copy()) for x, y, m_ in a]) for a in g]); return g
class Got(list):
    def put(s, x, timeout=None): s.append(pickle.loads(x)); NOW[0] = START + len(s)
    def is_set(s): return len(s) >= N
q = Got(); NOW[0] = START; t = time.time(); loader(SEED, q, q)
pickle.dump((list(q), NOTES), open(OUT, "wb")); print(WHO, SEED, START, PR, len(q), "batches", round(1000 * (time.time() - t) / N), "ms each", "easy", len(EASY))
