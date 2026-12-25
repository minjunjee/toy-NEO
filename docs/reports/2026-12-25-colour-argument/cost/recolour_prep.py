"""Questions of part 4: for every training task two new grids and its last own pair (trained on), two random permutations p1, p2, and what the rule gives on the question in p2 when it names its colours as p1 calls them. -> recolour_questions.json"""
import multiprocessing, signal, sys
from common_counts import *
sys.path.insert(0, "/home/minjun_dev/toy-NEO/scripts/arc")
import mdl_edit_list as E
L = json.loads(LISTS.read_text()); put = lambda g, p: [[p[c] for c in row] for row in g]  # noqa: E731


def one(t):
    verifiers, = E.imported("verifiers"); f = getattr(verifiers, f"verify_{t}"); out = []
    def late(*_): raise TimeoutError
    signal.signal(signal.SIGALRM, late)
    def run(g):
        signal.setitimer(signal.ITIMER_REAL, 2)
        try: g = [list(r) for r in f(tuple(map(tuple, g)))]; return g if of(g) <= set(range(10)) else None
        except Exception: return None
        finally: signal.setitimer(signal.ITIMER_REAL, 0)
    asks = [("new", p) for p in L["unseen"][t][8:10]] + ([("own", L["own"][t][-1])] if len(L["own"][t]) > 1 else [])
    for n, (kind, p) in enumerate(asks):
        rng = random.Random(f"recolour {t} {n}"); p1, p2 = rng.sample(range(10), 10), rng.sample(range(10), 10); back = {b: a for a, b in enumerate(p1)}
        z = run([[back[p2[c]] for c in row] for row in p["input"]])
        out.append(dict(task=t, kind=kind, input=p["input"], output=p["output"], p1=p1, p2=p2, old=put(z, p1) if z else None))
    return out


if __name__ == "__main__":
    with multiprocessing.get_context("spawn").Pool(8) as pool: rows = [q for o in pool.imap(one, sorted(L["own"])) for q in o]
    (HERE / "recolour_questions.json").write_text(json.dumps(rows))
    print(len(rows), "questions; the program has no answer in the old colours for", sum(q["old"] is None for q in rows), "; the same answer in both", sum(q["old"] == put(q["output"], q["p2"]) for q in rows))
