"""One fixed list of questions for every run and epoch. CPU. Sets (key = (set, task, ..)):
  loo     evaluation task, demonstration j asked from all the others, 4 views (0 upright in own colours; 1 to 3 turned and recoloured). These pairs were TRAINING questions.
  one     evaluation task, demonstration j asked from demonstration i alone, upright
  new     4 new grids of each of the 400 training tasks, its own pairs shown (lists-new.json: not in the training file), upright
  few     the 507 other training tasks, up to 3 pairs asked from the others, upright. Training questions.
  unseen  2,721 BARC tasks that none of these runs trained on: 4 pairs shown, the fifth asked, upright
  test    the 419 evaluation questions, 16 views, one demonstration left out a view as in the evaluation. FOR DESCRIBING ONLY.
A colour that only the asked output has keeps its name, as in training (context_palette.select_rearc)."""
import json, pickle, sys, random
from pathlib import Path
C = Path(__file__).resolve().parent; W = Path("/data/minjun_dev/toy-NEO/arc/external/mdl_work")
sys.path.insert(0, str(W / "neo_on_arc_rearc_s42/src"))
import common; from pair_identity import schedule_seed, leave_one_out
A = W / "neo_on_arc_rearc_s42/assets"; ch, sol = (json.loads((A / f"{n}.json").read_text()) for n in ("challenges", "solutions"))
L = json.loads(Path("/data/minjun_dev/toy-NEO/runs_mdlarc/colour_codes/lists-new.json").read_text()); OWN, NEW = L["own"], L["unseen"]
barc = json.loads((W / "assets_barc2721/challenges.json").read_text())
of = lambda g: {c for r in g for c in r}
def recolour(pairs, x, only, seed):
    seen = of(x).union(*(of(p["input"]) | of(p["output"]) for p in pairs)); legal = [c for c in range(10) if c not in only - seen]
    return common.random_color_mapping(legal, schedule_seed(7, *seed), destination_colors=legal).tolist()
Q = []
def add(key, pairs, x, y, view=0, colours=None): Q.append(dict(key=key, pairs=pairs, x=x, y=y, view=view, colours=colours))
ev = sorted(sol)
for t in ev:
    d = ch[t]["train"]
    for j, p in enumerate(d):
        rest = [q for i, q in enumerate(d) if i != j]
        for v in range(4):
            k = ("loo", t, j, v); r = random.Random(schedule_seed(7, *k))
            add(k, rest, p["input"], p["output"], *( (0, None) if v == 0 else (r.randrange(1, 8), recolour(rest, p["input"], of(p["output"]), k))))
        for i, q in enumerate(d):
            if i != j: add(("one", t, j, i), [q], p["input"], p["output"])
    everything = set().union(*(of(p["input"]) | of(p["output"]) for p in d))
    for n, (p, y) in enumerate(zip(ch[t]["test"], sol[t])):
        for v in range(16):
            shown = [d[i] for i in leave_one_out(range(len(d)), visit=v, seed=schedule_seed(42, t, n))]
            add(("test", t, n, v), shown, p["input"], y, v % 8, recolour(shown, p["input"], everything, ("test", t, n, v)) if v else None)
for t in sorted(OWN):
    for n, p in enumerate(NEW[t][:4]): add(("new", t, n), OWN[t], p["input"], p["output"])
for t in sorted(set(ch) - set(sol)):
    d = ch[t]["train"]
    for j, p in enumerate(d[:3]): add(("few", t, j), [q for i, q in enumerate(d) if i != j], p["input"], p["output"])
for t in sorted(k for k in barc if k.startswith("barc")): add(("unseen", t), barc[t]["train"][:4], barc[t]["train"][4]["input"], barc[t]["train"][4]["output"])
import collections; print(len(Q), collections.Counter(q["key"][0] for q in Q)); pickle.dump(Q, open(C / "lists.pkl", "wb"))
