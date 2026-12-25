"""Hand-found lists of two or more operations whose operations are ALL practised in the new run: the ceiling of mark 7 without a private step."""
import json, sys; from pathlib import Path
sys.dont_write_bytecode = True
T = Path("/tmp/claude-1005/-home-minjun-dev-probefree-darkhole-/6fc75ba4-ff2e-53f3-9940-d34b112b8298/scratchpad/lists_best/tree/mdlARC_neo_bank_beside/src"); sys.path.insert(0, str(T))
import kinds, bank_practice as BP
h = json.loads(Path("/home/minjun_dev/toy-NEO/scripts/arc/lists/hand_lists.json").read_text())
tup = lambda o: tuple(tuple(x) if isinstance(x, list) else x for x in o)
drawn, both = set(BP.DRAWN), {}
print(len(h), "tasks with a hand list,", next(iter(h.items())))
for t, v in h.items():
    for l in v["lists"]:
        ks = [kinds.general(tup(o)) for o in l["ops"]]
        n = sum(k in drawn for k in ks)
        both.setdefault(t, []).append((len(ks), len(ks) - n, l.get("bg"), l.get("unseen"), l["ops"]))
two = {t: [x for x in v if x[0] >= 2 and x[1] == 0] for t, v in both.items()}; two = {t: v for t, v in two.items() if v}
one = {t for t, v in both.items() if any(x[0] == 1 and x[1] == 0 for x in v)}
priv = {t for t, v in both.items() if any(x[0] >= 2 and x[1] == 1 for x in v)} - set(two)
print("tasks with a list of 2+ operations, all practised:", len(two), "| of them with a single-operation list too", len(set(two) & one), "| tasks one practised operation writes", len(one), "| 2+ with exactly one not practised", len(priv))
for t, v in two.items(): print(t, h[t].get("held"), h[t].get("kind"), v[0][2:], len(v))
