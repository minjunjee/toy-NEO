"""The plan's 24 pieces as functions on grids, as usual and with every set walked in four other orders (the plan's own test for ties). Marks: the picture with -1 where a cell is not chosen."""
import collections, json, re, signal, sys
from pathlib import Path
sys.dont_write_bytecode = True
S = "/tmp/claude-1005/-home-minjun-dev-probefree-darkhole-/6fc75ba4-ff2e-53f3-9940-d34b112b8298/scratchpad"; HERE = S + "/new_tasks/pieces"; TREE = S + "/new_tasks_tree"
sys.path[:0] = [S + "/shared_halves/check", TREE + "/scripts/arc"]
import mine as M                                                    # the checker's own runner of the hand-written language: marks, value, turn, swap
import shared_pieces_practice as SP, shared_pieces as SH
RA = Path("/data/minjun_dev/toy-NEO/arc/re-arc"); PLAN = json.load(open(TREE + "/docs/reports/neo-on-arc/shared-pieces-practice.json"))
NUM = "ZERO ONE TWO THREE FOUR FIVE SIX SEVEN EIGHT NINE".split(); WAYS = ("UP", "DOWN", "LEFT", "RIGHT", "UNITY", "NEG_UNITY", "UP_RIGHT", "DOWN_LEFT")
C = [dict(id=q["id"], name=q["name"], text=q["text"], kind=q["gives"], tasks=sorted(q["tasks"])) for q in PLAN["choices"]]
TOLD = {"general 2": ("SEVEN", NUM), "general 18": ("TWO", NUM), "general 22": ("THREE", NUM), "short 15": ("RIGHT", WAYS)}
A = []                                                              # an act for every colour or direction that it can be told
for q in PLAN["acts"]:
    for t in TOLD[q["id"]][1] if q["id"] in TOLD else [None]:
        A.append(dict(id=q["id"], name=q["name"], told=t, text=q["text"] if t is None else re.sub(rf"\b{TOLD[q['id']][0]}\b", t, q["text"]), kind=q["takes"], tasks=sorted(q["tasks"])))
LANG = [SH.language("general", RA, None)] + [SP.walked(SH.language("general", RA, None), n) for n in range(4)]
for l in LANG: l.names.setdefault("UP_RIGHT", (-1, 1)); l.names.setdefault("DOWN_LEFT", (1, -1)); l.names.setdefault("NEG_UNITY", (-1, -1))
def body(text, act, lang):
    s = dict(lang.names); L = text.strip().split("\n"); exec(f"def part(I{', v0' if act else ''}):\n" + "".join("    " + l + "\n" for l in L) + f"    return {L[-1].split(' = ')[0]}", s); return s["part"]
FC = [[body(q["text"], False, l) for l in LANG] for q in C]; FA = [[body(q["text"], True, l) for l in LANG] for q in A]
def choose(i, x, settled=True):
    """marks of choice i, None where it says nothing (or a tie leaves it open)"""
    w = M.marks(x, M.run(FC[i][0], x, sec=0.3), C[i]["kind"])
    if w is None or not settled: return w
    return w if all(M.marks(x, M.run(f, x, sec=0.3), C[i]["kind"]) == w for f in FC[i][1:]) else None
def act(b, x, w, settled=True):
    v = M.value(w, A[b]["kind"]); y = M.run(FA[b][0], x, v, sec=0.3)
    if not M.legal(y) or y == x or y == w: return None
    return y if not settled or all(M.run(f, x, v, sec=0.3) == y for f in FA[b][1:]) else None
if __name__ == "__main__":
    x = ((0, 0, 0, 0, 0), (0, 3, 3, 0, 0), (0, 3, 3, 0, 2), (0, 0, 0, 0, 0), (0, 1, 0, 0, 0)); print(len(C), len(A))
    for i, q in enumerate(C): print(q["id"], q["name"], choose(i, x))
    w = choose(4, x)
    for b, q in enumerate(A): print(q["id"], q["name"], q["told"], act(b, x, w))
