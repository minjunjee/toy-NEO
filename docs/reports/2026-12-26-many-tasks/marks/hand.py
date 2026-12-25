"""Hand-made tasks: one operation of our library on the grids of one family (families.py). Which operation is told by four pairs, and the answers."""
import pickle, random, sys, functools
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent; sys.path.append("/data/minjun_dev/toy-NEO/arc/external/mdlARC_neo_bank/src")
import bank, kinds, ops
from bank_practice import KINDS, HELD_OUT
OPS, FAM = bank._OPS, pickle.load(open(H / "families.pkl", "rb")); TABLE = np.load(H / "families.npz")["table"]; NUMBER = {o: i for i, o in enumerate(OPS)}
SELF = np.array([[bank.mark(np.array(g, np.int8)) for g in gs] for _, gs in FAM], np.uint32)
PRACTISED = np.array([kinds.general(o) in KINDS or kinds.general(o) in HELD_OUT or o[0] in ("turn", "exchange") for o in OPS])      # what the finished runs practised, and what was kept for their own test
@functools.lru_cache(200000)
def after(k, g, o):
    """operation number o on grid g of family k"""
    y = bank.result(ops.View(np.array(FAM[k][1][g], np.int8)), OPS[o]); return None if y is None else y.tolist()
def told(k, o, shown=(0, 1, 2, 3), asked=(4,)):
    """defined everywhere, changes every grid, no two shown pairs alike in the answer only, and every other operation that explains the four pairs gives the same on the asked grids"""
    t = TABLE[k]; at = list(shown) + list(asked)
    if (t[at, o] == 0).any() or (t[at, o] == SELF[k][at]).any(): return False
    rivals = (t[list(shown)] == t[list(shown), o][:, None]).all(0); return bool((t[list(asked)][:, rivals] == t[list(asked), o][:, None]).all())
def pairs(k, o, which=(0, 1, 2, 3)): return [{"input": FAM[k][1][g], "output": after(k, g, o)} for g in which]
