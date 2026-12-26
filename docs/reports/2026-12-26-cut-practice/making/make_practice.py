"""bank_practice.py of the run with the cut list, made from the one of the finished run (neo_on_arc_rearc_bank_all6_s42/src). Every passage must stand there exactly once, or this stops."""
from places import *
t=open(SRC/"bank_practice.py").read()
def put(a,b):
    global t; assert t.count(a)==1,(t.count(a),a[:80]); t=t.replace(a,b)
put('from __future__ import annotations\n\nimport random\n','from __future__ import annotations\n\nimport random\nfrom pathlib import Path\n')
put('from bank import Bank\n','from bank import Bank, mark\n')
put('CELLS_A_SEQUENCE, FLOOR, FADE = "bank-practice-v3", 1500, 0.1, 0.5','CELLS_A_SEQUENCE, FLOOR, FADE = "bank-practice-v3", 1500, 0.1, 0.5\nMOST = 3          # no operation gets more than MOST times the mean share, however hard it is')
put('DRAWN = KINDS + SIMPLE\n','''# The list of this run is not ours. cut_list.json (final_list.py) was made by a program: it cut the verifiers of the 400 training tasks at every grid they compute and kept what lists of two or more tasks can use.
# "found": those of our 27 kinds that the cut finds by itself (their own code is used, it exists in all ten colours). "pieces": columns of pieces.npz, only on grids where the piece leaves no choice open (told.py). Our other kinds are never practised; KINDS and SIMPLE stay whole for the measuring tools.
import json
_list = json.loads((Path(__file__).resolve().parent / "cut_list.json").read_text()); _deep = lambda x: tuple(map(_deep, x)) if isinstance(x, list) else x
_cut = np.load(Path(__file__).resolve().parent / "pieces.npz"); HOME = [set(h.split()) for h in _cut["home"].tolist()]
FOUND, WIDE, WIDE_HELD = tuple(k for k in KINDS + SIMPLE if k in set(map(_deep, _list["found"]))), tuple(("piece", n) for n in _list["pieces"]), tuple(("piece", n) for n in _list["held"]); assert len(FOUND) == len(_list["found"])
DRAWN = FOUND + WIDE
''')
a=t.index('HELD_OUT = ((');b=t.index('\n',a); t=t[:a]+'HELD_OUT = tuple(map(_deep, _list["held kinds"]))          # those of our kinds that are kept back; the measuring tools run them by our own code, so the pieces stand apart\nKEPT_BACK = HELD_OUT + WIDE_HELD          # never practised, and no question shows what one of them would make as well'+t[b:]
t=t.replace("DRAWN + HELD_OUT if k in HELD_OUT or never","DRAWN + KEPT_BACK if k in KEPT_BACK or never")
put('    if kind[0] == "exchange": return without_exchanges(task)\n','    if kind[0] == "exchange": return without_exchanges(task)\n    if kind[0] == "piece" and task in HOME[kind[1]]: return True          # never on the tasks it was cut from or can write\n')
put('    w = FLOOR + 1 - kept[0] / kept[1].clamp(min=1); return (w / w.sum()).tolist()','''    w = FLOOR + 1 - kept[0] / kept[1].clamp(min=1); w = w / w.sum()
    for _ in range(4): w = w.clamp(max=MOST / len(w)); w = w / w.sum()
    return w.tolist()''')
put('works = self.every = {k: [] for k in DRAWN + HELD_OUT}','every = tuple(dict.fromkeys(DRAWN + KEPT_BACK + KINDS + SIMPLE)); works = self.every = {k: [] for k in every}')
put('self.drawable = [i for k in DRAWN for i in works[k]]','self.drawable = [i for k in KINDS + SIMPLE for i in works[k]]          # the rows of bank_pool.npz, as in the finished run')
put('        self.task = b.task; met =','''        m, first = len(b.grids), len(b.ops); assert grown or m == 1738; same, table, steady = np.array([mark(g) for _, g in b.grids], np.uint32), _cut["table"][:m], _cut["steady"][:m]; b.ops = b.ops + [("piece", n) for n in range(table.shape[1])]
        assert (table[steady] != 0).all() and (table != same[:, None])[steady].all() and len(_cut["table"]) == 14044; b.table = np.hstack([b.table, np.where(np.isin(np.arange(table.shape[1]), _list["pieces"] + _list["held"]), table, 0)]); b.where = list(b.where) + [np.flatnonzero(s) for s in steady.T]
        for n in (*_list["pieces"], *_list["held"]): works["piece", n] = self.members["piece", n] = [first + n]
        self.drawable = [i for k in DRAWN for i in works[k]]; at = _cut["at"]; ends = np.cumsum(_cut["shape"].astype(int).prod(1)); cells = _cut["cells"]
        self._made = {(int(g), first + int(n)): cells[e - h * w: e].reshape(h, w) for (g, n), (h, w), e in zip(at, _cut["shape"].astype(int), ends) if g < m}; self.first = first
        self._readings = {first + n: (np.flatnonzero(steady[:, n]), _cut[f"readings{n}"]) for n in _list["pieces"]}          # what else its pairs could mean: any practised piece from any side, in other colours. 1 the same answer, 0 another, 2 none
        self.task = b.task; met =''')
put('met = {k: np.array([not never(k, t) for t in b.task]) for k in DRAWN}','met = {k: np.array([not never(k, t) for t in b.task]) for k in every}')
t=t.replace('b.where[i][met[k][b.where[i]]] for k in DRAWN for i in works[k]}','b.where[i][met[k][b.where[i]]] for k in every for i in works[k] if b.where[i] is not None}').replace('b.where[i][~met[k][b.where[i]]] for k in DRAWN for i in works[k]}','b.where[i][~met[k][b.where[i]]] for k in every for i in works[k] if b.where[i] is not None}')
put('for n, k in enumerate(DRAWN + HELD_OUT): self.kind[works[k]] = n','for n, k in enumerate(every): self.kind[works[k]] = n')
put('sum(x.size for g in (*shown, asked) for x in b.pair(g, op)) <= CELLS_A_SEQUENCE','sum(x.size for g in (*shown, asked) for x in self.grids_of(g, op)) <= CELLS_A_SEQUENCE')
put('''    def pair(self, grid: int, op: int) -> dict:
        x, y = self.bank.pair(grid, op);''','''    def grids_of(self, grid: int, op: int): return (self.bank.grids[grid][1], self._made[grid, op]) if op >= self.first else self.bank.pair(grid, op)

    def pair(self, grid: int, op: int) -> dict:
        x, y = self.grids_of(int(grid), int(op));''')
put('            if len(shown) == many and sum(','            if len(shown) == many and self._told(op, shown, asked) and sum(')
put('    def draw(self, seed: int,','''    def _told(self, op: int, shown: list, asked: int) -> bool:
        """Of a piece: is there no practised piece, seen from any side or in other colours, that explains every shown pair and answers otherwise? (Our own kinds stand in the table in all colours and directions, there `rivals` sees to it.)"""
        if op not in self._readings: return True
        at, code = self._readings[op]; i = np.searchsorted(at, [*shown, asked]); return not ((code[i[:-1]] == 1).all(0) & (code[i[-1]] == 0)).any()

    def draw(self, seed: int,''')
compile(t,"bank_practice","exec"); (MADE/"bank_practice.py").write_text(t); print("made")
