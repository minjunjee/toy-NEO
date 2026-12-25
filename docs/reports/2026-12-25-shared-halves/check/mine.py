"""My own runner of Hodel's programs and of their halves; nothing of the colleague's or the plan's code is imported. Pictures: RE-ARC's own json files."""
import ast, collections, json, signal, sys
from pathlib import Path
sys.dont_write_bytecode = True
RA = Path("/data/minjun_dev/toy-NEO/arc/re-arc"); NS = {}
exec(compile((RA / "dsl.py").read_text(), "dsl.py", "exec"), NS)
PROG = {}
for f in ast.parse((RA / "verifiers.py").read_text()).body:
    if isinstance(f, ast.FunctionDef) and f.name.startswith("verify_"):
        L = [(s.targets[0].id, ast.unparse(s.value), {n.id for n in ast.walk(s.value) if isinstance(n, ast.Name)}) for s in f.body if isinstance(s, ast.Assign)]
        PROG[f.name[7:]] = (L, ast.unparse(f.body[-1].value))
class Late(Exception): pass
def _ring(*_): raise Late
signal.signal(signal.SIGPROF, _ring)
def run(f, *a, sec=0.3):
    try:
        signal.setitimer(signal.ITIMER_PROF, sec)
        try: r = f(*a)
        except Late: raise
        except Exception: r = None
        signal.setitimer(signal.ITIMER_PROF, 0); return r
    except Late: signal.setitimer(signal.ITIMER_PROF, 0); return None
def cut(task, var):
    """(front, back, lines of front, lines of back): I -> var, and (I, var) -> output"""
    L, out = PROG[task]
    def need(goal, given):
        want, keep = {goal}, []
        for n, t, names in reversed(L):
            if n in want and n != given: keep.append((n, t)); want |= names
        return keep[::-1], want
    f, _ = need(var, None); b, _ = need(out, var); made = []
    for args, lines, ret in (("I", f, var), (f"I, {var}", b, out)):
        s = dict(NS); exec(f"def part({args}):\n" + "".join(f"    {n} = {t}\n" for n, t in lines) + f"    return {ret}", s); made.append(s["part"])
    return made[0], made[1], len(f), len(b)
def whole(task):
    L, out = PROG[task]; s = dict(NS); exec("def part(I):\n" + "".join(f"    {n} = {t}\n" for n, t, _ in L) + f"    return {out}", s); return s["part"]
def legal(g): return isinstance(g, tuple) and 0 < len(g) <= 30 and all(isinstance(r, tuple) and len(r) == len(g[0]) and 0 < len(r) <= 30 and all(type(v) is int and 0 <= v <= 9 for v in r) for r in g)
at = lambda q: isinstance(q, tuple) and len(q) == 2 and type(q[0]) is int and type(q[1]) is int  # noqa: E731
obj = lambda t: isinstance(t, (frozenset, set)) and len(t) > 0 and all(isinstance(q, tuple) and len(q) == 2 and type(q[0]) is int and at(q[1]) for q in t)  # noqa: E731
def kind(v):
    if isinstance(v, (frozenset, set)) and v and all(at(q) for q in v): return "cells"
    if obj(v): return "object"
    if isinstance(v, (frozenset, set, tuple)) and len(v) and all(obj(t) for t in v): return "objects"
    return None
def marks(x, v, k):
    """the marked picture (-1: empty), None when the value is not a choice of the picture's own cells"""
    H, W = len(x), len(x[0]); on = {}
    if v is None or not isinstance(v, (frozenset, set, tuple)): return None
    if k == "cells":
        for q in v:
            if not at(q): return None
            if 0 <= q[0] < H and 0 <= q[1] < W: on[q] = x[q[0]][q[1]]
    else:
        for t in ([v] if k == "object" else v):
            if not obj(t): return None
            for c, (r, s) in t:
                if 0 <= r < H and 0 <= s < W:
                    if x[r][s] != c: return None
                    on[r, s] = c
    if not on or len(on) == H * W: return None
    return tuple(tuple(on.get((r, c), -1) for c in range(W)) for r in range(H))
def value(w, k, one=True, diag=True):
    """what an act gets from the marked picture"""
    cells = {(r, c): v for r, q in enumerate(w) for c, v in enumerate(q) if v != -1}
    if k == "cells": return frozenset(cells)
    if k == "object": return frozenset((v, p) for p, v in cells.items())
    left, out = dict(cells), []; near = [(0, 1), (1, 0), (0, -1), (-1, 0)] + ([(1, 1), (1, -1), (-1, 1), (-1, -1)] if diag else [])
    while left:
        p, v = left.popitem(); t, todo = {(v, p)}, [(p, v)]
        while todo:
            (r, c), u = todo.pop()
            for a, b in near:
                n = r + a, c + b
                if n in left and (not one or left[n] == u): z = left.pop(n); t.add((z, n)); todo.append((n, z))
        out.append(frozenset(t))
    return frozenset(out)
def pictures(task): return [(tuple(map(tuple, p["input"])), tuple(map(tuple, p["output"]))) for p in json.loads((RA / "re_arc/tasks" / f"{task}.json").read_text())]
def turn(g, w):
    if w & 4: g = tuple(zip(*g))
    for _ in range(w & 3): g = tuple(zip(*g[::-1]))
    return tuple(tuple(r) for r in g)
def unturn(g, w):
    for _ in range((4 - (w & 3)) % 4): g = tuple(zip(*g[::-1]))
    if w & 4: g = tuple(zip(*g))
    return tuple(tuple(r) for r in g)
def swap(g, s): return g if s is None else tuple(tuple(s[1] if c == s[0] else s[0] if c == s[1] else c for c in r) for r in g)
