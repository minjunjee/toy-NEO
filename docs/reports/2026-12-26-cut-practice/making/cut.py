"""Cuts RE-ARC's 400 verifiers at every grid they compute on the way, into pieces that need one grid only (closed pieces: grid -> grid), runs every piece on foreign grids and puts together the pieces that act the same.
-> pieces.pkl, one to two minutes   (CPU only, reads only the 400 training tasks)"""
from places import *
import ast, collections, itertools, json, multiprocessing, pickle, random, re, signal
from pathlib import Path
import numpy as np
RE, ARC = Path("/data/minjun_dev/toy-NEO/arc/re-arc"), Path("/data/minjun_dev/toy-NEO/arc/ARC-AGI/data/training")
DSL = {}; exec(compile((RE / "dsl.py").read_text(), "dsl", "exec"), DSL)
SRC = ast.parse((RE / "verifiers.py").read_text())
HERE = WORK
NUM = {n: DSL[n] for n in DSL if isinstance(DSL[n], int) and not isinstance(DSL[n], bool)}
TASKS = [f.name[7:] for f in SRC.body if isinstance(f, ast.FunctionDef)]

class Late(Exception): pass
ARMED = [False]
def _late(*a):
    if ARMED[0]: raise Late()
def tup(g): return tuple(map(tuple, g))
def isgrid(v): return isinstance(v, tuple) and 0 < len(v) <= 30 and all(isinstance(r, tuple) and 0 < len(r) <= 30 and len(r) == len(v[0]) and all(type(c) is int and 0 <= c <= 9 for c in r) for r in v)

def statements(task):
    f = next(f for f in SRC.body if isinstance(f, ast.FunctionDef) and f.name == "verify_" + task); out = []
    for s in f.body:
        if isinstance(s, ast.Return): return out, s.value.id
        out.append((s.targets[0].id, ast.unparse(s.value), sorted({n.id for n in ast.walk(s.value) if isinstance(n, ast.Name) and re.fullmatch(r"x\d+|I", n.id)})))

def source(stmts, a, b):
    """the lines that make b of a alone, a renamed I, values renumbered; None when they need the input too"""
    of = {n: (t, d) for n, t, d in stmts}; need, todo = set(), [b]
    while todo:
        v = todo.pop()
        if v == a or v in need: continue
        if v == "I": return None
        need.add(v); todo += of[v][1]
    order = [n for n, _, _ in stmts if n in need]; name = {n: f"y{i}" for i, n in enumerate(order)} | {a: "I"}
    return "\n".join(f"{name[n]} = " + re.sub(r"\bx\d+\b|\bI\b", lambda m: name[m[0]], of[n][0]) for n in order)

_made = {}
def run(src, g, limit=0.5):
    """what a piece makes of a grid; None when it fails, takes too long or gives no grid"""
    if src not in _made: _made[src] = compile(src, "piece", "exec"), "y" + str(src.count("\n"))
    code, last = _made[src]; env = dict(DSL); env["I"] = g; v = None
    try:
        try:
            signal.signal(signal.SIGALRM, _late); ARMED[0] = True; signal.setitimer(signal.ITIMER_REAL, limit); exec(code, env); v = env[last]
        finally: ARMED[0] = False; signal.setitimer(signal.ITIMER_REAL, 0)
    except (Late, Exception): return None
    return v if isgrid(v) else None

def recolour(g, to): return tuple(tuple(to[c] for c in r) for r in g)
def swap(pairs):
    """a permutation of the ten colours that takes the first of every pair to the second"""
    to = dict(pairs); left = [c for c in range(10) if c not in to.values()]
    for c in range(10):
        if c not in to and c in left: to[c] = c; left.remove(c)
    for c in range(10):
        if c not in to: to[c] = left.pop(0)
    return to
def under(src, g, to, limit=0.5):
    """the piece with other colours in the place of its own: colours changed back, piece, colours changed"""
    back = {v: k for k, v in to.items()}; y = run(src, recolour(g, back), limit); return None if y is None else recolour(y, to)

def new_pairs(task, n=40):
    return json.loads((RE / f"re_arc/tasks/{task}.json").read_text())[:n]

def pieces_of(task):
    stmts, last = statements(task); own = json.loads((ARC / f"{task}.json").read_text())
    pics = [tup(p["input"]) for p in own["train"] + own["test"]] + [tup(p["input"]) for p in new_pairs(task, 4)]
    kept = None
    for g in pics:
        env = dict(DSL); env["I"] = g; signal.signal(signal.SIGALRM, _late); signal.setitimer(signal.ITIMER_REAL, 10)
        try:
            for n, t, _ in stmts: env[n] = eval(t, env)
        except Exception: continue
        finally: signal.setitimer(signal.ITIMER_REAL, 0)
        now = {n for n, _, _ in stmts if isgrid(env[n])}; big = {n for n in now if len(env[n]) > 2 or len(env[n][0]) != 2}
        kept = (now, big) if kept is None else (kept[0] & now, kept[1] | big)
    grids = ["I"] + [n for n, _, _ in stmts if kept and n in kept[0] & kept[1]]
    if last not in grids: grids.append(last)
    out = {}
    for j, b in enumerate(grids):
        for a in grids[:j]:
            s = source(stmts, a, b)
            if s: out[a, b] = s
    return task, grids, last, len(stmts), out

rng = random.Random(0)
def probes():
    files = sorted(ARC.glob("*.json")); rng.shuffle(files); out = []
    for f in files:
        d = json.loads(f.read_text()); g = [tup(p[k]) for p in d["train"] for k in ("input", "output")]
        g = [x for x in g if 9 <= len(x) * len(x[0]) <= 144 and len({c for r in x for c in r}) >= 2]
        if not g: continue
        x = rng.choice(g); bg = collections.Counter(c for r in x for c in r).most_common(1)[0][0]; cs = [c for c in sorted({c for r in x for c in r}) if c != bg and c]
        if len(out) % 4 != 3:                                       # three in four hold the colours 3 and 6, to which the pieces' own colours are changed
            rng.shuffle(cs); to = swap(list(zip(cs[:3], (3, 6, 8)))); x = recolour(x, to)
        out.append(x)
        if len(out) == 160: break
    return out
PROBES = probes()
CANON = (3, 6, 8)

def h(g): return 0 if g is None else (hash(g) & 0xFFFFFFFFFFFF) + 1
def colours_of(src):
    cs = sorted({NUM[n] for n in re.findall(r"\b[A-Z_]+\b", src) if n in NUM and 1 <= NUM[n] <= 9})
    if not cs: return ()
    out = []; free = [c for c in (9, 7, 5, 4, 2, 1, 3, 6, 8) if c not in cs]
    if not free: return tuple(cs)
    for c in cs:
        to = {i: i for i in range(10)}; to[c], to[free[0]] = free[0], c; n = 0
        for g in PROBES:                                            # the probes hold 3, 6 and 8: bring this colour in
            for x in (g, recolour(g, swap([(3, c)]))):
                a, b = run(src, x, .2), under(src, x, to, .2); n += a is not None and b is not None and a != b
            if n >= 2: out.append(c); break
    return tuple(out)

def act(src):
    cs = colours_of(src); rows = []
    for order in itertools.permutations(cs) if len(cs) <= 3 else [()]:
        to = swap(list(zip(order, CANON))); rows.append([h(under(src, g, to, .3)) for g in PROBES])
    return src, cs, np.array(rows, np.int64)

if __name__ == "__main__":
    with multiprocessing.Pool(80) as pool:
        cut = {t: (g, last, n, p) for t, g, last, n, p in pool.imap_unordered(pieces_of, TASKS)}
        srcs = sorted({s for v in cut.values() for s in v[3].values()}); print(len(cut), "tasks", sum(len(v[3]) for v in cut.values()), "closed pieces,", len(srcs), "different texts", flush=True)
        acts = {s: (c, r) for s, c, r in pool.imap_unordered(act, srcs, chunksize=2)}
    pickle.dump({"cut": cut, "acts": acts, "probes": PROBES}, open(HERE / "pieces.pkl", "wb")); print("done")
