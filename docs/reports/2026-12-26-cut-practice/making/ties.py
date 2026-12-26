"""Does the text of a piece leave a choice open on this grid? The verifiers take "the first" of a set, or "the largest" or "the commonest" among equals, and Python then takes what comes first in its memory. On the tasks a piece was cut
from that choice makes no difference; on foreign grids it can, and then nothing in the grids tells the answer. Here every set gets a random order (one order for all sets of one trial, so that a set taken twice is the same twice), and the
colours that the text does not name, 0 among them, get random names. An answer that stays the same in all trials is told by the text alone."""
from places import *
import random, re, signal
from cut import RE, NUM, isgrid, recolour, run

D = {}; exec(compile((RE / "dsl.py").read_text(), "dsl", "exec"), D); SALT = [0]; SETS = (set, frozenset)
def sh(c): return sorted(c, key=lambda e: hash((SALT[0], e))) if isinstance(c, SETS) else c
def values(e): return [v for r in e for v in r] if isinstance(e, tuple) else [v for v, _ in e]
_paint, _under, _pair, _papply = (D[k] for k in ("paint", "underpaint", "pair", "papply"))
D.update(first=lambda c: next(iter(sh(c))), last=lambda c: list(sh(c))[-1], totuple=lambda c: tuple(sh(c)), extract=lambda c, f: next(e for e in sh(c) if f(e)), order=lambda c, f: tuple(sorted(sh(c), key=f)),
         argmax=lambda c, f: max(sh(c), key=f, default=None), argmin=lambda c, f: min(sh(c), key=f, default=None), other=lambda c, v: D["first"](D["remove"](v, c)), color=lambda o: next(iter(sh(o)))[0],
         mostcommon=lambda c: max(sh(set(c)), key=c.count), leastcommon=lambda c: min(sh(set(c)), key=c.count), mostcolor=lambda e: (lambda v: max(sh(set(v)), key=v.count))(values(e)), leastcolor=lambda e: (lambda v: min(sh(set(v)), key=v.count))(values(e)),
         colorfilter=lambda o, v: frozenset(x for x in o if next(iter(sh(x)))[0] == v), paint=lambda g, o: _paint(g, sh(o)), underpaint=lambda g, o: _under(g, sh(o)), pair=lambda a, b: _pair(sh(a), sh(b)), papply=lambda f, a, b: _papply(f, sh(a), sh(b)),
         merge=lambda cs: type(cs)(e for c in sh(cs) for e in sh(c)), combine=lambda a, b: type(a)((*sh(a), *sh(b))))
_made = {}
class Late(Exception): pass
def _late(*a): raise Late()
def mixed(source, g, salt, limit=2.):
    """what the text makes of the grid when the sets are ordered by this salt"""
    if source not in _made: _made[source] = compile(source, "piece", "exec"), "y" + str(source.count("\n"))
    code, last = _made[source]; env = dict(D); env["I"] = g; SALT[0] = salt; v = None; old = signal.signal(signal.SIGALRM, _late)
    try: signal.setitimer(signal.ITIMER_REAL, limit); exec(code, env); v = env[last]; signal.setitimer(signal.ITIMER_REAL, 0)
    except Exception: v = None
    finally: signal.setitimer(signal.ITIMER_REAL, 0); signal.signal(signal.SIGALRM, old)
    return v if isgrid(v) else None
def named(source): return sorted({NUM[x] for x in re.findall(r"\b[A-Z_]+\b", source) if x in NUM and 0 <= NUM[x] <= 9})
def told(source, g, y, trials=24):
    """Is y the answer of the text whatever order its sets have and whatever the colours are called that it does not name?"""
    r = random.Random(str(g)); free = [c for c in range(10) if c not in named(source)]
    for n in range(trials):
        to = {c: c for c in range(10)}
        if n % 2: p = free[:]; r.shuffle(p); to |= dict(zip(free, p))
        if mixed(source, recolour(g, to), r.getrandbits(60)) != recolour(y, to): return False
    return True
