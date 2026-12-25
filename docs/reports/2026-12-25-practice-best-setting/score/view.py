"""Grids turned and recoloured. A view is (one of the 8 turns of mdl_edit_list.TURNS, the ten new colours or None)."""
from mdl_edit_list import TURNS
tup = lambda g: tuple(tuple(int(c) for c in r) for r in g)  # noqa: E731
size = lambda g: (len(g), len(g[0]))  # noqa: E731
BACK = {1: 3, 3: 1}
def recoloured(g, m): return g if m is None else tuple(tuple(m[x] for x in r) for r in g)
def there(g, v): return recoloured(tup(TURNS[v[0]](g)), v[1])
def back(g, v): return tup(TURNS[BACK.get(v[0], v[0])](recoloured(g, v[1] and tuple(v[1].index(c) for c in range(10)))))
def renaming(old, new, draw=None):
    """The ten new colours that bring the colours `old` to `new`; the others keep their colour as far as they can, or are drawn"""
    m = dict(zip(old, new)); free = [c for c in range(10) if c not in new]
    if draw: draw.shuffle(free); m |= dict(zip((c for c in range(10) if c not in old), free)); free = []
    for c in range(10):
        if c not in m and c in free: m[c] = c; free.remove(c)
    for c in range(10):
        if c not in m: m[c] = free.pop(0)
    return tuple(m[c] for c in range(10))
