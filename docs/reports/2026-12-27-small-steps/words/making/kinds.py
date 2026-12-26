"""What kind of paper a node is: seen by running, colours told from numbers by following how they are used."""
import sys
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from ordered import *
def kind(v):
    if v is ERR or v is None: return 'none'
    if isinstance(v, Fn): return 'view'
    if isinstance(v, bool): return 'yes/no'
    if isinstance(v, int): return 'int'
    if isinstance(v, frozenset):
        if not v: return 'empty'
        e = next(iter(v)); k = kind(e)
        return {'pair': 'cells', 'coloured cell': 'thing', 'int': 'list of int'}.get(k, 'list of ' + k)
    if isinstance(v, tuple):
        if not v: return 'empty'
        a = v[0]
        if len(v) == 2 and type(a) is int and type(v[1]) is int: return 'pair'
        if len(v) == 2 and type(a) is int and isinstance(v[1], tuple): return 'coloured cell'
        if type(a) is int: return 'list of int'
        if isinstance(a, tuple) and a and type(a[0]) is int and len(a) != 2 and all(isinstance(r, tuple) and len(r) == len(a) for r in v): return 'grid'
        if isinstance(a, tuple) and a and type(a[0]) is int and all(isinstance(r, tuple) and len(r) == 2 and type(r[1]) is int for r in v): return 'grid or list of pair'
        if len(v) == 2 and kind(a) != kind(v[1]): return f'({kind(a)}, {kind(v[1])})'
        return 'list of ' + kind(a)
    return type(v).__name__
