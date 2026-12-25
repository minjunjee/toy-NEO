"""Reason (a): two seeds of one kind against practised less plain, at the same epoch."""
from an import *; import a4
def d(r, p, e):
    z, q = load(r, e), load(p, e)
    if z is None or q is None: return
    print(f"  e{e:3} {r:10} less {p:8}", "  ".join(f"{s} {show(by_task(z['right'], s) - by_task(q['right'], s))}" for s in SETS), f" score from 16 views {a4.est(z) - a4.est(q):.1f}")
for e in (50, 100, 130, 131):
    print("two seeds of one kind")
    for r, p in (("plain43", "plain"), ("six43", "six"), ("replaced43", "replaced")): d(r, p, e)
    print("no practice, other reading"); d("six", "plain", e); d("six43", "plain43", e)
    print("practised less plain")
    for r, p in (("replaced", "plain"), ("replaced", "plain43"), ("replaced43", "plain"), ("replaced43", "plain43"), ("added", "plain"), ("added", "plain43"), ("bank", "six"), ("bank", "six43")): d(r, p, e)
