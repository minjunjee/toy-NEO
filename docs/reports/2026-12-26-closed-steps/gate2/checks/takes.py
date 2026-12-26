"""how much room the rule `right` leaves: tasks where another tried code gets everything right, and what keeps it from being taken"""
import re, os; __file__ = os.path.abspath("tries.py"); t = open("tries.py").read(); t = t[:t.index('print("TAKE=cost, chosen')]; t += '''
z = {}
for x in stat:
    take, ez, k, u, own, okown, anyok, any4, took, c_, n_ = x
    if take == "right": z.setdefault((ez, k), []).append((okown, anyok, took, own))
for q, v in sorted(z.items()): v = np.array(v, float); a = v[:, 1] > 0; print("half easy" if q[0] else "all tasks", "place", q[1], "tasks", len(v), "| another tried code all right", int(a.sum()), "| of these taken", int((v[:, 2] * a).sum()), "| own also all right", int((v[:, 0] * a).sum()), "| own wrong and other right", int((a & (v[:, 0] == 0)).sum()), "of these taken", int((v[:, 2] * (a & (v[:, 0] == 0))).sum()))
'''
exec(compile(t, "tries.py", "exec"))
