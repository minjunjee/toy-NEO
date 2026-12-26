import re, sys
done, bad = [], []
for a in sys.argv[1:]:
    t = open(f"logs/gate3_{a}.txt").read(); i, n = map(int, re.findall(r"turn over at update (\d+) of (\d+)", t)[-1]); r = [float(x) for x in re.findall(r'marks right with \{"own first code": ([\d.]+)', t)]
    done.append(i >= n); bad.append(i >= 1500 and bool(r) and r[-1] < 15); print(a, i, "marks right", r)
if all(bad) and not all(done): print("STOP: under 15 in all arms"); sys.exit(1)
sys.exit(5 if all(done) else 0)