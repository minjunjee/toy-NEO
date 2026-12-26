#!/bin/bash
# the whole gate: turns of 50 minutes until both arms have 3000 updates; at 1500 or more it stops by the limit of DESIGN.md, section 5 (marks right under 15 in both arms)
cd "$(dirname "$0")"
for k in 1 2 3 4 5; do
  ./go_gate.sh ${1:-50} 3000
  python3 - <<'P' || break
import re, sys
done, bad = [], []
for a in ("whole", "half"):
    t = open(f"logs/gate_{a}.txt").read(); i, n = map(int, re.findall(r"turn over at update (\d+) of (\d+)", t)[-1]); r = [float(x) for x in re.findall(r'"own first code": ([\d.]+)', t)]
    done.append(i >= n); bad.append(i >= 1500 and r and r[-1] < 15); print(a, i, "marks right", r)
if all(bad) and not all(done): print("STOP: under 15 in both arms"); sys.exit(1)
sys.exit(all(done))
P
done
echo "gate over $(TZ=Asia/Seoul date '+%F %T')"
