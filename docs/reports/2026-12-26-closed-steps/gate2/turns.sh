#!/bin/bash
# turns.sh <card UUID> [minutes a turn, 50] : the whole second gate. Turns until all four arms have 3000 updates, each going on where it stopped; at 1500 or more it stops by the limit (marks right under 15 in all arms). Then the tables, all arms side by side. A turn that breaks ends it: call it again, it goes on.
cd "$(dirname "$0")"; U=$1; [ "$U" ] || { echo "the UUID of the card"; exit 1; }; export ARMS=${ARMS:-colour_cost colour_right few_cost few_right}
for k in 1 2 3 4 5 6 7 8; do
  ./go_gate2.sh ${2:-50} ${UPDATES:-3000} $U || { echo "a turn broke or the card was full, see logs/"; exit 2; }
  python3 - $ARMS <<'P'; r=$?; [ $r = 0 ] && continue; [ $r = 5 ] && break; exit $r
import re, sys
done, bad = [], []
for a in sys.argv[1:]:
    t = open(f"logs/gate2_{a}.txt").read(); i, n = map(int, re.findall(r"turn over at update (\d+) of (\d+)", t)[-1]); r = [float(x) for x in re.findall(r'marks right with \{"own first code": ([\d.]+)', t)]
    done.append(i >= n); bad.append(i >= 1500 and bool(r) and r[-1] < 15); print(a, i, "marks right", r)
if all(bad) and not all(done): print("STOP: under 15 in all arms"); sys.exit(1)
sys.exit(5 if all(done) else 0)
P
done
[ $r = 5 ] || { echo "eight turns were not enough, call it again"; exit 4; }
export CUDA_VISIBLE_DEVICES=$U OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True MIX=1 FIRST=${FIRST:-1000}
for a in $ARMS; do TAKE=${a#*_} NAME=_${a#*_} nice -n 5 /data/minjun_dev/toy-NEO/arc/external/venv_mdl211/bin/python -B tables.py ${a%_*} > logs/tables_$a.txt 2>&1 & done; wait
for a in $ARMS; do echo "$a $(grep -h '^  limits:' logs/gate2_$a.txt | tail -n 1)"; done; echo "second gate over $(TZ=Asia/Seoul date '+%F %T')"
