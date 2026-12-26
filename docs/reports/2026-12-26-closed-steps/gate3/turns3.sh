#!/bin/bash
# turns3.sh <card UUID> [minutes a turn, 50] : the whole third gate. First the new parts of the exam on gate 2's finished networks of the same size (3 minutes each, once), for comparison. Then turns until all arms have 3000 updates, each going on where it stopped;
# at 1500 or more it stops by gate 2's limit (marks right under 15 in all arms). The examination comes with the last turn. A turn that breaks ends it: call it again, it goes on. If the card is short of memory between two turns it tries again every minute for an hour.
# After a hard kill (kill -9) the loaders of that arm live on: look for them (ps -eo pid,ppid,cmd | grep gate3.py, parent 1) and end them by their numbers before calling again.
cd "$(dirname "$0")"; U=$1; [ "$U" ] || { echo "the UUID of the card"; exit 1; }; export ARMS=${ARMS:-few_practice colour_practice}; PY=/data/minjun_dev/toy-NEO/arc/external/venv_mdl211/bin/python
for k in $(for a in $ARMS; do echo ${a%_*}; done | sort -u); do grep -q "\"updates\": 3000," gate3_on_gate2_${k}_right.json 2>/dev/null && continue
  grep -q "turn over at update 3000 of 3000" ../gate2/logs/gate2_${k}_right.txt || { echo "gate 2's arm ${k}_right is not finished, no comparison"; exit 2; }
  CUDA_VISIBLE_DEVICES=$U OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True NET=../gate2/gate2_${k}_right.pt nice -n 5 $PY -B gate3.py $k 1 3000 > logs/on_gate2_${k}_right.txt 2>&1 || { echo "the comparison broke, see logs/on_gate2_${k}_right.txt"; exit 2; }; done
for k in 1 2 3 4 5 6 7 8; do
  for w in $(seq 60); do ./go_gate3.sh ${2:-50} ${UPDATES:-3000} $U; e=$?; [ $e = 3 ] || break; sleep ${PAUSE:-60}; done; [ $e = 0 ] || { echo "a turn broke or the card was full for an hour, see logs/"; exit 2; }
  python3 - $ARMS <<'P'; r=$?; [ $r = 0 ] && continue; [ $r = 5 ] && break; exit $r
import re, sys
done, bad = [], []
for a in sys.argv[1:]:
    t = open(f"logs/gate3_{a}.txt").read(); i, n = map(int, re.findall(r"turn over at update (\d+) of (\d+)", t)[-1]); r = [float(x) for x in re.findall(r'marks right with \{"own first code": ([\d.]+)', t)]
    done.append(i >= n); bad.append(i >= 1500 and bool(r) and r[-1] < 15); print(a, i, "marks right", r)
if all(bad) and not all(done): print("STOP: under 15 in all arms"); sys.exit(1)
sys.exit(5 if all(done) else 0)
P
done
[ $r = 5 ] || { echo "eight turns were not enough, call it again"; exit 4; }
export CUDA_VISIBLE_DEVICES=$U OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True MIX=1 TAKE=right FIRST=${FIRST:-1000}
for a in $ARMS; do case ${a#*_} in practice) p=8 t=1;; untold) p=8 t=0;; *) p=0 t=0;; esac; PRACTICE=$p TELL=$t NAME=_${a#*_} nice -n 5 $PY -B tables3.py ${a%_*} ${TABLES:-402} > logs/tables_$a.txt 2>&1 & done; wait
for a in $ARMS; do echo "$a $(grep -h '^  limits' logs/gate3_$a.txt | tail -n 2)"; done; echo "third gate over $(TZ=Asia/Seoul date '+%F %T')"
