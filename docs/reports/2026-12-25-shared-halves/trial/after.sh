#!/bin/bash
# after the runs: ARC's own tasks (all checkpoints) and what was lost (single operations, colour exchanges). One process at a time.
cd "$(dirname "$0")"; export OMP_NUM_THREADS=4 PYTHONHASHSEED=0; PY="nice -n 5 /data/minjun_dev/toy-NEO/arc/external/venv_mdl211/bin/python -B"
until [ $(grep -c "all done" out/queue.log) -ge 2 ]; do sleep 5; done
L100=/data/minjun_dev/toy-NEO/runs_mdlarc/neo-on-arc-base-spliced-off-bank-choice-then-act-all6-s42-d384-e330/pretrain/tiny.epoch100.pt
for N in A B C A2; do GIB=6 timeout 900 $PY arc_tasks.py out/$N.pt $N > out/$N.arc.log 2>&1; echo "$N arc $?" >> out/queue.log; done
GIB=6 timeout 900 $PY arc_tasks.py $L100 long100 > out/long100.arc.log 2>&1; echo "long100 arc $?" >> out/queue.log
for N in A A2 C; do for W in early_gate measure_operations; do timeout 1500 $PY lost.py $N $W > out/$N.$W.log 2>&1; echo "$N $W $? $(TZ=Asia/Seoul date +%H:%M)" >> out/queue.log; done; done; echo "after done" >> out/queue.log
