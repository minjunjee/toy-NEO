#!/bin/bash
cd "$(dirname "$0")"; export OMP_NUM_THREADS=4 PYTHONHASHSEED=0; PY="nice -n 5 /data/minjun_dev/toy-NEO/arc/external/venv_mdl211/bin/python -B"; R=/data/minjun_dev/toy-NEO/runs_mdlarc
free() { [ $(nvidia-smi --id=GPU-37da427c-e23c-7d0f-9283-075083ce9ac9 --query-gpu=memory.free --format=csv,noheader,nounits) -ge 16000 ]; }
go() { until free; do sleep 10; done; timeout 1500 "$@"; }
for N in A2 A start; do F=out/$N.pt; [ $N = start ] && F=$R/neo-on-arc-base-spliced-off-bank-all6-s42-d384-e330/pretrain/tiny.pt; GIB=6 go $PY arc_tasks.py $F $N > out/$N.arc.log 2>&1; echo "$N arc $? $(date +%H:%M)"; done
for N in start B C A2; do go $PY lost.py $N early_gate > out/$N.gate.log 2>&1; echo "$N gate $? $(date +%H:%M)"; done
for N in start A A2 C B; do go $PY lost.py $N measure_operations > out/$N.ops.log 2>&1; echo "$N ops $? $(date +%H:%M)"; done
GIB=6 go $PY arc_tasks.py out/B.pt B > out/B.arc.log 2>&1; GIB=6 go $PY arc_tasks.py out/C.pt C > out/C.arc.log 2>&1; GIB=6 go $PY arc_tasks.py $R/neo-on-arc-base-spliced-off-bank-choice-then-act-all6-s42-d384-e330/pretrain/tiny.epoch100.pt long100 > out/long100.arc.log 2>&1; echo "arc others $? $(date +%H:%M)"; echo finished
