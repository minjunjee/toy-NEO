#!/bin/bash
# one process on GPU 2 at a time; waits for arm B at double length (already running, its number is given)
cd "$(dirname "$0")"; export OMP_NUM_THREADS=4 PYTHONHASHSEED=0; PY="nice -n 5 /data/minjun_dev/toy-NEO/arc/external/venv_mdl211/bin/python -B"
room() { while [ $(nvidia-smi --id=GPU-37da427c-e23c-7d0f-9283-075083ce9ac9 --query-gpu=memory.free --format=csv,noheader,nounits) -lt 23500 ]; do sleep 20; done; }
while kill -0 $1 2>/dev/null; do sleep 5; done
room; $PY remeasure.py B2=b2/out/B2.pt > out/remeasure_B2.log 2>&1
room; (cd mix && $PY trial.py A 9000 mix > out/mix.log 2>&1)
room; $PY remeasure.py mix=mix/out/mix.pt > out/remeasure_mix.log 2>&1
for W in early_gate measure_operations; do room; (cd mix && timeout 1500 $PY lost.py mix $W > out/mix.$W.log 2>&1); done
echo finished > out/queue.done
