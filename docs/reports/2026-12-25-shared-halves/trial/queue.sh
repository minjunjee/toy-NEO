#!/bin/bash
# A, B, C one after the other, one process on GPU 2 at a time; each: train 6,000 steps, then the exam. Starts nothing while less than 23 GiB are free (14 for this, 8 to leave)
cd "$(dirname "$0")"; export OMP_NUM_THREADS=4 PYTHONHASHSEED=0; PY="nice -n 5 /data/minjun_dev/toy-NEO/arc/external/venv_mdl211/bin/python -B"
room() { while [ $(nvidia-smi --id=GPU-37da427c-e23c-7d0f-9283-075083ce9ac9 --query-gpu=memory.free --format=csv,noheader,nounits) -lt 23500 ]; do sleep 20; done; }
for J in "$@"; do IFS=: read ARM STEPS NAME PARTS <<< "$J"
  room; timeout 6000 $PY trial.py $ARM $STEPS $NAME > out/$NAME.log 2>&1; echo "$NAME trained $? $(TZ=Asia/Seoul date +%H:%M)" >> out/queue.log
  room; GIB=8 timeout 2400 $PY measure.py out/$NAME.pt $NAME $PARTS > out/$NAME.measure.log 2>&1; echo "$NAME measured $? $(TZ=Asia/Seoul date +%H:%M)" >> out/queue.log
done; echo "all done" >> out/queue.log
