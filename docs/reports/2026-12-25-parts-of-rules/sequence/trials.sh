#!/bin/bash
cd $(dirname $0)
for f in written own joined marked alone; do OMP_NUM_THREADS=4 timeout 1750 nice -n 10 /data/minjun_dev/toy-NEO/arc/external/venv_mdl211/bin/python -B trial.py $f 300 out/trial_$f.json > out/trial_$f.log 2>&1; echo "$f $? $(TZ=Asia/Seoul date +%H:%M)"; done
