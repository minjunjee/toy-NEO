#!/bin/bash
# both arms one after the other, one process at a time
cd $(dirname $0); export OMP_NUM_THREADS=4
for a in list one; do timeout 1780 nice -n 10 /data/minjun_dev/toy-NEO/arc/external/venv_mdl211/bin/python -B pilot.py $a 1200 out/pilot_$a.json > out/pilot_$a.log 2>&1; echo "$a $? $(TZ=Asia/Seoul date +%H:%M)"; done
