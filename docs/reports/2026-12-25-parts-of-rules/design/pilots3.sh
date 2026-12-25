#!/bin/bash
# the longer pair of trials, same test questions for both, one process at a time
cd $(dirname $0); export OMP_NUM_THREADS=4 EXAM=250 PYTHONHASHSEED=0
while pgrep -u $USER -f "design/capped.py" > /dev/null; do sleep 5; done
MIX=1,1,1 timeout 1790 nice -n 10 /data/minjun_dev/toy-NEO/arc/external/venv_mdl211/bin/python -B pilot3.py list 3000 out/long_list.json > out/long_list.log 2>&1; echo "list $? $(TZ=Asia/Seoul date +%H:%M)"
timeout 1790 nice -n 10 /data/minjun_dev/toy-NEO/arc/external/venv_mdl211/bin/python -B pilot3.py one 3000 out/long_one.json > out/long_one.log 2>&1; echo "one $? $(TZ=Asia/Seoul date +%H:%M)"
