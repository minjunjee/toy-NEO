#!/bin/bash
# waits for the measurement, looks at the first list model again with the finer exam, then trains the second list model with more questions "what stands between"
cd $(dirname $0); export OMP_NUM_THREADS=4; P="nice -n 10 /data/minjun_dev/toy-NEO/arc/external/venv_mdl211/bin/python -B pilot2.py list"
while kill -0 $1 2>/dev/null; do sleep 5; done
LOAD=out/pilot_list.pt timeout 600 $P 0 out/again_list.json > out/again_list.log 2>&1; echo "again $? $(TZ=Asia/Seoul date +%H:%M)"
MIX=1,1,3 timeout 1780 $P 1200 out/pilot_list_marks.json > out/pilot_list_marks.log 2>&1; echo "marks $? $(TZ=Asia/Seoul date +%H:%M)"
