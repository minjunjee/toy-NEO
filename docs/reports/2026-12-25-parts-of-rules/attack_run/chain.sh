#!/bin/bash
# one GPU process at a time: waits for the training trial, then the same questions again with an answer kept for each, then the list really written
cd $(dirname $0); export OMP_NUM_THREADS=4 PYTHONHASHSEED=0 EXAM=250 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; P="nice -n 10 /data/minjun_dev/toy-NEO/arc/external/venv_mdl211/bin/python -B"
while kill -0 $1 2>/dev/null; do sleep 3; done
LOAD=../design/out/long_list.pt timeout 1200 $P p3.py list 0 out/re_list.json > out/re_list.log 2>&1; echo "re list $? $(date +%T)"
LOAD=../design/out/long_one.pt timeout 1200 $P p3.py one 0 out/re_one.json > out/re_one.log 2>&1; echo "re one $? $(date +%T)"
timeout 600 $P free.py ../design/out/long_list.pt 10 out/free_try.json "pairing never met" > out/free_try.log 2>&1; echo "free try $? $(date +%T)"
timeout 1780 $P free.py ../design/out/long_list.pt 250 out/free.json "pairing never met" "practised" > out/free.log 2>&1; echo "free $? $(date +%T)"
