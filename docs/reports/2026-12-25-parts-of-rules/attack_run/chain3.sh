#!/bin/bash
cd $(dirname $0); export OMP_NUM_THREADS=4 PYTHONHASHSEED=0 EXAM=250 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
timeout 1500 nice -n 10 /data/minjun_dev/toy-NEO/arc/external/venv_mdl211/bin/python -B free.py ../design/out/long_list.pt 250 out/free_newact.json "new act" > out/free_newact.log 2>&1; echo "new act $? $(date +%T)"
touch out/free.done
