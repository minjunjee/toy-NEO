#!/bin/bash
# ./cpu.sh "<args>" ...   the same trainings on the CPU, 8 threads each, side by side in the background
W=$(cd "$(dirname "$0")" && pwd); cd $W; export OMP_NUM_THREADS=8 CUDA_VISIBLE_DEVICES=
for a in "$@"; do set -- $a; setsid nohup nice -n 10 /data/minjun_dev/toy-NEO/arc/external/venv_mdl211/bin/python -B train.py --dev cpu $a > logs/out_$2.txt 2>&1 < /dev/null & echo "$2 $!" >> logs/cpu_pids.txt; done
