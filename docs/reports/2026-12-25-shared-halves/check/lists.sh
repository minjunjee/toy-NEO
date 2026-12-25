#!/bin/bash
cd "$(dirname "$0")"; export OMP_NUM_THREADS=4 PYTHONHASHSEED=0; PY="nice -n 5 /data/minjun_dev/toy-NEO/arc/external/venv_mdl211/bin/python -B"
$PY lists.py 56 training > out/lists_training.log 2>&1; $PY lists.py 56 evaluation > out/lists_evaluation.log 2>&1
