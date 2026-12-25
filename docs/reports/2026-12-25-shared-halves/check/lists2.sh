#!/bin/bash
cd "$(dirname "$0")"; export OMP_NUM_THREADS=4 PYTHONHASHSEED=0; PY="nice -n 5 /data/minjun_dev/toy-NEO/arc/external/venv_mdl211/bin/python -B"
$PY lists2.py 56 training > out/lists2_training.log 2>&1; $PY valid2.py 56 > out/valid2.log 2>&1; $PY lists2.py 56 evaluation > out/lists2_evaluation.log 2>&1
