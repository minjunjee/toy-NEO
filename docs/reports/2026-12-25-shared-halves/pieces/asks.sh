#!/bin/bash
# asks.sh <gpu uuid> <name=checkpoint[:search]> ...   one after the other; each under 5.5 GiB
cd "$(dirname "$0")"; export OMP_NUM_THREADS=4 PYTHONHASHSEED=0 GPU=$1 CAP=${CAP:-30000}; shift
for q in "$@"; do n=${q%%=*}; r=${q#*=}; c=${r%%:*}; s=""; [[ $r == *:search ]] && s=search
nice -n 5 /data/minjun_dev/toy-NEO/arc/external/venv_mdl211/bin/python -B ask.py $c $n $s > out/$n.ask.log 2>&1; done
