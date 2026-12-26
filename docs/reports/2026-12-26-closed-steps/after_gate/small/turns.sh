#!/bin/bash
# turns.sh <card UUID> <name> <seed> [more arguments]   one small-world training to its end, in turns of 23 minutes
cd "$(dirname "$0")"; U=$1; N=$2; D=$3; shift 3
export CUDA_VISIBLE_DEVICES=$U OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for i in 1 2 3 4 5 6; do [ -f out/$N.done ] && break; nice -n 10 /data/minjun_dev/toy-NEO/arc/external/venv_mdl211/bin/python -B train.py --name $N --seed $D $(cat H_args.txt) "$@" >> logs/$N.out 2>&1 || { echo "$N failed"; tail -3 logs/$N.out; break; }; done
echo "$N over $(TZ=Asia/Seoul date '+%H:%M')"
