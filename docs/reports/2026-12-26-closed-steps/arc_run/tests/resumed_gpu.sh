#!/bin/bash
# resumed_gpu.sh     behind gpu.sh, after small_gpu.sh: the MANY tree resumed from the same checkpoint as `zero`, twice: does what differs between many_old and zero come from the resuming or from the steps ?
B=$(cd "$(dirname "$0")/.." && pwd); cd $B/tests; PY="/data/minjun_dev/toy-NEO/arc/external/venv_mdl211/bin/python -B -W ignore"; export SMALL=$B/scratch/small_gpu_none SCOPE=none NUMBA_CACHE_DIR=$B/scratch/numba; S=$SMALL; OLD=$(cd $B/../../many_tasks/final/tree && pwd)
for n in resumed resumed_again; do FROM=$S/many_old/tiny.epoch02.pt $PY small_run.py $OLD $n 4 > $S/$n.log 2>&1 || echo "$n failed"; done
for p in "resumed resumed_again" "resumed zero usual"; do set -- $p; echo "$1 against $2: $($PY compare_small.py $S/$1/tiny.pt $S/$2/tiny.pt $3 2>&1 | tail -1)"; done
