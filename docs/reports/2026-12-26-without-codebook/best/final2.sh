#!/bin/bash
# section 26: the run without a codebook in the best setting, on GPU 3, with the tools of docs/reports/2026-12-26-without-codebook (a program there is six vectors, numbered as they are read)
O=$(cd "$(dirname "$0")" && pwd); L=$O/../no_codebook/lists; X=neo_on_arc_rearc_bank_all6_vectors_s42
export OMP_NUM_THREADS=4; t() { TZ=Asia/Seoul date '+%H:%M'; }
do_() { n=$1; shift; echo "$(t) $n begins"; "$@" --out $O/results > $O/$n.log 2>&1; echo "$(t) $n ends with $?"; tail -${LAST:-4} $O/$n.log | cut -c1-400; }
do_ operations $L/run.sh $X 3 measure_operations.py 40
do_ library $L/run.sh $X 3 library_bank.py
do_ hand $L/run.sh $X 3 write_lists.py hand 0
do_ all $L/run.sh $X 3 write_lists.py all 400
do_ new_step $L/run.sh $X 3 one_new_step.py
echo "$(t) done"
