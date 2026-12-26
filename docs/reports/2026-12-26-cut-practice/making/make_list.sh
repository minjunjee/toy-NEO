#!/bin/bash
# make_list.sh [short|all]      makes the list of the run again: pieces.npz, cut_list.json, bank_practice.py and exam_cut.pkl.xz, in $WORK/made, and holds them against the package. Processor only, up to 80 processes. It writes nothing into the package.
#   short   from the saved searches (searches.tar.xz), about five minutes: which pieces can be used, which are the same operation, the outputs on the 14,044 grids, the choice, the exam
#   all     from the verifiers themselves, 17 minutes when tried. NOT exactly the same list: the searches have a time limit a task and the integer program one of 20 seconds, so a few lists and ties come out differently (what came out: README.md)
# It needs scipy, which the runs' own environment does not have: the repository's .venv
# WORK: where the steps hand on their results (/data/minjun_dev/toy-NEO/arc/cutbank/making, 60 MB)
set -e; H=$(cd "$(dirname "$0")" && pwd); export WORK=${WORK:-/data/minjun_dev/toy-NEO/arc/cutbank/making} OMP_NUM_THREADS=1 PYTHONHASHSEED=0; A=${1:-short}; [[ $A =~ ^(short|all)$ ]] || { sed -n 2,5p "$0"; exit 1; }
O=/data/minjun_dev/toy-NEO/arc/external/mdlARC_neo_bank_beside/src; REPO=$(cd "$H/../../../.." && pwd); PY="nice -n 10 $REPO/.venv/bin/python -B"; mkdir -p $WORK; cd $WORK
do_() { echo "== $(TZ=Asia/Seoul date '+%H:%M KST') $*"; $PY $H/"$@"; }
if [ $A = short ]; then tar xJf $H/searches.tar.xz; else
  export OWN_LISTS=1; do_ cut.py; do_ same.py; do_ search.py 80 60                                                       # the pieces; which of them act the same; lists of up to four of them for every training task
  for W in "work27 practised" "workall2 all"; do set -- $W; mkdir -p $WORK/$1; $PY $REPO/scripts/arc/lists_ceiling.py search --operations $O --data /data/minjun_dev/toy-NEO/arc/ARC-AGI/data --work $WORK/$1 --split training --which $2 --processes 40; done
  do_ count27.py work27/training-practised-commonest.pkl g27.pkl workall2/training-all-commonest.pkl gall.pkl   # lists of our own operations, right on new grids
  do_ search_core.py 80 60; do_ run_pieces.py; fi                                                    # deeper, with the operations that two tasks use; what each piece makes of foreign grids
do_ usable.py; do_ classes.py; do_ ceiling.py; do_ make_pieces.py; do_ choose.py; do_ final_list.py
do_ told.py; do_ make_practice.py; do_ new_pairs.py; do_ prep_exam.py; do_ compare.py               # only grids that leave no choice open (the repair of 26 December); the practice file; the seven exams
