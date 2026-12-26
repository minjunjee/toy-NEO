#!/bin/bash
# after.sh <GPU 0-3> [run]      all marks after the end of the run (neo_on_arc_rearc_cutbank_all6_s42, unless another is named): exam_cut.py, judge_run.py, shared_by_kind.py, marks.py, then the project's own measure_operations.py. About three minutes, 2 GiB.
# Mark 5 is read from the training's log, which has the ARC score at its very end (after the evaluation of 20 to 40 minutes).       SAVED=1: do not ask the network again, read the saved results
set -e; P=$(cd "$(dirname "$0")" && pwd); LISTS=$(cd "$P/../../../scripts/arc/lists" && pwd); X=${2:-neo_on_arc_rearc_cutbank_all6_s42}; D=/data/minjun_dev/toy-NEO; PY=$D/arc/external/venv_mdl211/bin/python; S=${X#neo_on_arc_rearc_}
[[ $1 =~ ^[0-3]$ ]] || { sed -n 2,3p "$0"; exit 1; }; [ -s $D/runs_mdlarc/${X//_/-}-d384-e330/pretrain/tiny.pt ] || { echo "$X has not ended: no tiny.pt"; exit 1; }
export PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; date_() { TZ=Asia/Seoul date '+%F %H:%M KST'; }; mkdir -p $P/results; O=$P/results/after-$S.txt; C=$P/results/cut-$S.json
echo "$(date_) marks of $X on card $1" | tee $O
[ -n "$SAVED" ] && [ -s $C ] || NOTE=$S $LISTS/run.sh $X $1 $P/exam_cut.py > ${C%.json}.log 2>&1 || { tail -5 ${C%.json}.log; exit 1; }
export OMP_NUM_THREADS=4; { $PY -B $P/marks.py after $X $C; echo; $PY -B $P/judge_run.py $C; $PY -B $P/shared_by_kind.py $C; } 2>&1 | tee -a $O
[ -n "$SAVED" ] && [ -s $P/results/operations-$X.json ] || $LISTS/run.sh $X $1 measure_operations.py 40 --out $P/results > $P/results/operations-$S.log 2>&1 || { tail -5 $P/results/operations-$S.log; exit 1; }
{ echo; echo "the project's own measure_operations.py, one fixed program an operation on new grids (a row of 22 kinds holds 13 that this run does not practise, so they stand apart here):"; $PY -B $P/by_kind.py $P/results/operations-$X.json; } 2>&1 | tee -a $O
echo "$(date_) done, everything in $O" | tee -a $O
