#!/bin/bash
# look.sh <50|100> <GPU 0-3> [run]      the look at epoch 50 or 100 of the run (neo_on_arc_rearc_cutbank_all6_s42, unless another is named) beside the finished run at the same epoch: every stop rule with "holds" or "STOP".
# About one and a half minutes and 2 GiB a network, the training may go on beside it. It stops nothing. It ends with 3 when a rule is broken, with 1 when the epoch is not there yet.       SAVED=1: do not ask the network again, read the saved result
set -e; P=$(cd "$(dirname "$0")" && pwd); LISTS=$(cd "$P/../../../scripts/arc/lists" && pwd); E=$1; X=${3:-neo_on_arc_rearc_cutbank_all6_s42}; LIKE=neo_on_arc_rearc_bank_all6_s42; D=/data/minjun_dev/toy-NEO; PY=$D/arc/external/venv_mdl211/bin/python
[[ $1 =~ ^(50|100)$ && $2 =~ ^[0-3]$ ]] || { sed -n 2,3p "$0"; exit 1; }; N=$(printf %03d $E); mkdir -p $P/results
K=$D/runs_mdlarc/${X//_/-}-d384-e330/pretrain/tiny.epoch$N.pt; [ -s $K ] || { echo "$X has no checkpoint of epoch $E yet: $K"; exit 1; }
export PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; date_() { TZ=Asia/Seoul date '+%F %H:%M KST'; }
ask() { [ -n "$SAVED" ] && [ -s $P/results/cut-$2.json ] || CKPT=tiny.epoch$N.pt NOTE=$2 $LISTS/run.sh $1 $G $P/exam_cut.py > $P/results/cut-$2.log 2>&1 || { tail -5 $P/results/cut-$2.log; exit 1; }; }          # ask <run> <name of the result>
G=$2; echo "$(date_) look at epoch $E of $X on card $G"; F=finished_s42_e$N
[ -s $P/results/cut-$F.json ] || ask $LIKE $F
if [ $X = $LIKE ]; then S=again_s42_e$N; else S=${X#neo_on_arc_rearc_}_e$N; fi; ask $X $S
set +e; OMP_NUM_THREADS=4 $PY -B $P/marks.py look $E $X $P/results/cut-$S.json $P/results/cut-$F.json | tee $P/results/look-$S.txt; R=${PIPESTATUS[0]}; OMP_NUM_THREADS=4 $PY -B $P/judge_run.py $P/results/cut-$S.json | tee -a $P/results/look-$S.txt; echo "$(date_) the look ends"; exit $R
