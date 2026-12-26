#!/bin/bash
# many.sh <run> <GPU 0-3> <250|330>      MANY's own marks (many_tasks/final/marks, installed as marks_many) on the run with lists: moved parts of the SIX codes, same things, new tasks right, beside MANY itself. They ask nothing of the two closed steps; they show
#                                        whether the six-code path is as good as MANY's at the same epoch (new tasks right 13.5 before MANY). 2.5 minutes on the card, 5 GiB. The marks and their verdict are MANY's own files; the limits printed there were made for MANY.
[[ $# = 3 && $2 =~ ^[0-3]$ && $3 =~ ^(50|100|150|200|250|330)$ ]] || { sed -n 2,3p "$0"; exit 1; }
K=${MARKS_MANY:-/data/minjun_dev/toy-NEO/arc/barc/marks_many}; H=$(cd "$(dirname "$0")" && pwd); M=neo_on_arc_base_spliced_off_bank_all6_many_s42; e=$(printf %03d $((10#$3)))
[ $3 = 330 ] && { c=tiny.pt; t=; } || { c=tiny.epoch$e.pt; t=-epoch$e; }
for r in $1 $M; do [ -f $K/out/marks-$r$t.pkl ] || CKPT=$c $K/run.sh $r $2 marks.py > $K/out/marks-$r$t.log 2>&1 || { tail -4 $K/out/marks-$r$t.log; exit 1; }; done
echo "== MANY's own marks at epoch $3, $1 beside $M"
for r in $1 $M; do /data/minjun_dev/toy-NEO/arc/external/venv_mdl211/bin/python -B $K/verdict.py $r --epoch $3 2>&1 | tee $H/out/many-$r-epoch$e.txt | grep "MOVED PARTS\|intervals\|SCORE" | grep "$r\|intervals\|SCORE"; done
