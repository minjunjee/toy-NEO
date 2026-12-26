#!/bin/bash
# installed.sh     CPU. The start command of the README, word for word, with the scripts folder replaced by a copy that holds the three new files as after the installation; ONLY_FILES=1 and test folders, so that nothing starts and card 1 is only asked for its free memory
B=$(cd "$(dirname "$0")/.." && pwd); T=/data/minjun_dev/toy-NEO/many_best_test/installed; mkdir -p $T/work $T/runs $T/external; cp -r /home/minjun_dev/toy-NEO/scripts/arc/external/{mdlarc_neo_*.sh,mdlarc_neo_many.py,reserve} $T/external/
X=$T/external; R=$T/runs; N=neo_on_arc_rearc_bank_all6_many_s42; export ONLY_FILES=1 MDL_WORK=$T/work MDL_RUNS=$T/runs WAIT=60; echo "installed: $(ls $X | wc -l) files"
cp -n $B/mdlarc_neo_many_best.patch $B/mdlarc_neo_many_best.py $B/mdlarc_neo_many_best_run.sh $X/
nohup $X/mdlarc_neo_when_free.sh 1 58368 $X/mdlarc_neo_many_best_run.sh $N 1 > $R/wait_many_best.log 2>&1 &
wait $!; echo "ended with $?"; cat $R/wait_many_best.log
diff -rq $T/work/$N /data/minjun_dev/toy-NEO/arc/external/mdl_work/neo_on_arc_rearc_bank_all6_s42 | sed "s#$T/work/##; s#/data/minjun_dev/toy-NEO/arc/external/mdl_work/##g"
echo "held memory asked for by the launcher:"; HERE=$X; PY=/data/minjun_dev/toy-NEO/arc/external/venv_mdl211/bin/python; . $X/mdlarc_neo_held.sh; HERE=$X reserve 46; env | grep "^RESERVE_GIB\|^PYTHONPATH"; ls $X/reserve/sitecustomize.py
chmod -R u+w $T; rm -r "${T:?}"
