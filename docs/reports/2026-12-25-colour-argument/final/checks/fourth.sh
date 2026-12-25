# today's values for the checks at epoch 50 and 100 and for marks 7 and 8, on the finished run of the best setting. After worlds.sh
. $(dirname $0)/../env.sh; M=$F/marks
bash $F/checks/short.sh > $F/logs/short_queue.log 2>&1
m() { local name=$1; shift; env "$@" > $F/logs/$name.log 2>&1; echo "$name $? $(TZ=Asia/Seoul date +%H:%M) $(tail -1 $F/logs/$name.log | cut -c1-300)"; }
C=$F/../code_review/runs; for n in paint paint_control; do m marks_$n SRC=$T/src PRETRAIN=$C/$n/pretrain MDLARC_NEO_ARGUMENT=colour OUT=$F/out/tiny $M/run.sh $n marks.py; done      # the reviewer's small painting networks, which answer a few questions
r=neo_on_arc_rearc_s42
for x in $r neo_once_rearc neo_on_arc_rearc_all6_s42; do m marks_$x $M/run.sh $x marks.py; done      # again, now with the answers kept grid by grid
go learn_carried MDLARC_NEO_BOOK_ENTRIES=64 MDLARC_NEO_BOOK_SIZE=32 MDLARC_NEO_ARGUMENT=colour timeout 1500 $PY -B $F/checks/learn.py $T/src $F/out/learn_carried.json --steps 1500 --carry 1     # one of the builder's small runs again
m whole_$r $M/run.sh $r whole.py
for e in 050 100; do m marks_${r}_e$e CHECKPOINT=tiny.epoch$e.pt $M/run.sh $r marks.py; done
for i in 1 2 3 4; do m parts_${r}_$i $M/run.sh $r parts.py; grep -q "^done" $F/logs/parts_${r}_$i.log && break; done
echo done
