# after queue3: how far two healthy seeds lie apart on the same new grids at epochs 100 and 150; the script that looks by itself, one round on the second trial
F=/tmp/claude-1005/-home-minjun-dev-probefree-darkhole-/6fc75ba4-ff2e-53f3-9940-d34b112b8298/scratchpad/colour_repair/final; T=$F/../try/runs; M=$F/marks; L=$F/logs; export GPU=2
until grep -q "^done" $L/queue3.log; do sleep 5; done
for e in 100 150; do CHECKPOINT=tiny.epoch$e.pt bash $M/run.sh neo_on_arc_rearc_s43 marks.py > $L/marks_s43_$e.log 2>&1; echo "s43 $e $? $(TZ=Asia/Seoul date +%H:%M)"; done
ONCE=1 bash $M/watch.sh $T/centre100_other 2 > $L/watch.log 2>&1; echo "watch $? $(TZ=Asia/Seoul date +%H:%M)"
echo done
