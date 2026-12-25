# after queue2: the evaluation on 24 tasks, the example by hand on three networks, the script that looks by itself, once
F=/tmp/claude-1005/-home-minjun-dev-probefree-darkhole-/6fc75ba4-ff2e-53f3-9940-d34b112b8298/scratchpad/colour_repair/final; T=$F/../try/runs; M=$F/marks; L=$F/logs; export GPU=2
until grep -q "^done" $L/queue2.log; do sleep 5; done
bash $F/checks/eval_full.sh 2 > $L/eval_full.log 2>&1; echo "eval_full $? $(TZ=Asia/Seoul date +%H:%M)"
CHECKPOINT=tiny.epoch115.pt bash $M/run.sh $T/centre100 example.py > $L/example.log 2>&1; echo "example $? "
CHECKPOINT=tiny.epoch105.pt bash $M/run.sh $T/plain100 example.py >> $L/example.log 2>&1; echo "example $?"
CHECKPOINT=tiny.rolling.pt bash $M/run.sh neo_on_arc_rearc_colour_carried_s42 example.py >> $L/example.log 2>&1; echo "example $?"
CHECKPOINT=tiny.epoch100.pt bash $M/run.sh neo_on_arc_rearc_s42 example.py >> $L/example.log 2>&1; echo "example $?"
echo done
