# after the chain, one after the other on GPU 2: the ordinary evaluation at full width, looks at the trials and the run without a colour place, that run's marks at 200, 250 and 300, and short tries of marks 7 and 8 with CENTRE
F=/tmp/claude-1005/-home-minjun-dev-probefree-darkhole-/6fc75ba4-ff2e-53f3-9940-d34b112b8298/scratchpad/colour_repair/final; T=$F/../try/runs; M=$F/marks; L=$F/logs; export GPU=2
until grep -q "^chain" $L/queue.log; do sleep 5; done
did() { echo "$1 $2 $(TZ=Asia/Seoul date +%H:%M)"; }
bash $F/checks/eval_full.sh 2 > $L/eval_full.log 2>&1; did eval_full $?
C=neo_on_arc_rearc_s42
CHECKPOINT=tiny.epoch200.pt bash $M/run.sh $C marks.py > $L/marks_control_200.log 2>&1; did marks200 $?
CHECKPOINT=tiny.epoch105.pt bash $M/run.sh $T/centre100 look.py > $L/look_centre100_105.log 2>&1; did look105 $?
CHECKPOINT=tiny.epoch110.pt bash $M/run.sh $T/centre100 look.py > $L/look_centre100_110.log 2>&1; did look110 $?
CHECKPOINT=tiny.rolling.pt bash $M/run.sh $T/centre100_other look.py > $L/look_other_108.log 2>&1; did look_other $?
CHECKPOINT=tiny.epoch105.pt bash $M/run.sh $T/plain100 look.py > $L/look_plain_105.log 2>&1; did look_plain $?
CHECKPOINT=tiny.rolling.pt bash $M/run.sh neo_on_arc_rearc_colour_carried_s42 look.py > $L/look_dead.log 2>&1; did look_dead $?
for e in 100 150; do CHECKPOINT=tiny.epoch$e.pt bash $M/run.sh $C look.py > $L/look_control_$e.log 2>&1; did look_control_$e $?; done
mkdir -p $F/work/short; export TASKS=40 OUT=$F/work/short CHECKPOINT=tiny.epoch115.pt
bash $M/run.sh $T/centre100 whole.py > $L/short_whole.log 2>&1; did short_whole $?
bash $M/run.sh $T/centre100 parts.py > $L/short_parts.log 2>&1; did short_parts $?
unset TASKS OUT
for e in 250 300; do CHECKPOINT=tiny.epoch$e.pt bash $M/run.sh $C marks.py > $L/marks_control_$e.log 2>&1; did marks$e $?; done
for e in 200 250 300; do CHECKPOINT=tiny.epoch$e.pt bash $M/run.sh $C look.py > $L/look_control_$e.log 2>&1; did look_control_$e $?; done
bash $M/run.sh $C look.py > $L/look_control_end.log 2>&1; did look_control_end $?
echo done
