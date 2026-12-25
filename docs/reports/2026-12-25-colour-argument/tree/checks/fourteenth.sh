cd $(dirname $0); S=$(cd ..; pwd); . ./env.sh; W=/data/minjun_dev/toy-NEO/arc/external/mdl_work; R=/data/minjun_dev/toy-NEO/runs_mdlarc
while ! grep -q "^done" $S/logs/thirteenth.log; do sleep 5; done
for s in 42 43; do for e in 050 100; do room > /dev/null && env $BASIC timeout 900 $PY -B marks.py $W/neo_on_arc_base_s$s/src $R/neo-on-arc-base-s$s-d384-e330/pretrain/tiny.epoch$e.pt $S/out/marks_base_s${s}_e$e.json > $S/logs/marks_base_s${s}_e$e.log 2>&1; echo "$s $e $?"; done; done
echo done
