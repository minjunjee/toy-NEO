cd $(dirname $0); S=$(cd ..; pwd); . ./env.sh; T=$S/mdlARC_neo_argument; W=/data/minjun_dev/toy-NEO/arc/external/mdl_work; R=/data/minjun_dev/toy-NEO/runs_mdlarc
while ! grep -q "^done" $S/logs/sixth.log; do sleep 5; done
go() { local name=$1; shift; room > /dev/null && env $BASIC "$@" > $S/logs/$name.log 2>&1; echo "$name $? $(TZ=Asia/Seoul date +%H:%M) $(tail -1 $S/logs/$name.log | cut -c1-300)"; }
A="MDLARC_NEO_ARGUMENT=colour MDLARC_NEO_ARGUMENT_CARRY=1"
go marks_tiny $A MDLARC_NEO_BOOK_ENTRIES=64 MDLARC_NEO_BOOK_SIZE=8 timeout 900 $PY -B marks.py $T/src $S/out/base_carried/tiny.pt $S/out/marks_tiny.json 60
go marks_base_s42 timeout 900 $PY -B marks.py $W/neo_on_arc_base_s42/src $R/neo-on-arc-base-s42-d384-e330/pretrain/tiny.pt $S/out/marks_base_s42.json
go marks_base_s43 timeout 900 $PY -B marks.py $W/neo_on_arc_base_s43/src $R/neo-on-arc-base-s43-d384-e330/pretrain/tiny.pt $S/out/marks_base_s43.json
SP="MDLARC_NEO_SPLICED=0.33 MDLARC_NEO_SPLICED_PLACE=off MDLARC_NEO_PRACTICE=1 MDLARC_NEO_SPLICED_FROM=1 MDLARC_NEO_SPLICED_ADD=1"
go argument_rearc_added_practice $A $SP timeout 1200 $PY -B argument_check.py $T neo_on_arc_rearc_spliced_off_added_practice_s42 120
r=neo_on_arc_rearc_spliced_off_added_practice_s42
for t in old mdlARC_neo_argument; do go digest_rearc_$t timeout 1200 $PY -B $S/work/digest.py $S/$t/src $r 120 $S/out/${r}_$t.pt; done
$PY -B $S/work/same.py $S/out/${r}_old.pt $S/out/${r}_mdlARC_neo_argument.pt; rm -f $S/out/${r}_*.pt
echo done
