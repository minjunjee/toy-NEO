cd $(dirname $0); S=$(cd ..; pwd); . ./env.sh; T=$S/mdlARC_neo_argument
while ! grep -q "^done" $S/logs/eighth.log; do sleep 5; done
go() { local name=$1; shift; room > /dev/null && env $BASIC "$@" > $S/logs/$name.log 2>&1; echo "$name $? $(TZ=Asia/Seoul date +%H:%M) $(tail -1 $S/logs/$name.log | cut -c1-300)"; }
A="MDLARC_NEO_ARGUMENT=colour MDLARC_NEO_ARGUMENT_CARRY=1"; SP="MDLARC_NEO_SPLICED=0.33 MDLARC_NEO_SPLICED_PLACE=off MDLARC_NEO_PRACTICE=1 MDLARC_NEO_SPLICED_FROM=1 MDLARC_NEO_SPLICED_ADD=1"
r=neo_on_arc_rearc_spliced_off_added_practice_s42
go argument_rearc_added_practice $A $SP timeout 1200 $PY -B argument_check.py $T $r 120
go argument_base $A timeout 1200 $PY -B argument_check.py $T neo_on_arc_base_s42
for t in old mdlARC_neo_argument; do go digest_rearc_$t timeout 1200 $PY -B $S/work/digest.py $S/$t/src $r 120 $S/out/${r}_$t.pt; done
$PY -B $S/work/same.py $S/out/${r}_old.pt $S/out/${r}_mdlARC_neo_argument.pt; rm -f $S/out/${r}_*.pt
echo done
