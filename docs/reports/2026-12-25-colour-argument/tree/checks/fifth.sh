cd $(dirname $0); S=$(cd ..; pwd); . ./env.sh; T=$S/mdlARC_neo_argument
while ! grep -q "^done" $S/logs/fourth.log; do sleep 5; done
go() { local name=$1; shift; room > /dev/null && env $BASIC "$@" > $S/logs/$name.log 2>&1; echo "$name $? $(TZ=Asia/Seoul date +%H:%M) $(tail -1 $S/logs/$name.log | cut -c1-900)"; }
B="MDLARC_NEO_BOOK_ENTRIES=64 MDLARC_NEO_BOOK_SIZE=8"; A="MDLARC_NEO_ARGUMENT=colour"
tr() { local name=$1 setting=$2; shift 2; rm -rf $S/out/$name; go train_$name $B "$@" timeout 900 $PY -B train_check.py $T $setting $S/out/$name; rm -rf $S/out/$name; }
L="MDLARC_NEO_BOOK_ENTRIES=64 MDLARC_NEO_BOOK_SIZE=32"
go learn_carried $L $A timeout 1500 $PY -B learn.py $T/src $S/out/learn_carried.json --carry 1
tr base_carried base $A MDLARC_NEO_ARGUMENT_CARRY=1
tr base_uncarried base $A
go learn_uncarried $L $A timeout 1500 $PY -B learn.py $T/src $S/out/learn_uncarried.json --carry 0
go learn_codes_alone $L timeout 1500 $PY -B learn.py $T/src $S/out/learn_codes_alone.json --carry 0
echo done
