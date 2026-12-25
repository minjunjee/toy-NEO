cd $(dirname $0); S=$(cd ..; pwd); . ./env.sh; T=$S/mdlARC_neo_argument
go() { local name=$1; shift; room > /dev/null && env $BASIC "$@" > $S/logs/$name.log 2>&1; echo "$name $? $(TZ=Asia/Seoul date +%H:%M) $(tail -1 $S/logs/$name.log | cut -c1-1100)"; }
B="MDLARC_NEO_BOOK_ENTRIES=64 MDLARC_NEO_BOOK_SIZE=8"; A="MDLARC_NEO_ARGUMENT=colour"
tr() { local name=$1 setting=$2; shift 2; rm -rf $S/out/$name; go train_$name $B "$@" timeout 900 $PY -B train_check.py $T $setting $S/out/$name; [ -n "$KEEP" ] || rm -rf $S/out/$name; }
L="MDLARC_NEO_BOOK_ENTRIES=64 MDLARC_NEO_BOOK_SIZE=32"
learn() { local name=$1; shift; go learn_$name $L $E1 timeout 1500 $PY -B learn.py $T/src $S/out/learn_$name.json --steps 1500 "$@"; }
E1="$A" learn carried --carry 1
E1="$A" learn uncarried --carry 0
E1="X=1" learn codes_alone --carry 0
KEEP=1 tr base_carried base $A MDLARC_NEO_ARGUMENT_CARRY=1
tr base_uncarried base $A
echo done
