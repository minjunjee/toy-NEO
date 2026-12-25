cd $(dirname $0); S=$(cd ..; pwd); . ./env.sh; T=$S/mdlARC_neo_argument
while ! grep -q "^done" $S/logs/eleventh.log; do sleep 5; done
go() { local name=$1; shift; room > /dev/null && env $BASIC "$@" > $S/logs/$name.log 2>&1; echo "$name $? $(TZ=Asia/Seoul date +%H:%M) $(tail -1 $S/logs/$name.log | cut -c1-1100)"; }
L="MDLARC_NEO_BOOK_ENTRIES=64 MDLARC_NEO_BOOK_SIZE=32 MDLARC_NEO_ARGUMENT=colour"
learn() { local name=$1; shift; go learn_$name $L $E1 timeout 1500 $PY -B learn.py $T/src $S/out/learn_$name.json --steps 1500 "$@"; }
E1=X=1 learn carried_s1 --carry 1 --seed 1
E1=X=1 learn carried_sharp10_s1 --carry 1 --sharp 10 --seed 1
E1=MDLARC_NEO_ARGUMENT_PRICE=0 learn carried_free_s1 --carry 1 --seed 1
E1=X=1 learn uncarried_s1 --carry 0 --seed 1
E1=MDLARC_NEO_ARGUMENT_PRICE=0 learn carried_sharp10_free --carry 1 --sharp 10 --seed 0
E1=MDLARC_NEO_ARGUMENT_PRICE=0 learn carried_sharp10_free_s1 --carry 1 --sharp 10 --seed 1
echo done
